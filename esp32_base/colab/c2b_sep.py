"""C2 batch 2, stage A (system Python 3.13 + demucs 4.1.0) for ONE candidate:
download -> metadata check -> screen (Demucs htdemucs_ft on a 60 s chunk) -> gates -> full Demucs + excerpt
-> R/stems/<id>/ + manifest entry (in place) + DONE. Reuses C1's stage code (R/scripts/c1_stage.py) so files
and entries look exactly like C1's. Writes /content/duet/batch/res_<id>.json with the outcome.
usage: python3 /content/duet/c2b_sep.py <candidate_id>
"""
import os, sys, json, time, re, subprocess, shutil, traceback
sys.path.insert(0, '/content/duet/scripts')
import numpy as np, soundfile as sf
import c1_stage as C1

R = C1.R; W = C1.W; SR = C1.SR
B = '/content/duet/batch'
if os.environ.get('C2B_DRY'):  # dry run: nothing on the shared Drive tree is touched
    R = '/content/duet/dryR'; B = '/content/duet/batch_dry'
    os.makedirs(f'{R}/stems', exist_ok=True)
    if not os.path.exists(f'{R}/stems/manifest.json'):
        shutil.copyfile(f'{C1.R}/stems/manifest.json', f'{R}/stems/manifest.json')
os.makedirs(B, exist_ok=True)
GATE = dict(vocal_energy_share=0.5, voiced_frame_ratio=0.75, languages=('zh', 'en'))


def load_cands():
    d = json.load(open(f'{B}/batch_candidates.json'))
    lst = d if isinstance(d, list) else (d.get('candidates') or d.get('songs') or [])
    return lst


def tags(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format_tags:stream_tags', '-of', 'json', path],
                       capture_output=True, text=True, errors='replace')
    t = {}
    try:
        j = json.loads(r.stdout)
        for k, v in (j.get('format', {}).get('tags', {}) or {}).items():
            t[k.lower()] = v
        for s in j.get('streams', []):
            for k, v in (s.get('tags', {}) or {}).items():
                t.setdefault(k.lower(), v)
    except Exception:
        pass
    return t


def norm_tokens(s):
    return set(w for w in re.sub(r'[^a-z0-9一-鿿 ]+', ' ', (s or '').lower()).split() if len(w) > 1 or re.match(r'[一-鿿]', w))


def meta_check(c, t):
    """Reject only on a clear contradiction: an artist tag sharing no word with the entry's artist, or ND in any tag."""
    issues = []
    alltext = ' '.join(str(v) for v in t.values()).lower()
    if re.search(r'no\s*deriv|by-nc-nd|by-nd|\bnd\b\s*[0-9]|noderivs|noderivatives', alltext):
        issues.append('licence text in file tags mentions NoDerivs')
    ta = t.get('artist') or t.get('album_artist')
    if ta and c.get('artist'):
        a, b = norm_tokens(ta), norm_tokens(c['artist'])
        if a and b and not (a & b) and ta.strip().lower() not in c['artist'].lower() and c['artist'].lower() not in ta.lower():
            issues.append(f'artist tag {ta!r} contradicts entry artist {c["artist"]!r}')
    return issues


def write_manifest_entry(entry):
    p = f'{R}/stems/manifest.json'
    m = json.load(open(p))
    songs = [s for s in m['songs'] if s['id'] != entry['id']] + [entry]
    songs.sort(key=lambda e: e.get('origin') != 'user')  # stable: user songs first, others keep their order
    m['songs'] = songs
    m['updated'] = C1.now()
    C1.publish_json(m, p)


def user_id(fn):
    """C1 convention (c1_stage.cmd_user): slug of the file stem; non-ASCII names -> user_<8-char sha1 of the name>."""
    import hashlib
    base = re.sub(r'[^a-z0-9]+', '_', os.path.splitext(fn)[0].lower()).strip('_')
    if len(base) < 3:
        base = (base + '_' if base else '') + hashlib.sha1(fn.encode()).hexdigest()[:8]
    return ('user_' + base)[:32].rstrip('_')


def user_language(title):
    if re.search(r'[\u4e00-\u9fff]', title):
        return 'zh'
    if re.fullmatch(r"[A-Za-z0-9 ,.'!?&()\-_]+", title) and re.search(r'[A-Za-z]{3,}', title):
        return 'en'
    return None


def user_entry(fn):
    stem = os.path.splitext(fn)[0]
    return dict(id=user_id(fn), title=stem, title_ascii=C1.ascii_title(stem) or user_id(fn)[5:26], artist='(owner supplied)',
                language=user_language(stem), source_url=None, license='user-supplied, private use', license_url=None,
                attribution='owner-supplied file ' + fn, rank=0, user_file=fn)


def run(cid, user_file=None):
    t_start = time.time()
    user = user_file is not None
    c = user_entry(user_file) if user else next(x for x in load_cands() if x['id'] == cid)
    cid = c['id']
    res = dict(id=cid, title=c.get('title'), artist=c.get('artist'), language=c.get('language'), rank=c.get('rank'),
               audio_url=c.get('audio_url'), license=c.get('license'), state='rejected', reason=None, started=C1.now())

    def done(**kw):
        res.update(kw); res['seconds_stage_a'] = round(time.time() - t_start, 1)
        json.dump(res, open(f'{B}/res_{cid}.json.tmp', 'w'), indent=1, ensure_ascii=False)
        os.replace(f'{B}/res_{cid}.json.tmp', f'{B}/res_{cid}.json')
        print('RESULT', json.dumps(res, ensure_ascii=False)[:600], flush=True)

    if not re.fullmatch(r'[a-z0-9_]{3,32}', cid):
        return done(reason=f'id {cid!r} not a valid song_id')
    if os.path.exists(f'{R}/stems/{cid}/DONE'):
        return done(reason='stems already exist for this id (not overwritten)')
    if not user and (c.get('language') or '').lower() not in GATE['languages']:
        return done(reason=f"language {c.get('language')!r} not zh/en")
    if user:
        # owner's file: read in place from the Drive folder, never copied off the Drive tree
        url = None
        local = f'{R}/input_song/{user_file}'
        res.update(origin='user', user_file=user_file)
    else:
        # 1. download
        url = c.get('audio_url') or c.get('download_url')
        ext = os.path.splitext(url.split('?')[0])[1].lower() or '.mp3'
        os.makedirs(f'{W}/cand', exist_ok=True)
        local = f'{W}/cand/{cid}{ext}'
        try:
            C1.curl(url, local)
            C1.publish(local, f'{R}/candidates/{cid}/source{ext}')
        except Exception as e:
            return done(reason=f'download failed: {e!r}'[:300])
    t = tags(local)
    res['file_tags'] = {k: str(v)[:200] for k, v in t.items() if k in ('artist', 'album_artist', 'title', 'album', 'copyright', 'license', 'comment', 'date', 'genre')}
    if user and t.get('artist'):
        c['artist'] = str(t['artist'])[:80]
    issues = [] if user else meta_check(c, t)
    if issues:
        return done(reason='file metadata contradicts the entry: ' + '; '.join(issues))
    # 2. screen
    try:
        wav = C1.decode(local)
    except Exception as e:
        return done(reason=f'decode failed: {e!r}'[:300])
    dur = wav.shape[1] / SR
    res['duration_s'] = round(dur, 1)
    if dur < 70:
        return done(reason=f'too short for a 70-88 s excerpt ({dur:.1f} s)')
    t0 = min(45.0, max(0.0, dur / 2 - 30))
    seg = wav[:, int(t0 * SR):int((t0 + 60) * SR)]
    ts = time.time(); st = C1.separate(seg); sep_s = time.time() - ts
    v = st['vocals']
    share = C1.energy_share(v, [st['drums'], st['bass'], st['other']])
    act, _ = C1.active_mask(v)
    f0 = C1.f0_stats(v.mean(0))
    scr = dict(chunk=[t0, t0 + 60], vocal_energy_share=round(share, 3), vocal_active_ratio=round(float(act.mean()), 3),
               drums_energy_share=round(C1.energy_share(st['drums'], [v, st['bass'], st['other']]), 3),
               voiced_frame_ratio=f0['voiced_frame_ratio'], median_f0_hz=f0['median_f0_hz'], f0=f0,
               gender_guess=C1.gender_guess(f0['median_f0_hz']), demucs_seconds=round(sep_s, 1),
               method='C1 screen: Demucs htdemucs_ft on the 60 s chunk; energy share of the vocal stem; pyin voiced ratio')
    res['screen'] = scr
    fails = []
    if share < GATE['vocal_energy_share']:
        fails.append(f'vocal energy share {share:.3f} < 0.5')
    if (f0['voiced_frame_ratio'] or 0) < GATE['voiced_frame_ratio']:
        fails.append(f"voiced ratio {f0['voiced_frame_ratio']} < 0.75")
    if fails and not user:
        return done(reason='screen: ' + '; '.join(fails))
    if fails:
        res['screen_warnings'] = fails  # user songs are processed anyway; the numbers say why a result may be poor
    # 3. full separation + excerpt (C1 cmd_song logic, unchanged maths)
    meta = dict(c, download_url=url, rank=c.get('rank', 9))
    if c.get('singer_gender_guess') in ('male', 'female'):
        meta['gender_meta'] = c['singer_gender_guess']
    ts = time.time(); st = C1.separate(wav); sep_full = time.time() - ts
    stems = {'mix': wav, 'vocals': st['vocals'], 'drums': st['drums'], 'bass': st['bass'], 'other': st['other']}
    pk = max(float(np.abs(x).max()) for x in stems.values())
    gain = 1.0 if pk <= 0.999 else 0.999 / pk
    od = f'{R}/candidates/{cid}/work' if user else f'{W}/work/{cid}'  # user-derived audio stays on the Drive tree
    os.makedirs(od + '/excerpt', exist_ok=True)
    import librosa
    y22 = librosa.resample(wav.mean(0), orig_sr=SR, target_sr=22050)
    tempo, beats = librosa.beat.beat_track(y=y22, sr=22050, units='time')
    tempo = float(np.atleast_1d(tempo)[0])
    harm = (st['bass'] + st['other']).mean(0)
    h22 = librosa.resample(harm, orig_sr=SR, target_sr=22050)
    chroma = librosa.feature.chroma_cqt(y=h22, sr=22050, hop_length=2048).mean(1)
    key, kc, key2, kc2 = C1.krumhansl_key(chroma)
    e0, e1, wininfo = C1.choose_excerpt(st['vocals'], wav, dur, beats)
    a, b = int(round(e0 * SR)), int(round(e1 * SR))
    N = b - a
    if not (70 * SR <= N <= 88 * SR):
        return done(reason=f'excerpt length {N / SR:.1f} s outside 70-88 s')
    fade = int(0.02 * SR)
    ramp = np.ones(N, dtype=np.float32); ramp[:fade] = np.linspace(0, 1, fade); ramp[-fade:] = np.linspace(1, 0, fade)
    for name, x in stems.items():
        C1.write16(f'{od}/{name}.wav', np.clip(x * gain, -1, 1))
        C1.write16(f'{od}/excerpt/{name}.wav', np.clip(x[:, a:b] * gain * ramp, -1, 1))
    ev = stems['vocals'][:, a:b]
    f0e = C1.f0_stats(ev.mean(0))
    acte, _ = C1.active_mask(ev, -30)
    clar = dict(vocal_energy_share=round(C1.energy_share(ev, [stems[k][:, a:b] for k in ('drums', 'bass', 'other')]), 3),
                vocal_active_ratio=round(float(acte.mean()), 3), voiced_frame_ratio=f0e['voiced_frame_ratio'],
                drums_energy_share=round(C1.energy_share(stems['drums'][:, a:b], [stems[k][:, a:b] for k in ('vocals', 'bass', 'other')]), 3),
                f0_p10_hz=f0e['f0_p10_hz'], f0_p90_hz=f0e['f0_p90_hz'], **wininfo,
                method='excerpt only; energy share = sum of squares of the Demucs vocal stem over all four stems; active = 46 ms RMS frames within 30 dB of the 95th percentile; voiced by librosa.pyin')
    counts = {n: sf.info(f'{od}/excerpt/{n}.wav').frames for n in stems}
    assert len(set(counts.values())) == 1, counts
    g_meas = C1.gender_guess(f0e['median_f0_hz'])
    entry = dict(id=cid, title=c['title'], title_ascii=C1.ascii_title(c.get('title_ascii') or c['title']) or cid[:21], artist=c['artist'],
                 origin='user' if user else 'cc', source_url=c.get('source_url'), download_url=url, license=c.get('license'),
                 license_url=c.get('license_url'), attribution=c.get('attribution'), duration_s=round(dur, 2), sr=SR,
                 bpm=round(tempo, 1), bpm_method='librosa.beat.beat_track on the full mix (estimate; half/double tempo possible)',
                 key=key, key_method=f'Krumhansl-Schmuckler on mean CQT chroma of bass+other stems (r={kc}; runner-up {key2} r={kc2})',
                 singer_gender_guess=meta.get('gender_meta') or g_meas,
                 singer_gender_basis=('candidate entry (not measured); f0 guess: ' + g_meas) if meta.get('gender_meta') else 'median f0 (<180 Hz male, >250 Hz female)',
                 vocal_median_f0_hz=f0e['median_f0_hz'],
                 excerpt=[round(e0, 3), round(e1, 3)], excerpt_frames=int(N), excerpt_method='80 s window maximising vocal activity + 0.5 x chroma repetition, snapped to beats; 20 ms fades',
                 vocal_clarity=clar, demucs=dict(model='htdemucs_ft', shifts=1, overlap=0.25, seconds=round(sep_full, 1), gain_applied=round(gain, 4)),
                 rank=c.get('rank', 9), status='stems_done', batch=2, language=c.get('language'), screen=scr, **({'screen_warnings': fails, 'user_file': user_file} if user else {}),
                 processed_by='C2 on duet2 with C1 stage code (R/scripts/c1_stage.py)')
    for k in ('composition_status', 'notes', 'title_zh'):
        if c.get(k):
            entry[k] = c[k]
    json.dump(entry, open(f'{od}/song.json', 'w'), indent=1, ensure_ascii=False)
    dst = f'{R}/stems/{cid}'
    for name in stems:
        C1.publish(f'{od}/{name}.wav', f'{dst}/{name}.wav')
        C1.publish(f'{od}/excerpt/{name}.wav', f'{dst}/excerpt/{name}.wav')
    C1.publish(f'{od}/song.json', f'{dst}/song.json')
    write_manifest_entry(entry)
    with open(f'{dst}/DONE.tmp_c1', 'w') as f:
        f.write(json.dumps(dict(time=C1.now(), excerpt_frames=int(N), by='C2 batch 2')) + '\n')
    os.replace(f'{dst}/DONE.tmp_c1', f'{dst}/DONE')
    return done(state='stems_done', reason=None, excerpt=[round(e0, 3), round(e1, 3)], excerpt_frames=int(N),
                demucs_full_seconds=round(sep_full, 1), key=key, bpm=round(tempo, 1), excerpt_clarity=clar,
                vocal_median_f0_hz=f0e['median_f0_hz'], singer_gender_guess=entry['singer_gender_guess'])


if __name__ == '__main__':
    cid = sys.argv[1]
    uf = sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == '--user-file' else None
    try:
        run(cid, uf)
    except Exception as e:
        traceback.print_exc()
        r = dict(id=cid, state='rejected', reason=f'stage A error: {e!r}'[:400])
        json.dump(r, open(f'{B}/res_{cid}.json', 'w'), indent=1)
        print('RESULT', json.dumps(r))
