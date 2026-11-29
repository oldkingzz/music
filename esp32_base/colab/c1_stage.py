"""C1 stage script (runs on Colab duet1). Subcommands:
  screen               download candidates, Demucs 60 s chunk each, measure, write screen.json
  refs                 download reference a cappellas, pick 10-15 s windows, publish R/refs/*.wav + refs.json
  song <cand_id>       full Demucs + excerpt + manifest entry + DONE for one candidate in candidates.json
  user                 process every file in R/input_song/ (origin user) not yet done
  musicgen <song_id>   MusicGen-melody side test
Re-runnable: python3 /content/duet/scripts/c1_stage.py <cmd> [...]
"""
import os, sys, json, time, subprocess, shutil, re, hashlib, traceback
import numpy as np
import soundfile as sf

R = '/content/drive/MyDrive/duet_colab_run'
W = '/content/duet'
SR = 44100
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
for d in ['cand', 'refs_src', 'work', 'status', 'logs']:
    os.makedirs(f'{W}/{d}', exist_ok=True)


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def status(stage, **kw):
    kw.update(stage=stage, time=now())
    p = f'{W}/status/c1_{stage}.json'
    json.dump(kw, open(p + '.tmp', 'w'), indent=1)
    os.replace(p + '.tmp', p)
    try:
        os.makedirs(f'{R}/status', exist_ok=True)
        shutil.copy(p, f'{R}/status/c1_{stage}.json.tmp')
        os.replace(f'{R}/status/c1_{stage}.json.tmp', f'{R}/status/c1_{stage}.json')
    except Exception:
        pass
    print('STATUS', json.dumps(kw), flush=True)


def publish(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + '.tmp_c1'
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def publish_json(obj, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + '.tmp_c1'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, dst)


def curl(url, out):
    if os.path.exists(out) and os.path.getsize(out) > 10000:
        return out
    subprocess.run(['curl', '-sL', '--fail', '--max-time', '300', '-A', 'duet-research/0.1', '-o', out + '.part', url], check=True)
    os.replace(out + '.part', out)
    return out


def decode(path, sr=SR, ch=2):
    """ffmpeg decode to float32 (ch, n)."""
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'f32le', '-acodec', 'pcm_f32le', '-ac', str(ch), '-ar', str(sr), '-'],
                       capture_output=True, check=True)
    a = np.frombuffer(r.stdout, dtype=np.float32).reshape(-1, ch).T.copy()
    return a


# ---------------- Demucs ----------------
_MODEL = None


def demucs_model():
    global _MODEL
    if _MODEL is None:
        from demucs.pretrained import get_model
        _MODEL = get_model('htdemucs_ft')
        _MODEL.eval()
    return _MODEL


def separate(wav):
    """wav: (2, n) float32 at 44.1k -> dict source -> (2, n)."""
    import torch
    from demucs.apply import apply_model
    m = demucs_model()
    assert m.samplerate == SR, m.samplerate
    t = torch.from_numpy(wav)
    ref = t.mean(0)
    mu, sd = ref.mean(), ref.std() + 1e-8
    x = (t - mu) / sd
    with torch.no_grad():
        out = apply_model(m, x[None], device='cuda', shifts=1, split=True, overlap=0.25, progress=False)[0]
    out = out * sd + mu
    return {name: out[i].cpu().numpy().astype(np.float32) for i, name in enumerate(m.sources)}


# ---------------- measurements ----------------
def rms_db_frames(x, sr=SR, win=2048, hop=1024):
    m = x.mean(0) if x.ndim == 2 else x
    n = 1 + max(0, (len(m) - win) // hop)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = m[idx]
    return 10 * np.log10((fr ** 2).mean(1) + 1e-12)


def active_mask(vocal, thr_rel_db=-30.0):
    db = rms_db_frames(vocal)
    ref = np.percentile(db, 95)
    return db > ref + thr_rel_db, db


def f0_stats(mono, sr=SR):
    import librosa
    y = librosa.resample(mono.astype(np.float32), orig_sr=sr, target_sr=16000)
    f0, vflag, vprob = librosa.pyin(y, fmin=65, fmax=1000, sr=16000, frame_length=1024, hop_length=320)
    voiced = f0[vflag & np.isfinite(f0)]
    both = vflag[1:] & vflag[:-1] & np.isfinite(f0[1:]) & np.isfinite(f0[:-1])
    dc = np.abs(1200 * np.log2(f0[1:][both] / f0[:-1][both])) if both.any() else np.array([])
    return {
        'steady_frame_ratio': round(float(np.mean(dc < 30)), 3) if len(dc) else None,
        'voiced_frame_ratio': round(float(np.mean(vflag)), 3),
        'median_f0_hz': round(float(np.median(voiced)), 1) if len(voiced) else None,
        'f0_p10_hz': round(float(np.percentile(voiced, 10)), 1) if len(voiced) else None,
        'f0_p90_hz': round(float(np.percentile(voiced, 90)), 1) if len(voiced) else None,
        'method': 'librosa.pyin 65-1000 Hz on 16 kHz mono, hop 20 ms',
    }


def gender_guess(f0):
    if f0 is None:
        return 'unknown'
    # singing f0 overlaps a lot between voices: only call it outside 180-250 Hz
    if f0 < 180:
        return 'male'
    if f0 > 250:
        return 'female'
    return 'unknown'


def energy_share(voc, others):
    ev = float((voc ** 2).sum())
    eo = float(sum((o ** 2).sum() for o in others))
    return ev / (ev + eo + 1e-12)


# ---------------- screen ----------------
def cmd_screen():
    cands = json.load(open(f'{SCRIPTS}/c1_candidates.json'))
    res = []
    out = f'{W}/screen.json'
    if os.path.exists(out):
        res = json.load(open(out))
    done = {r['id'] for r in res}
    for c in cands['songs']:
        if c['id'] in done:
            continue
        status('screen', state='running', current=c['id'])
        try:
            p = curl(c['download_url'], f"{W}/cand/{c['id']}{os.path.splitext(c['download_url'])[1]}")
            wav = decode(p)
            dur = wav.shape[1] / SR
            t0 = min(45.0, max(0.0, dur / 2 - 30))
            seg = wav[:, int(t0 * SR):int((t0 + 60) * SR)]
            t = time.time()
            st = separate(seg)
            sep_s = time.time() - t
            v = st['vocals']
            share = energy_share(v, [st['drums'], st['bass'], st['other']])
            act, _ = active_mask(v)
            f0 = f0_stats(v.mean(0))
            res.append(dict(id=c['id'], title=c['title'], artist=c['artist'], duration_s=round(dur, 1), chunk=[t0, t0 + 60],
                            vocal_energy_share=round(share, 3), vocal_active_ratio=round(float(act.mean()), 3),
                            drums_energy_share=round(energy_share(st['drums'], [v, st['bass'], st['other']]), 3),
                            f0=f0, gender_guess=gender_guess(f0['median_f0_hz']), demucs_seconds=round(sep_s, 1)))
        except Exception as e:
            res.append(dict(id=c['id'], error=repr(e)[:300]))
        json.dump(res, open(out, 'w'), indent=1)
        publish(out, f'{R}/logs/c1_screen.json')
    status('screen', state='done', n=len(res))


# ---------------- refs ----------------
def best_window(mono, length_s=12.0, step_s=0.5):
    # skip the start (field recordings often open with speech) and the last 8 s
    act, db = active_mask(mono, -28)
    hop = 1024 / SR
    L = int(length_s / hop)
    S = max(1, int(step_s / hop))
    best = (-1, 0)
    cs = np.concatenate([[0], np.cumsum(act)])
    dur = len(mono) / SR
    lo = int(min(max(15.0, 0.15 * dur), max(0.0, dur - length_s - 8)) / hop)
    hi = max(lo + 1, len(act) - L - int(8 / hop))
    for i in range(lo, hi, S):
        r = (cs[i + L] - cs[i]) / L
        if r > best[0]:
            best = (r, i)
    return best[1] * hop, best[0]


def cmd_refs(*ids):
    cands = json.load(open(f'{SCRIPTS}/c1_candidates.json'))['refs']
    results = []
    if ids:
        cands = [c for c in cands if c['id'] in ids]
        if os.path.exists(f'{W}/refs_screen.json'):
            results = [r for r in json.load(open(f'{W}/refs_screen.json')) if r['id'] not in ids]
    for c in cands:
        status('refs', state='running', current=c['id'])
        try:
            p = curl(c['download_url'], f"{W}/refs_src/{c['id']}{os.path.splitext(c['download_url'])[1]}")
            st2 = decode(p, ch=2)
            sep = separate(st2)
            share_full = energy_share(sep['vocals'], [sep['drums'], sep['bass'], sep['other']])
            L = c.get('length_s', 12.0)
            t0, ar = best_window(sep['vocals'].mean(0), L)
            a0, a1 = int(t0 * SR), int((t0 + L) * SR)
            share_win = energy_share(sep['vocals'][:, a0:a1], [sep[k][:, a0:a1] for k in ('drums', 'bass', 'other')])
            use_stem = share_win < 0.98  # the original is drier and artifact-free when the window is unaccompanied
            mono = (sep['vocals'] if use_stem else st2).mean(0)
            seg = mono[a0:a1].copy()
            f = f0_stats(seg)
            act, db = active_mask(seg, -28)
            gap_floor = float(np.percentile(db, 10) - np.percentile(db, 90))
            c = dict(c, vocal_energy_share_full=round(share_full, 3), vocal_energy_share_window=round(share_win, 3),
                     source_signal='demucs vocal stem' if use_stem else 'original recording (window unaccompanied: Demucs vocal share >= 0.98)')
            results.append(dict(c, window=[round(t0, 2), round(t0 + c.get('length_s', 12.0), 2)], active_ratio=round(ar, 3), f0=f,
                                gap_floor_db=round(gap_floor, 1), gender_measured=gender_guess(f['median_f0_hz'])))
            # write candidate wav
            fade = int(0.02 * SR)
            seg[:fade] *= np.linspace(0, 1, fade)
            seg[-fade:] *= np.linspace(1, 0, fade)
            rms = np.sqrt((seg ** 2).mean())
            seg *= 10 ** (-20 / 20) / (rms + 1e-9)
            pk = np.abs(seg).max()
            if pk > 0.89:
                seg *= 0.89 / pk
            sf.write(f"{W}/refs_src/{c['id']}_win.wav", seg, SR, subtype='PCM_16')
        except Exception as e:
            results.append(dict(c, error=repr(e)[:300]))
            traceback.print_exc()
    json.dump(results, open(f'{W}/refs_screen.json', 'w'), indent=1, ensure_ascii=False)
    publish(f'{W}/refs_screen.json', f'{R}/logs/c1_refs_screen.json')
    status('refs', state='screened', n=len(results))


def cmd_refs_publish(*pairs):
    """pairs like voice_a=<cand_id> voice_b=<cand_id>"""
    scr = {r['id']: r for r in json.load(open(f'{W}/refs_screen.json'))}
    out = []
    for p in pairs:
        vid, cid = p.split('=')
        r = scr[cid]
        r.update(json.load(open(f'{SCRIPTS}/c1_candidates.json')).get('ref_desc', {}).get(vid, {}))
        publish(f"{W}/refs_src/{cid}_win.wav", f'{R}/refs/{vid}.wav')
        out.append(dict(id=vid, file=f'{vid}.wav', description_zh=r['description_zh'], description_en=r['description_en'],
                        gender_guess=r.get('gender_meta') or r['gender_measured'], gender_basis=(f"performer listing (not measured); f0 guess: {r['gender_measured']}" if r.get('gender_meta') else 'median f0'), median_f0_hz=r['f0']['median_f0_hz'],
                        source_signal=r['source_signal'], source_url=r['source_url'], download_url=r['download_url'], excerpt_in_source=r['window'],
                        license=r['license'], license_url=r['license_url'], attribution=r['attribution'],
                        measured=dict(steady_frame_ratio=r['f0'].get('steady_frame_ratio'), vocal_energy_share_window=r['vocal_energy_share_window'], vocal_energy_share_full=r['vocal_energy_share_full'], voiced_frame_ratio=r['f0']['voiced_frame_ratio'], active_ratio=r['active_ratio'],
                                      gap_floor_db=r['gap_floor_db'], f0_p10_hz=r['f0']['f0_p10_hz'], f0_p90_hz=r['f0']['f0_p90_hz'],
                                      method='active = 46 ms RMS frames within 28 dB of the 95th percentile; f0 by pyin'),
                        sr=SR, channels=1, duration_s=round(r['window'][1] - r['window'][0], 2)))
    publish_json(out, f'{R}/refs/refs.json')
    json.dump(out, open(f'{W}/refs.json', 'w'), indent=1, ensure_ascii=False)
    update_manifest()
    status('refs', state='published', refs=[o['id'] for o in out])


# ---------------- song ----------------
def krumhansl_key(chroma_mean):
    maj = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    mnr = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    names = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
    best = []
    for k in range(12):
        for prof, mode in ((maj, 'major'), (mnr, 'minor')):
            best.append((np.corrcoef(np.roll(prof, k), chroma_mean)[0, 1], f'{names[k]} {mode}'))
    best.sort(reverse=True)
    return best[0][1], round(float(best[0][0]), 3), best[1][1], round(float(best[1][0]), 3)


def choose_excerpt(vocal, mix, dur, beats, target=(70.0, 88.0)):
    """Score windows of 80 s by vocal activity; snap start/end to beats; prefer the most repeated (chorus-like) material."""
    import librosa
    act, db = active_mask(vocal, -30)
    hop = 1024 / SR
    # repetition score: chroma self-similarity of mix, per 1 s
    y = librosa.resample(mix.mean(0), orig_sr=SR, target_sr=22050)
    ch = librosa.feature.chroma_cqt(y=y, sr=22050, hop_length=2048)
    ch = librosa.util.sync(ch, np.arange(0, ch.shape[1], int(22050 / 2048 * 2)))  # ~2 s blocks
    chn = ch / (np.linalg.norm(ch, axis=0, keepdims=True) + 1e-9)
    S = chn.T @ chn
    np.fill_diagonal(S, 0)
    rep = np.sort(S, axis=1)[:, -3:].mean(1)  # how well each 2 s block is echoed elsewhere
    blk = 2048 * int(22050 / 2048 * 2) / 22050
    L = 80.0
    if dur <= target[1]:
        return 0.0, dur, {}
    best = None
    for t0 in np.arange(0, dur - L + 0.01, 1.0):
        a = act[int(t0 / hop):int((t0 + L) / hop)].mean()
        r = rep[int(t0 / blk):int((t0 + L) / blk)].mean()
        # singing in the first and last 4 s matters (do not start mid-silence for long)
        sc = a + 0.5 * r
        if best is None or sc > best[0]:
            best = (sc, t0, a, r)
    _, t0, a, r = best
    b = np.asarray(beats)
    if len(b) > 8:
        t0s = b[np.argmin(np.abs(b - t0))]
        ends = b[(b >= t0s + target[0]) & (b <= t0s + min(target[1], 84.0))]
        t1s = ends[np.argmin(np.abs(ends - (t0s + L)))] if len(ends) else t0s + L
        t0, t1 = float(t0s), float(t1s)
    else:
        t1 = t0 + L
    t1 = min(t1, dur, t0 + target[1])
    return float(t0), float(t1), dict(window_vocal_active=round(float(a), 3), window_repetition=round(float(r), 3))


def write16(path, x):
    """x: (ch, n) or (n,)"""
    sf.write(path, x.T if x.ndim == 2 else x, SR, subtype='PCM_16')


def cmd_song(cid, origin='cc', src_path=None, meta=None):
    if meta is None:
        cands = {c['id']: c for c in json.load(open(f'{SCRIPTS}/c1_candidates.json'))['songs']}
        meta = cands[cid]
    sid = meta.get('song_id', cid)
    status('song_' + sid, state='downloading')
    if src_path is None:
        src_path = curl(meta['download_url'], f"{W}/cand/{cid}{os.path.splitext(meta['download_url'])[1]}")
    wav = decode(src_path)
    dur = wav.shape[1] / SR
    status('song_' + sid, state='demucs', duration_s=round(dur, 1))
    t = time.time()
    st = separate(wav)
    sep_s = time.time() - t
    status('song_' + sid, state='analysing', demucs_seconds=round(sep_s, 1))
    stems = {'mix': wav, 'vocals': st['vocals'], 'drums': st['drums'], 'bass': st['bass'], 'other': st['other']}
    pk = max(float(np.abs(v).max()) for v in stems.values())
    gain = 1.0 if pk <= 0.999 else 0.999 / pk
    od = f'{W}/work/{sid}'
    os.makedirs(od + '/excerpt', exist_ok=True)
    import librosa
    y22 = librosa.resample(wav.mean(0), orig_sr=SR, target_sr=22050)
    tempo, beats = librosa.beat.beat_track(y=y22, sr=22050, units='time')
    tempo = float(np.atleast_1d(tempo)[0])
    harm = (st['bass'] + st['other']).mean(0)
    h22 = librosa.resample(harm, orig_sr=SR, target_sr=22050)
    chroma = librosa.feature.chroma_cqt(y=h22, sr=22050, hop_length=2048).mean(1)
    key, kc, key2, kc2 = krumhansl_key(chroma)
    t0, t1, wininfo = choose_excerpt(st['vocals'], wav, dur, beats)
    a, b = int(round(t0 * SR)), int(round(t1 * SR))
    N = b - a
    fade = int(0.02 * SR)
    ramp = np.ones(N, dtype=np.float32)
    ramp[:fade] = np.linspace(0, 1, fade)
    ramp[-fade:] = np.linspace(1, 0, fade)
    for name, x in stems.items():
        write16(f'{od}/{name}.wav', np.clip(x * gain, -1, 1))
        write16(f'{od}/excerpt/{name}.wav', np.clip(x[:, a:b] * gain * ramp, -1, 1))
    ev = stems['vocals'][:, a:b]
    f0 = f0_stats(ev.mean(0))
    act, _ = active_mask(ev, -30)
    clar = dict(vocal_energy_share=round(energy_share(ev, [stems[k][:, a:b] for k in ('drums', 'bass', 'other')]), 3),
                vocal_active_ratio=round(float(act.mean()), 3), voiced_frame_ratio=f0['voiced_frame_ratio'],
                drums_energy_share=round(energy_share(stems['drums'][:, a:b], [stems[k][:, a:b] for k in ('vocals', 'bass', 'other')]), 3),
                f0_p10_hz=f0['f0_p10_hz'], f0_p90_hz=f0['f0_p90_hz'], **wininfo,
                method='excerpt only; energy share = sum of squares of the Demucs vocal stem over all four stems; active = 46 ms RMS frames within 30 dB of the 95th percentile; voiced by librosa.pyin')
    # verify sample counts
    counts = {n: sf.info(f'{od}/excerpt/{n}.wav').frames for n in stems}
    assert len(set(counts.values())) == 1, counts
    entry = dict(id=sid, title=meta['title'], title_ascii=ascii_title(meta.get('title_ascii') or meta['title']) or sid[:21], artist=meta['artist'],
                 origin=origin, source_url=meta.get('source_url'), download_url=meta.get('download_url'), license=meta.get('license'),
                 license_url=meta.get('license_url'), attribution=meta.get('attribution'), duration_s=round(dur, 2), sr=SR,
                 bpm=round(tempo, 1), bpm_method='librosa.beat.beat_track on the full mix (estimate; half/double tempo possible)',
                 key=key, key_method=f'Krumhansl-Schmuckler on mean CQT chroma of bass+other stems (r={kc}; runner-up {key2} r={kc2})',
                 singer_gender_guess=meta.get('gender_meta') or gender_guess(f0['median_f0_hz']), singer_gender_basis=('artist metadata (not measured); f0 guess: ' + gender_guess(f0['median_f0_hz'])) if meta.get('gender_meta') else 'median f0 (<180 Hz male, >250 Hz female)', vocal_median_f0_hz=f0['median_f0_hz'],
                 excerpt=[round(t0, 3), round(t1, 3)], excerpt_frames=int(N), excerpt_method='80 s window maximising vocal activity + 0.5 x chroma repetition, snapped to beats; 20 ms fades',
                 vocal_clarity=clar, demucs=dict(model='htdemucs_ft', shifts=1, overlap=0.25, seconds=round(sep_s, 1), gain_applied=round(gain, 4)),
                 rank=meta.get('rank', 9), status='stems_done')
    json.dump(entry, open(f'{od}/song.json', 'w'), indent=1, ensure_ascii=False)
    status('song_' + sid, state='publishing')
    dst = f'{R}/stems/{sid}'
    for name in stems:
        publish(f'{od}/{name}.wav', f'{dst}/{name}.wav')
        publish(f'{od}/excerpt/{name}.wav', f'{dst}/excerpt/{name}.wav')
    publish(f'{od}/song.json', f'{dst}/song.json')
    update_manifest()
    with open(f'{dst}/DONE.tmp_c1', 'w') as f:
        f.write(json.dumps(dict(time=now(), excerpt_frames=int(N))) + '\n')
    os.replace(f'{dst}/DONE.tmp_c1', f'{dst}/DONE')
    status('song_' + sid, state='done', excerpt=[t0, t1], N=int(N))
    return entry


def ascii_title(s):
    import unicodedata
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode()
    s = re.sub(r'\s+', ' ', s).strip()
    return s[:21].rstrip()


def update_manifest():
    songs = []
    sd = f'{R}/stems'
    order = []
    for d in sorted(os.listdir(sd)):
        p = f'{sd}/{d}/song.json'
        if os.path.isdir(f'{sd}/{d}') and os.path.exists(p) and not os.path.exists(f'{sd}/{d}/REJECTED'):
            e = json.load(open(p))
            order.append(e)
    order.sort(key=lambda e: (e['origin'] != 'user', e.get('rank', 9), e['id']))
    refs = json.load(open(f'{R}/refs/refs.json')) if os.path.exists(f'{R}/refs/refs.json') else []
    publish_json(dict(schema=1, updated=now(), songs=order, refs=refs), f'{sd}/manifest.json')


# ---------------- user songs ----------------
def cmd_user():
    d = f'{R}/input_song'
    exts = ('.mp3', '.m4a', '.flac', '.wav', '.ogg', '.aac')
    for fn in sorted(os.listdir(d)):
        if not fn.lower().endswith(exts):
            continue
        base = re.sub(r'[^a-z0-9]+', '_', os.path.splitext(fn)[0].lower()).strip('_')
        if len(base) < 3:  # non-ASCII names (e.g. 送别.mp3) slugify to nothing: use a short hash
            base = (base + '_' if base else '') + hashlib.sha1(fn.encode()).hexdigest()[:8]
        sid = ('user_' + base)[:32].rstrip('_')
        if os.path.exists(f'{R}/stems/{sid}/DONE'):
            print('already done', sid)
            continue
        local = f'{W}/work/{sid}_src{os.path.splitext(fn)[1].lower()}'
        shutil.copyfile(f'{d}/{fn}', local)  # VM-local working copy only
        meta = dict(song_id=sid, title=os.path.splitext(fn)[0], title_ascii=ascii_title(os.path.splitext(fn)[0]) or sid[5:26], artist='(owner supplied)', source_url=None, license='owner-supplied, private',
                    license_url=None, attribution='owner-supplied file ' + fn, rank=0)
        cmd_song(sid, origin='user', src_path=local, meta=meta)


if __name__ == '__main__':
    cmd, *args = sys.argv[1:]
    try:
        {'screen': cmd_screen, 'refs': cmd_refs, 'refs_publish': cmd_refs_publish, 'song': cmd_song, 'user': cmd_user,
         'manifest': update_manifest}[cmd](*args)
    except Exception as e:
        traceback.print_exc()
        status('error_' + cmd, state='error', error=repr(e)[:500], args=args)
        sys.exit(1)
