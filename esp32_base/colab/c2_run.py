"""C2 stage runner: Seed-VC conversion of every song's excerpt vocal into every reference voice.

Run on Colab duet2:
  cd /content/duet/seed-vc && nohup /content/duet/svenv/bin/python /content/duet/c2_run.py [--song ID] [--once] \
      [--steps 30] [--max-wait-min 120] [--bonus] > /content/duet/logs/c2_run.log 2>&1 &
Waits for R/stems/<song>/DONE and R/refs/refs.json, writes R/vocals_vc/<song>/{<voice>.wav, preview_*.wav, vc.json, DONE}.
Songs whose R/vocals_vc/<song>/DONE exists are skipped (delete nothing: to redo a song use --force).
Status: R/status/c2.json and /content/duet/c2_status.json.
"""
import sys, os, json, time, shutil, argparse, datetime, subprocess
sys.path.insert(0, '/content/duet')
import numpy as np, soundfile as sf
import c2_vc_lib as L

R = '/content/drive/MyDrive/duet_colab_run'
LOCAL = '/content/duet/vc_out'
ap = argparse.ArgumentParser()
ap.add_argument('--song', default=None)
ap.add_argument('--once', action='store_true', help='process what is ready and exit')
ap.add_argument('--force', action='store_true')
ap.add_argument('--steps', type=int, default=30)
ap.add_argument('--cfg', type=float, default=0.7)
ap.add_argument('--max-wait-min', type=float, default=120)
ap.add_argument('--bonus', action='store_true', help='after all songs: transposed versions')
ap.add_argument('--bonus-min-songs', type=int, default=2)
args = ap.parse_args()
BONUS_MIN_SONGS = args.bonus_min_songs

FAILS = {}
STATUS = {'stage': 'c2_seedvc', 'started': datetime.datetime.utcnow().isoformat() + 'Z', 'songs': {}, 'events': []}


def now():
    return datetime.datetime.utcnow().isoformat(timespec='seconds') + 'Z'


def status(msg=None):
    if msg:
        STATUS['events'].append(f'{now()} {msg}'); print(now(), msg, flush=True)
    STATUS['updated'] = now()
    s = json.dumps(STATUS, indent=1)
    open('/content/duet/c2_status.json', 'w').write(s)
    try:
        os.makedirs(f'{R}/status', exist_ok=True)
        open(f'{R}/status/.c2.json.tmp', 'w').write(s); os.replace(f'{R}/status/.c2.json.tmp', f'{R}/status/c2.json')
    except Exception as e:
        print('status write failed', e)


def sha1(p):
    import hashlib
    return hashlib.sha1(open(p, 'rb').read()).hexdigest()


def publish(local, dest):
    """copy to a temporary name on Drive, then rename (atomic for readers)."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = os.path.join(os.path.dirname(dest), '.tmp_' + os.path.basename(dest))
    shutil.copyfile(local, tmp); os.replace(tmp, dest)


def write_json(obj, local, dest):
    json.dump(obj, open(local, 'w'), indent=1, ensure_ascii=False,
              default=lambda o: o.item() if hasattr(o, 'item') else str(o)); publish(local, dest)


def read_refs():
    p = f'{R}/refs/refs.json'
    if not os.path.exists(p):
        return None
    try:
        refs = json.load(open(p))
    except Exception:
        return None
    if isinstance(refs, dict):
        refs = refs.get('refs', [])
    out = []
    for r in refs:
        f = r.get('file') or f"{r['id']}.wav"
        if not os.path.isabs(f):
            f = os.path.join(R, 'refs', os.path.basename(f)) if not os.path.exists(os.path.join(R, f)) else os.path.join(R, f)
        try:
            ok = sf.info(f).frames > L.SR * 3
        except Exception:
            ok = False
        if not ok:
            return None  # every entry of refs.json must resolve (Drive may still be syncing)
        out.append(dict(r, _path=f))
    return out if len(out) >= 2 else None


def stems_complete(d, meta):
    """vocals/bass/other of the excerpt all open with the same frame count (= manifest excerpt_frames if given)."""
    try:
        fr = {sf.info(f'{R}/stems/{d}/excerpt/{s}.wav').frames for s in ('vocals', 'bass', 'other')}
    except Exception:
        return False
    if len(fr) != 1:
        return False
    want = (meta or {}).get('excerpt_frames')
    return want is None or int(want) == fr.pop()


def ready_songs():
    order = {}
    try:
        man = json.load(open(f'{R}/stems/manifest.json'))
        for i, s in enumerate(man.get('songs', [])):
            order[s['id']] = (0 if s.get('origin') == 'user' else 1, i, s)
    except Exception:
        man = None
    ids = []
    if os.path.isdir(f'{R}/stems'):
        for d in os.listdir(f'{R}/stems'):
            if os.path.exists(f'{R}/stems/{d}/DONE') and stems_complete(d, order.get(d, (0, 0, None))[2]):
                ids.append(d)
    ids.sort(key=lambda d: order.get(d, (0 if d.startswith('user_') else 1, 999, None))[:2])
    return ids, {k: v[2] for k, v in order.items()}


def to_stereo(x):
    return np.stack([x, x], axis=1) if x.ndim == 1 else x


def write_previews(song, ex, voices, loc, dst):
    bass, _ = sf.read(f'{ex}/bass.wav', dtype='float32', always_2d=True)
    other, _ = sf.read(f'{ex}/other.wav', dtype='float32', always_2d=True)
    voc, _ = sf.read(f'{ex}/vocals.wav', dtype='float32', always_2d=True)
    N = min(len(bass), len(other), len(voc))
    acc = bass[:N] + other[:N]
    mixes = {'original': voc[:N] + acc}
    for vid, w in voices.items():
        mixes[vid] = to_stereo(w[:N]) + acc
    peak = max(float(np.max(np.abs(m))) for m in mixes.values())
    gain = min(1.0, 0.891 / peak)  # all previews share one gain; peak <= -1 dBFS
    info = {'gain_db': round(20 * np.log10(gain), 2), 'contents': 'vocal + bass + other of the excerpt (no drums), unity sum then one common gain', 'files': []}
    for vid, m in mixes.items():
        name = f'preview_{vid}__nodrums.wav'
        sf.write(f'{loc}/{name}', m * gain, L.SR, subtype='PCM_16')
        publish(f'{loc}/{name}', f'{dst}/{name}')
        info['files'].append(name)
    return info


def do_song(song, refs, meta):
    ex = f'{R}/stems/{song}/excerpt'
    loc = f'{LOCAL}/{song}'; dst = f'{R}/vocals_vc/{song}'
    os.makedirs(loc, exist_ok=True)
    src, src_sr = L.load_mono(f'{ex}/vocals.wav')
    info = sf.info(f'{ex}/vocals.wav')
    N = info.frames
    assert src_sr == L.SR, f'excerpt sr {src_sr}'
    src_f0, src_voiced = L.median_f0(src)
    vc = {'schema': 1, 'song_id': song, 'model': 'Seed-VC v1 singing (F0-conditioned, 44.1 kHz)',
          'repo': 'https://github.com/Plachtaa/seed-vc', 'repo_commit': open('/content/duet/seed_vc_commit.txt').read().strip(),
          'checkpoint': L.CHECKPOINT, 'license_code': 'GPL-3.0 (seed-vc repository)',
          'ran_on': 'Colab T4 (duet2), torch 2.4.0+cu121, Python 3.10 venv', 'sr': L.SR, 'frames': int(N),
          'source': f'stems/{song}/excerpt/vocals.wav (Demucs vocal stem, downmixed to mono)',
          'source_median_f0_hz': round(src_f0, 1), 'source_voiced_ratio': round(src_voiced, 3),
          'created': now(), 'voices': [], 'notes': []}
    if meta:
        vc['manifest_vocal_median_f0_hz'] = meta.get('vocal_median_f0_hz')
    STATUS['songs'][song] = {'state': 'converting', 'voices': []}; status(f'{song}: start, N={N}, src F0 {src_f0:.1f} Hz')
    waves = {}
    for r in refs:
        vid = r['id']
        ref, _ = L.load_mono(r['_path'])
        ref_f0, _ = L.median_f0(ref)
        k = L.pick_octave(src_f0, ref_f0)
        settings = {'diffusion_steps': args.steps, 'inference_cfg_rate': args.cfg, 'f0_condition': True,
                    'auto_f0_adjust': False, 'semi_tone_shift': k, 'fp16': True, 'length_adjust': 1.0,
                    'silence_gate': {'silent_if': 'source frame RMS < p95-45 dB, or RMVPE-unvoiced run >= 300 ms with RMS < p95-25 dB', 'attenuation_db': -40, 'ramp_ms': 30},
                    'ref_seconds_used': round(min(len(ref), 25 * L.SR) / L.SR, 2)}
        out, m = L.process_one(src, ref, N, k, args.steps, args.cfg, gate=True)
        f0m = L.f0_compare(src, out, k)
        sim = L.speaker_sim(out, src, ref)
        name = f'{vid}.wav'
        sf.write(f'{loc}/{name}', out, L.SR, subtype='PCM_16')
        publish(f'{loc}/{name}', f'{dst}/{name}')
        waves[vid] = out
        entry = {'voice_id': vid, 'ref': vid, 'ref_file': os.path.relpath(r['_path'], R), 'ref_median_f0_hz': round(ref_f0, 1),
                 'octave_shift': k, 'settings': settings, 'file': name,
                 'offset_ms_corrected': m['offset_ms_corrected'],
                 'f0_median_abs_cents': f0m.get('f0_median_abs_cents'), 'f0_within_50c_ratio': f0m.get('f0_within_50c_ratio'),
                 'rms_diff_db': m['rms_diff_db'], 'speaker_similarity': sim, 'seconds_to_convert': m['seconds_to_convert'],
                 'f0_detail': f0m, 'checks': m, 'ref_sha1': sha1(r['_path']),
                 'checks_pass': L.evaluate_checks(m, f0m, N, len(out))}
        vc['voices'].append(entry)
        STATUS['songs'][song]['voices'].append(vid)
        write_json(vc, f'{loc}/vc.json', f'{dst}/vc.json')
        status(f'{song}/{vid}: k={k} {m["seconds_to_convert"]}s off={m["offset_ms_corrected"]}ms '
               f'cents={f0m.get("f0_median_abs_cents")} w50={f0m.get("f0_within_50c_ratio")} oct_err={f0m.get("octave_error_ratio")} '
               f'sim={sim["converted_vs_ref"]} (src {sim["source_vs_ref"]})')
    vc['previews'] = write_previews(song, ex, waves, loc, dst)
    write_json(vc, f'{loc}/vc.json', f'{dst}/vc.json')
    open(f'{loc}/DONE', 'w').write(now() + '\n'); publish(f'{loc}/DONE', f'{dst}/DONE')
    STATUS['songs'][song]['state'] = 'done'; status(f'{song}: DONE')
    return vc


def bonus_transposed(song, refs, meta=None):
    """Opposite-gender voice: one extra version shifted by k semitones (k = nearest semitone to the ref's median F0),
    written as <voice>__st<k>.wav, k recorded in vc.json under 'transposed'."""
    dst = f'{R}/vocals_vc/{song}'; loc = f'{LOCAL}/{song}'
    vc = json.load(open(f'{dst}/vc.json'))
    if vc.get('transposed'):
        return
    src, _ = L.load_mono(f'{R}/stems/{song}/excerpt/vocals.wav'); N = len(src)
    src_f0 = vc['source_median_f0_hz']
    vc['transposed'] = []
    singer = ((meta or {}).get('singer_gender_guess') or '').lower()
    gender = {r['id']: (r.get('gender_guess') or '').lower() for r in refs}
    for v in vc['voices']:
        g = gender.get(v['voice_id'], '')
        if singer and g:
            if g == singer:
                continue  # same gender as the song's singer
        elif v['octave_shift'] == 0:
            continue  # no gender info: fall back to register
        k = int(round(12 * np.log2(v['ref_median_f0_hz'] / src_f0)))
        if k in (0, 12, -12):
            continue
        ref, _ = L.load_mono(os.path.join(R, v['ref_file']))
        out, m = L.process_one(src, ref, N, k, args.steps, args.cfg, gate=True)
        f0m = L.f0_compare(src, out, k)
        name = f"{v['voice_id']}__st{k}.wav"
        sf.write(f'{loc}/{name}', out, L.SR, subtype='PCM_16'); publish(f'{loc}/{name}', f'{dst}/{name}')
        vc['transposed'].append({'voice_id': v['voice_id'], 'file': name, 'semitones': k,
                                 'why': 'nearest semitone to log2(ref median F0 / source median F0); NOT in the original key, '
                                        'needs a backing transposed by the same k',
                                 'f0_median_abs_cents': f0m.get('f0_median_abs_cents'),
                                 'f0_within_50c_ratio': f0m.get('f0_within_50c_ratio'), 'f0_detail': f0m, 'checks': m})
        status(f'{song}/{name}: bonus transposed k={k}')
    write_json(vc, f'{loc}/vc.json', f'{dst}/vc.json')


def bonus_full(song):
    """Full-length conversions under full/<voice>.wav, same octave_shift and settings as the excerpt voice."""
    dst = f'{R}/vocals_vc/{song}'; loc = f'{LOCAL}/{song}'
    vc = json.load(open(f'{dst}/vc.json'))
    if vc.get('full'):
        return
    full_src = f'{R}/stems/{song}/vocals.wav'
    src, _ = L.load_mono(full_src); N = sf.info(full_src).frames
    os.makedirs(f'{loc}/full', exist_ok=True)
    vc['full'] = []
    for v in vc['voices']:
        ref, _ = L.load_mono(os.path.join(R, v['ref_file']))
        out, m = L.process_one(src, ref, N, v['octave_shift'], args.steps, args.cfg, gate=True)
        f0m = L.f0_compare(src, out, v['octave_shift'])
        name = f"full/{v['voice_id']}.wav"
        sf.write(f'{loc}/{name}', out, L.SR, subtype='PCM_16'); publish(f'{loc}/{name}', f'{dst}/{name}')
        vc['full'].append({'voice_id': v['voice_id'], 'file': name, 'frames': int(N), 'source': f'stems/{song}/vocals.wav',
                           'octave_shift': v['octave_shift'], 'offset_ms_corrected': m['offset_ms_corrected'],
                           'f0_median_abs_cents': f0m.get('f0_median_abs_cents'), 'f0_within_50c_ratio': f0m.get('f0_within_50c_ratio'),
                           'rms_diff_db': m['rms_diff_db'], 'seconds_to_convert': m['seconds_to_convert'], 'f0_detail': f0m, 'checks': m})
        write_json(vc, f'{loc}/vc.json', f'{dst}/vc.json')
        status(f'{song}/{name}: bonus full-length {m["seconds_to_convert"]}s w50={f0m.get("f0_within_50c_ratio")}')


def main():
    subprocess.run('cd /content/duet/seed-vc && git rev-parse HEAD > /content/duet/seed_vc_commit.txt', shell=True)
    status('runner start'); L.load(); status(f'models loaded in {L._M["load_s"]:.1f}s')
    t0 = time.time(); done_ids = []
    while True:
        refs = read_refs()
        ids, meta = ready_songs()
        if args.song:
            ids = [i for i in ids if i == args.song]
        todo = [s for s in ids if args.force or not os.path.exists(f'{R}/vocals_vc/{s}/DONE')]
        todo = [s for s in todo if s not in done_ids]
        STATUS['waiting'] = {'refs_ready': bool(refs), 'songs_ready': ids, 'todo': todo}
        if refs and todo:
            s = todo[0]
            try:
                do_song(s, refs, meta.get(s)); done_ids.append(s)
            except Exception as e:
                import traceback; traceback.print_exc()
                FAILS[s] = FAILS.get(s, 0) + 1
                STATUS['songs'][s] = {'state': 'error', 'error': repr(e), 'attempts': FAILS[s]}
                status(f'{s}: ERROR attempt {FAILS[s]} {e!r}')
                if FAILS[s] >= 3:
                    done_ids.append(s)
                else:
                    time.sleep(30)
            continue
        status()
        if args.once or (args.song and args.song in done_ids):
            break
        if (time.time() - t0) / 60 > args.max_wait_min:
            status('max wait reached'); break
        # stop when the manifest's songs are all done and C1 has finished (no new songs for a while)
        time.sleep(30)
        if args.bonus and refs and ids and all(os.path.exists(f'{R}/vocals_vc/{s}/DONE') for s in ids) and len(ids) >= BONUS_MIN_SONGS:
            for s in ids:
                try:
                    bonus_transposed(s, refs, meta.get(s))
                except Exception as e:
                    status(f'{s}: bonus transposed error {e!r}')
            for s in ids:
                try:
                    bonus_full(s)
                except Exception as e:
                    status(f'{s}: bonus full error {e!r}')
            args.bonus = False
    status('runner exit')


if __name__ == '__main__':
    main()
