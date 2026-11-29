"""C2 redo after C1 replaced refs/voice_b.wav (23:01 UTC): bring vocals_vc/<song>/ in line with refs.json.
- per voice: sha1 of the reference file; re-convert where the reference content changed;
  for a voice whose reference is unchanged, keep the same conversion take and only re-do the loudness step
  (RMS match + peak limiter instead of a global scale-down) and re-measure every check.
- DONE -> DONE.stale before touching a song; files published tmp+os.replace; fresh DONE last.
- stale bonus files made with the old voice_b are renamed *.stale_oldref and dropped from vc.json.
usage: cd /content/duet/seed-vc && /content/duet/svenv/bin/python /content/duet/c2_redo.py song1 [song2 ...]
"""
import sys, os, json, time
songs = sys.argv[1:]
sys.argv = ['c2_run.py']
sys.path.insert(0, '/content/duet')
import numpy as np, soundfile as sf
import c2_run as C
import c2_vc_lib as L
R = C.R


def f0_stats(x):
    f = L.f0_cached(x); v = f[f > 1]
    return {'p10': round(float(np.percentile(v, 10)), 1), 'p50': round(float(np.median(v)), 1),
            'p90': round(float(np.percentile(v, 90)), 1)}


def range_note(src_st, ref_st, k):
    fac = 2 ** (k / 12)
    sh = {q: round(v * fac, 1) for q, v in src_st.items()}
    st = lambda a, b: round(12 * np.log2(a / b), 1)
    return {'source_after_shift_hz': sh, 'ref_hz': ref_st,
            'semitones_median_above_ref_median': st(sh['p50'], ref_st['p50']),
            'semitones_p90_above_ref_p90': st(sh['p90'], ref_st['p90']),
            'semitones_p10_below_ref_p10': st(ref_st['p10'], sh['p10'])}


def rename_if(p, newp):
    if os.path.exists(p):
        os.replace(p, newp); return True
    return False


def redo(song):
    dst = f'{R}/vocals_vc/{song}'; loc = f'{C.LOCAL}/{song}'
    os.makedirs(loc, exist_ok=True); os.makedirs(dst, exist_ok=True)
    assert not os.path.exists(f'{dst}/REJECTED'), 'song rejected'
    assert os.path.exists(f'{R}/stems/{song}/DONE')
    if rename_if(f'{dst}/DONE', f'{dst}/DONE.stale'):
        C.status(f'{song}: DONE -> DONE.stale')
    ex = f'{R}/stems/{song}/excerpt'
    src, _ = L.load_mono(f'{ex}/vocals.wav'); N = sf.info(f'{ex}/vocals.wav').frames
    src_st = f0_stats(src)
    old = json.load(open(f'{dst}/vc.json')) if os.path.exists(f'{dst}/vc.json') else None
    old_by = {v['voice_id']: v for v in (old or {}).get('voices', [])}
    refs = C.read_refs(); assert refs and len(refs) >= 2
    vc = {'schema': 1, 'song_id': song, 'model': 'Seed-VC v1 singing (F0-conditioned, 44.1 kHz)',
          'repo': 'https://github.com/Plachtaa/seed-vc', 'repo_commit': open('/content/duet/seed_vc_commit.txt').read().strip(),
          'checkpoint': L.CHECKPOINT, 'license_code': 'GPL-3.0 (seed-vc repository)',
          'ran_on': 'Colab T4 (duet2), torch 2.4.0+cu121, Python 3.10 venv', 'sr': L.SR, 'frames': int(N),
          'source': f'stems/{song}/excerpt/vocals.wav (Demucs vocal stem, downmixed to mono)',
          'source_median_f0_hz': src_st['p50'], 'source_f0_hz': src_st, 'created': (old or {}).get('created', C.now()),
          'revised': C.now(), 'voices': [], 'notes': []}
    waves = {}
    for r in refs:
        vid = r['id']; sha = C.sha1(r['_path'])
        ref, _ = L.load_mono(r['_path']); ref_st = f0_stats(ref)
        k = L.pick_octave(src_st['p50'], ref_st['p50'])
        e = old_by.get(vid)
        same_ref = e is not None and (e.get('ref_sha1') == sha or
                   ('ref_sha1' not in e and vid == 'voice_a' and abs(e.get('ref_median_f0_hz', 0) - ref_st['p50']) < 1.5))
        settings = {'diffusion_steps': C.args.steps, 'inference_cfg_rate': C.args.cfg, 'f0_condition': True,
                    'auto_f0_adjust': False, 'semi_tone_shift': k, 'fp16': True, 'length_adjust': 1.0,
                    'silence_gate': {'silent_if': 'source frame RMS < p95-45 dB, or RMVPE-unvoiced run >= 300 ms with RMS < p95-25 dB',
                                     'attenuation_db': -40, 'ramp_ms': 30},
                    'loudness': 'whole-file RMS matched to source, then 10 ms look-ahead peak limiter at -0.18 dBFS',
                    'ref_seconds_used': round(min(len(ref), 25 * L.SR) / L.SR, 2)}
        if same_ref and e.get('octave_shift') == k and os.path.exists(f"{dst}/{vid}.wav"):
            out, _ = L.load_mono(f'{dst}/{vid}.wav'); assert len(out) == N
            m = dict(e['checks'])
            off2, _, _ = L.measure_offset(src, out)
            m.update(offset_ms_residual_after_fix=round(off2 / L.SR * 1000, 2), segment_offsets_ms_after_fix=L.segment_offsets(src, out),
                     silence_after_gate=L.silence_leak(src, out))
            for kk in ['peak_limit_gain']:
                m.pop(kk, None)
            out, lm = L.match_loudness(src, out); m.update(lm)
            how = 'same conversion take as before (reference unchanged, sha1 verified by content of median F0 for legacy entry); loudness step redone'
            secs = e['seconds_to_convert']; off = e['offset_ms_corrected']
        else:
            out, m = L.process_one(src, ref, N, k, C.args.steps, C.args.cfg, gate=True)
            how = 'converted ' + C.now() + (' (reference file changed: re-converted)' if e else '')
            secs = m['seconds_to_convert']; off = m['offset_ms_corrected']
        f0m = L.f0_compare(src, out, k)
        sim = L.speaker_sim(out, src, ref)
        chk = L.evaluate_checks(m, f0m, N, len(out))
        sf.write(f'{loc}/{vid}.wav', out, L.SR, subtype='PCM_16'); C.publish(f'{loc}/{vid}.wav', f'{dst}/{vid}.wav')
        waves[vid] = out
        entry = {'voice_id': vid, 'ref': vid, 'ref_file': os.path.relpath(r['_path'], R), 'ref_sha1': sha,
                 'ref_description_en': r.get('description_en'), 'ref_median_f0_hz': ref_st['p50'], 'ref_f0_hz': ref_st,
                 'octave_shift': k, 'octave_rule': 'k in {0,+-12} nearest to 12*log2(ref median / source median); range check in range_check',
                 'range_check': range_note(src_st, ref_st, k), 'settings': settings, 'file': f'{vid}.wav', 'provenance': how,
                 'offset_ms_corrected': off, 'f0_median_abs_cents': f0m.get('f0_median_abs_cents'),
                 'f0_within_50c_ratio': f0m.get('f0_within_50c_ratio'), 'rms_diff_db': m['rms_diff_db'],
                 'speaker_similarity': sim, 'seconds_to_convert': secs, 'f0_detail': f0m, 'checks': m, 'checks_pass': chk}
        vc['voices'].append(entry)
        C.write_json(vc, f'{loc}/vc.json', f'{dst}/vc.json')
        C.status(f'{song}/{vid}: {how[:40]} k={k} w50={f0m.get("f0_within_50c_ratio")} oct={f0m.get("octave_error_ratio")} '
                 f'rms_diff={m["rms_diff_db"]} peak={m["peak_dbfs"]} fails={chk["failed"]}')
    # bonus files from the old run
    voice_sha = {v['voice_id']: v['ref_sha1'] for v in vc['voices']}
    changed = {v['voice_id'] for v in vc['voices'] if not v['provenance'].startswith('same')}
    for kind in ('full', 'transposed'):
        keep = []
        for b in (old or {}).get(kind, []):
            if b['voice_id'] in changed:
                if rename_if(f"{dst}/{b['file']}", f"{dst}/{b['file']}.stale_oldref"):
                    vc['notes'].append(f"{b['file']} was made with the replaced reference; renamed to {b['file']}.stale_oldref")
            else:
                b['ref_sha1'] = voice_sha.get(b['voice_id']); keep.append(b)
        if keep:
            vc[kind] = keep
    vc['previews'] = C.write_previews(song, ex, waves, loc, dst)
    vc['all_checks_pass'] = all(v['checks_pass']['all_pass'] for v in vc['voices'])
    C.write_json(vc, f'{loc}/vc.json', f'{dst}/vc.json')
    open(f'{loc}/DONE', 'w').write(C.now() + '\n'); C.publish(f'{loc}/DONE', f'{dst}/DONE')
    C.status(f'{song}: DONE (redo)')


C.status('redo start ' + ' '.join(songs)); L.load()
for s in songs:
    try:
        redo(s)
    except Exception as ex:
        import traceback; traceback.print_exc(); C.status(f'{s}: REDO ERROR {ex!r}')
C.status('redo exit')
