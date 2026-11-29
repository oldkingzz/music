"""C2 NIGHT stage B (batch-2 stage B + full-length mode + alignment fix) (svenv, Seed-VC) for ONE song whose stems are DONE: convert the excerpt vocal into every
reference voice (octave rule 0/+-12, alignment, RMS match + limiter, ref_sha1, checks), apply the batch gates,
publish only passing voices, write vc.json and DONE. No previews, no full-length, no transposed versions.
usage: cd /content/duet/seed-vc && /content/duet/svenv/bin/python /content/duet/c2b_vc.py <song_id>
"""
import sys, os, json, time
sid = sys.argv[1]
FULL = '--full' in sys.argv
sys.argv = ['c2_run.py']
sys.path.insert(0, '/content/duet')
import numpy as np, soundfile as sf
import c2_run as C
import c2_vc_lib as L
R = C.R
B = '/content/duet/night'
os.makedirs(B, exist_ok=True)
TRIM = os.environ.get('C2N_TRIM', '0') == '1'
if os.environ.get('C2B_DRY'):
    import shutil
    R = C.R = '/content/duet/dryR'; B = '/content/duet/batch_dry'; C.LOCAL = '/content/duet/vc_out_dry'
    if not os.path.exists(f'{R}/refs'):
        shutil.copytree(f'{C.R if False else "/content/drive/MyDrive/duet_colab_run"}/refs', f'{R}/refs')
GATE = dict(within_50c=0.90, octave_err=0.02)
STRUCT = ['length_exact_N', 'residual_offset_le_2ms', 'segment_offsets_le_5ms', 'rms_within_1db', 'no_clipping',
          'silence_leak_ge_30db_below_active', 'key_unchanged_median_signed_lt_25c']


def f0_stats(x):
    f = L.f0_cached(x); v = f[f > 1]
    return {'p10': round(float(np.percentile(v, 10)), 1), 'p50': round(float(np.median(v)), 1),
            'p90': round(float(np.percentile(v, 90)), 1)}


def main():
    t_start = time.time()
    dst = f'{R}/vocals_vc/{sid}'; loc = f'{C.LOCAL}/{sid}'
    os.makedirs(loc, exist_ok=True); os.makedirs(dst, exist_ok=True)
    marker = 'FULL_DONE' if FULL else 'DONE'
    global VCJ
    VCJ = 'vc_full.json' if FULL else 'vc.json'
    sub = 'full/' if FULL else ''
    os.makedirs(f'{dst}/full', exist_ok=True); os.makedirs(f'{loc}/full', exist_ok=True)
    if os.path.exists(f'{dst}/{marker}'):
        os.replace(f'{dst}/{marker}', f'{dst}/{marker}.stale')
    ex = f'{R}/stems/{sid}' if FULL else f'{R}/stems/{sid}/excerpt'
    src, _ = L.load_mono(f'{ex}/vocals.wav'); N = sf.info(f'{ex}/vocals.wav').frames
    try:
        man = {e['id']: e for e in json.load(open(f'{R}/stems/manifest.json'))['songs']}.get(sid, {})
    except Exception:
        man = {}
    src_st = f0_stats(src)
    refs = C.read_refs(); assert refs and len(refs) >= 2, 'refs not ready'
    vc = {'schema': 1, 'song_id': sid, 'batch': 2, 'model': 'Seed-VC v1 singing (F0-conditioned, 44.1 kHz)',
          'repo': 'https://github.com/Plachtaa/seed-vc', 'repo_commit': open('/content/duet/seed_vc_commit.txt').read().strip(),
          'checkpoint': L.CHECKPOINT, 'license_code': 'GPL-3.0 (seed-vc repository)',
          'ran_on': 'Colab T4 (duet2), torch 2.4.0+cu121, Python 3.10 venv', 'sr': L.SR, 'frames': int(N),
          'source': f'stems/{sid}/{sub.replace("full/", "")}{"" if FULL else "excerpt/"}vocals.wav (Demucs vocal stem, downmixed to mono)',
          'length': 'full song' if FULL else 'excerpt', 'borderline': bool(man.get('borderline')), 'origin': man.get('origin'),
          'alignment': ('global offset by envelope cross-correlation, then a time-varying re-timing: offsets in 8 s windows '
                        'every 4 s, median-smoothed delay curve, applied on a 4x soxr-oversampled copy. Cause: Seed-VC stretches '
                        'n//320+1 content frames over the file and its 30 s Whisper chunks join with small steps; this showed as '
                        '+6/0/-6 ms per-third offsets'),
          'source_median_f0_hz': src_st['p50'], 'source_f0_hz': src_st, 'created': C.now(),
          'gates': {'within_50c_ratio_min': GATE['within_50c'], 'octave_error_ratio_max': GATE['octave_err'], 'structural_checks': STRUCT},
          'voices': [], 'rejected_voices': [], 'previews': None,
          'notes': ['night run: no previews or transposed versions here; a voice failing a gate is not shipped (listed under rejected_voices, no wav published)']}
    for r in refs:
        vid = r['id']; sha = C.sha1(r['_path'])
        ref, _ = L.load_mono(r['_path']); ref_st = f0_stats(ref)
        k = L.pick_octave(src_st['p50'], ref_st['p50'])
        out, m = L.process_one(src, ref, N, k, C.args.steps, C.args.cfg, gate=True, trim_content=TRIM)
        f0m = L.f0_compare(src, out, k)
        sim = L.speaker_sim(out, src, ref)
        chk = L.evaluate_checks(m, f0m, N, len(out))
        fails = [c for c in STRUCT if chk.get(c) is False]
        if (f0m.get('f0_within_50c_ratio') or 0) < GATE['within_50c']:
            fails.append(f"within_50c {f0m.get('f0_within_50c_ratio')} < 0.90")
        if (f0m.get('octave_error_ratio') if f0m.get('octave_error_ratio') is not None else 1) > GATE['octave_err']:
            fails.append(f"octave errors {f0m.get('octave_error_ratio')} > 0.02")
        fac = 2 ** (k / 12)
        entry = {'voice_id': vid, 'ref': vid, 'ref_file': os.path.relpath(r['_path'], R), 'ref_sha1': sha,
                 'ref_median_f0_hz': ref_st['p50'], 'ref_f0_hz': ref_st, 'octave_shift': k,
                 'octave_rule': 'k in {0,+-12} nearest to 12*log2(ref median / source median)',
                 'range_check': {'source_after_shift_hz': {q: round(v * fac, 1) for q, v in src_st.items()}, 'ref_hz': ref_st},
                 'settings': {'diffusion_steps': C.args.steps, 'inference_cfg_rate': C.args.cfg, 'f0_condition': True,
                              'auto_f0_adjust': False, 'semi_tone_shift': k, 'fp16': True, 'length_adjust': 1.0,
                              'silence_gate': {'silent_if': 'source frame RMS < p95-45 dB, or RMVPE-unvoiced run >= 300 ms with RMS < p95-25 dB', 'attenuation_db': -40, 'ramp_ms': 30},
                              'loudness': 'whole-file RMS matched to source, then 10 ms look-ahead peak limiter at -0.18 dBFS',
                              'ref_seconds_used': round(min(len(ref), 25 * L.SR) / L.SR, 2)},
                 'file': f'{sub}{vid}.wav', 'offset_ms_corrected': m['offset_ms_corrected'],
                 'f0_median_abs_cents': f0m.get('f0_median_abs_cents'), 'f0_within_50c_ratio': f0m.get('f0_within_50c_ratio'),
                 'rms_diff_db': m['rms_diff_db'], 'speaker_similarity': sim, 'seconds_to_convert': m['seconds_to_convert'],
                 'f0_detail': f0m, 'checks': m, 'checks_pass': chk, 'gate_failures': fails, 'shipped': not fails}
        if fails:
            entry['file'] = None
            sf.write(f'{loc}/{sub}{vid}__rejected.wav', out, L.SR, subtype='PCM_16')  # VM-local only, for inspection
            vc['rejected_voices'].append(entry)
        else:
            sf.write(f'{loc}/{sub}{vid}.wav', out, L.SR, subtype='PCM_16'); C.publish(f'{loc}/{sub}{vid}.wav', f'{dst}/{sub}{vid}.wav')
            vc['voices'].append(entry)
        C.write_json(vc, f'{loc}/{VCJ}', f'{dst}/{VCJ}')
        print(f'{sid}/{vid}: k={k} {m["seconds_to_convert"]}s w50={f0m.get("f0_within_50c_ratio")} oct={f0m.get("octave_error_ratio")} '
              f'rms={m["rms_diff_db"]} peak={m["peak_dbfs"]} sim={sim["converted_vs_ref"]}/{sim["source_vs_ref"]} fails={fails}', flush=True)
    vc['original_voice_only'] = len(vc['voices']) == 0
    vc['seconds_stage_b'] = round(time.time() - t_start, 1)
    C.write_json(vc, f'{loc}/{VCJ}', f'{dst}/{VCJ}')
    open(f'{loc}/{marker}', 'w').write(C.now() + '\n'); C.publish(f'{loc}/{marker}', f'{dst}/{marker}')
    summ = {'voices': [{k: v.get(k) for k in ('voice_id', 'octave_shift', 'seconds_to_convert', 'offset_ms_corrected', 'f0_median_abs_cents',
                                             'f0_within_50c_ratio', 'rms_diff_db', 'shipped', 'gate_failures')}
                       | {'octave_error_ratio': v['f0_detail'].get('octave_error_ratio'), 'peak_dbfs': v['checks']['peak_dbfs'],
                          'sim_converted_vs_ref': v['speaker_similarity']['converted_vs_ref'], 'sim_source_vs_ref': v['speaker_similarity']['source_vs_ref']}
                       for v in vc['voices'] + vc['rejected_voices']],
            'original_voice_only': vc['original_voice_only'], 'seconds_stage_b': vc['seconds_stage_b']}
    json.dump(summ, open(f'{B}/vc_{sid}{"_full" if FULL else ""}.json', 'w'), indent=1)
    print('VC_RESULT', json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
