import sys, json
sys.path.insert(0, '/content/duet')
import c2_vc_lib as L, numpy as np, time
R='/content/drive/MyDrive/duet_colab_run'
for song in ['woodward_let_me_down', 'makemi_scarborough_fair']:
    src, _ = L.load_mono(f'{R}/stems/{song}/excerpt/vocals.wav'); N = len(src)
    ref, _ = L.load_mono(f'{R}/refs/voice_a.wav')
    k = L.pick_octave(L.median_f0(src)[0], L.median_f0(ref)[0])
    t = time.time()
    out, m = L.process_one(src, ref, N, k, 30, 0.7, gate=True, drift_fix=True)
    f0m = L.f0_compare(src, out, k)
    chk = L.evaluate_checks(m, f0m, N, len(out))
    dfx = m['drift_fix']
    print(song, 'secs', round(time.time()-t,1), 'before', dfx.get('segment_offsets_ms_before'), 'after', dfx.get('segment_offsets_ms_after'), 'sixths', dfx.get('sixths_ms_after'),
          'curve', dfx.get('delay_curve_ms', {}).get('min'), dfx.get('delay_curve_ms', {}).get('max'), 'n', dfx.get('windows_used'),
          '| final thirds', m['segment_offsets_ms_after_fix'], 'w50', f0m['f0_within_50c_ratio'], 'fails', chk['failed'], flush=True)
print('WARP_DONE')
