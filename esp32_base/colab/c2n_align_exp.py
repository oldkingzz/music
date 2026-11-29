"""Why do per-third offsets run +6 / 0 / -6 ms? Test: trim the content features (and F0) to the exact frame count."""
import sys, json
sys.path.insert(0, '/content/duet')
import c2_vc_lib as L, numpy as np, torch
R='/content/drive/MyDrive/duet_colab_run'
res = {}
for song in ['makemi_scarborough_fair', 'woodward_let_me_down']:
    src, _ = L.load_mono(f'{R}/stems/{song}/excerpt/vocals.wav'); N = len(src)
    ref, _ = L.load_mono(f'{R}/refs/voice_a.wav')
    k = L.pick_octave(L.median_f0(src)[0], L.median_f0(ref)[0])
    for trim in [False, True]:
        torch.manual_seed(0)
        raw = L.convert(src, ref, semitones=k, steps=30, cfg=0.7, trim_content=trim)
        off, _, _ = L.measure_offset(src, raw); out = L.shift_and_fit(raw, off, N)
        res[f'{song}_trim{trim}'] = {'raw_len_diff': len(raw) - N, 'global_off_ms': off / 44.1,
            'thirds': L.segment_offsets(src, out, 3), 'sixths': L.segment_offsets(src, out, 6)}
        print(song, trim, res[f'{song}_trim{trim}'], flush=True)
json.dump(res, open('/content/duet/align_exp.json', 'w'), indent=1)
print('ALIGN_DONE')
