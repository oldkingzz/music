"""C2 long test: ~85 s source (tiled repo example) with a zero gap and a -35 dB noise gap, 12 s reference.
Exercises the multi-chunk Whisper + diffusion path, the offset estimator, silence mask and gate."""
import sys, json, time
sys.path.insert(0, '/content/duet')
import c2_vc_lib as L
import numpy as np, soundfile as sf, torch
SR = L.SR
x, _ = L.load_mono('examples/source/Wiz Khalifa,Charlie Puth - See You Again [vocals]_[cut_28sec].wav')
rng = np.random.default_rng(0)
p95 = np.percentile(20*np.log10(L.frame_rms(x, 441)+1e-12), 95)
noise = (rng.standard_normal(3*SR) * 10**((p95-35)/20)).astype(np.float32)   # bleed-like noise at p95-35 dB
src = np.concatenate([x, np.zeros(3*SR, np.float32), x, noise, x]).astype(np.float32)
N = len(src)
gap1 = (len(x)/SR, len(x)/SR+3); gap2 = ((2*len(x)+3*SR)/SR, (2*len(x)+6*SR)/SR)
res = {'N': N, 'seconds': N/SR, 'gaps_s': [gap1, gap2]}
# offset estimator check
d40 = np.concatenate([np.zeros(int(0.040*SR), np.float32), src])[:N]
dm25 = np.concatenate([src[int(0.025*SR):], np.zeros(int(0.025*SR), np.float32)])
res['offset_check_ms'] = {'self': L.measure_offset(src, src)[0]/SR*1000, 'delay40': L.measure_offset(src, d40)[0]/SR*1000,
                          'advance25': L.measure_offset(src, dm25)[0]/SR*1000}
m, ref = L.silence_mask(src)
fr = lambda t: int(t*100)
res['mask_share_gap_zero'] = float(m[fr(gap1[0])+5:fr(gap1[1])-5].mean())
res['mask_share_gap_noise'] = float(m[fr(gap2[0])+5:fr(gap2[1])-5].mean())
res['mask_share_total'] = float(m.mean())
r, _ = L.load_mono('examples/reference/s3p1.wav'); r = r[:12*SR]
ref_f0, _ = L.median_f0(r); src_f0, _ = L.median_f0(src); k = L.pick_octave(src_f0, ref_f0)
torch.cuda.reset_peak_memory_stats()
out, mm = L.process_one(src, r, N, k, 30, 0.7, gate=True)
mm['gpu_peak_gb'] = round(torch.cuda.max_memory_allocated()/1e9, 2)
fo = L.f0_compare(src, out, k)
thirds = []
for i in range(3):
    a, b = i*N//3, (i+1)*N//3
    thirds.append(L.f0_compare(src[a:b], out[a:b], k).get('f0_within_50c_ratio'))
mm['f0'] = fo; mm['f0_within50_by_third'] = thirds
mm['sim'] = L.speaker_sim(out, src, r)
mm.update(k=k, src_f0=src_f0, ref_f0=ref_f0, ref_s=len(r)/SR)
res['conv'] = mm
sf.write('/content/duet/longtest_out.wav', out, SR, subtype='PCM_16')
json.dump(res, open('/content/duet/longtest.json', 'w'), indent=1, default=float)
print(json.dumps(res, indent=1, default=float)); print('LONGTEST_OK')
