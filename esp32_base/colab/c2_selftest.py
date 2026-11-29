"""C2 self-test on Seed-VC's own example files (run with /content/duet/svenv/bin/python)."""
import sys, json, time
sys.path.insert(0, '/content/duet')
import c2_vc_lib as L
import soundfile as sf, numpy as np
t = time.time(); L.load(); print('load_s', round(time.time() - t, 1), flush=True)
src, _ = L.load_mono('examples/source/TECHNOPOLIS - 2085 [vocals]_[cut_14sec].wav')
res = {}
for refname in ['s1p1.wav', 'teio_0.wav']:
    ref, _ = L.load_mono('examples/reference/' + refname)
    fs, _v = L.median_f0(src); fr, _v2 = L.median_f0(ref)
    k = L.pick_octave(fs, fr)
    out, m = L.process_one(src, ref, len(src), k, 30, 0.7)
    m['f0'] = L.f0_compare(src, out, k)
    m['speaker_similarity'] = L.speaker_sim(out, src, ref)
    m.update(src_median_f0=round(fs, 1), ref_median_f0=round(fr, 1), octave_shift=k)
    sf.write(f'/content/duet/selftest_{refname}', out, L.SR, subtype='PCM_16')
    res[refname] = m
    print(refname, json.dumps(m, indent=1), flush=True)
json.dump(res, open('/content/duet/selftest.json', 'w'), indent=1)
print('SELFTEST_OK')
