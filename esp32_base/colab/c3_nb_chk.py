import json, numpy as np, soundfile as sf
nb = json.load(open("/content/duet/c3/notebank/notebank.json"))
ok = [e for e in nb["notes"] if e["pitch_cents_vs_a440"] is not None and abs(e["pitch_cents_vs_a440"]) <= 25]
print("files", len(nb["notes"]), "pitch ok", len(ok), "max abs cents (ok)", max(abs(e["pitch_cents_vs_a440"]) for e in ok))
print("onset max ms", max(e["onset_offset_ms"] for e in nb["notes"]), "onset in file max", max(e["onset_sample_in_file_ms"] for e in nb["notes"]))
print("peak max", max(e["peak_dbfs"] for e in nb["notes"]), "tail before fade max", max(e["tail_before_fade_db"] for e in nb["notes"]), "min", min(e["tail_before_fade_db"] for e in nb["notes"]))
print("gain", nb["gain"], "ref", nb["reference_chord"], "ir residual", nb["after_fluidsynth_in_piano_cello"]["reverb"]["ir_check_residual_db"])
print("curves", json.dumps(nb["dynamics"]["curves"]))
# comb test for the two suspicious notes and neighbours: harmonic energy at odd multiples of f/2 vs at multiples of f
for m, v in ((35, 84), (36, 84), (35, 60), (36, 60), (37, 84)):
    x, sr = sf.read(f"/content/duet/c3/notebank/piano/piano_{m:03d}_v{v:03d}.flac")
    seg = x[int(0.1*sr):int(1.2*sr)] * np.hanning(int(1.1*sr))
    S = np.abs(np.fft.rfft(seg, 1 << 18)); fr = np.fft.rfftfreq(1 << 18, 1/sr)
    f = 440 * 2 ** ((m - 69) / 12)
    def e(fs): return sum(S[np.argmin(np.abs(fr - q))] for q in fs if q < 5000)
    harm = e([k*f for k in range(1, 30)]); sub = e([(k+0.5)*f for k in range(0, 30)])
    print(m, v, "energy at k*f", round(float(harm), 1), "at (k+1/2)*f", round(float(sub), 1), [e["pitch_cents_vs_a440"] for e in nb["notes"] if e["midi"] == m and e["velocity"] == v and e["instrument"] == "piano"])
