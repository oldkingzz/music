import json, os, numpy as np, soundfile as sf
R = "/content/drive/MyDrive/duet_colab_run"
for sid in ("frost_dreamers", "makemi_scarborough_fair"):
    vc = json.load(open(f"{R}/vocals_vc/{sid}/vc.json"))
    ent = {v["voice_id"]: v for v in vc.get("voices", [])}
    for t in vc.get("transposed", []): ent[t["file"][:-4]] = t
    files = [f for f in os.listdir(f"{R}/vocals_vc/{sid}") if f.endswith(".wav") and not f.startswith("preview")]
    for f in sorted(files) + ["../../stems/%s/excerpt/vocals.wav" % sid]:
        x, sr = sf.read(f"{R}/vocals_vc/{sid}/{f}", dtype="float64", always_2d=True); x = x.mean(1)
        pk = 20*np.log10(np.abs(x).max()); rms = 20*np.log10(np.sqrt(np.mean(x**2)))
        near = float(np.mean(np.abs(x) >= 10**(-0.5/20)))
        e = ent.get(f[:-4], {}); c = e.get("checks", {})
        print(sid, f, "peak", round(pk,2), "rms", round(rms,2), "crest", round(pk-rms,2), "share>=-0.5dBFS", round(near,5), "c2 peak_limit_gain", c.get("peak_limit_gain", e.get("peak_limit_gain")), "c2 keys", [k for k in c if "limit" in k or "gain" in k][:6])
    print(json.dumps({k: v for k, v in vc.items() if k in ("notes", "limiter", "loudness", "previews")})[:600])
