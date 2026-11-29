import json, os, hashlib
R = "/content/drive/MyDrive/duet_colab_run"
print(json.dumps(json.load(open(f"{R}/refs/refs.json")), indent=0)[:2500])
vc = json.load(open(f"{R}/vocals_vc/frost_dreamers/vc.json"))
print({k: v for k, v in vc.items() if k != "voices"})
for v in vc["voices"]: print(v["voice_id"], {k: v[k] for k in v if "sha" in k.lower() or k in ("ref", "ref_file", "ref_median_f0_hz", "created")})
for f in ("voice_a.wav", "voice_b.wav"): print(f, hashlib.sha1(open(f"{R}/refs/{f}", "rb").read()).hexdigest())
print({f: os.path.getmtime(f"{R}/vocals_vc/frost_dreamers/{f}") for f in os.listdir(f"{R}/vocals_vc/frost_dreamers") if not os.path.isdir(f"{R}/vocals_vc/frost_dreamers/{f}")})
