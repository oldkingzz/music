import os, sys, json
sys.path.insert(0, "/content/duet/c3")
import importlib, c3_lib as L; importlib.reload(L)
R = "/content/drive/MyDrive/duet_colab_run"
for sid in ("frost_dreamers", "makemi_scarborough_fair"):
    d = f"{R}/vocals_vc/{sid}"
    print(sid, sorted(os.listdir(d)) if os.path.isdir(d) else None, list(L.voices_available(R, sid)), L.VOICE_SKIPS.get(sid))
print([(f, os.path.getmtime(f"{R}/refs/{f}")) for f in os.listdir(f"{R}/refs")])
