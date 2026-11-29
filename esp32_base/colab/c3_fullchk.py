import json, os, soundfile as sf
R = "/content/drive/MyDrive/duet_colab_run"
for sid in sorted(os.listdir(f"{R}/accompaniment")):
    f = f"{R}/accompaniment/{sid}/full"
    if not os.path.isdir(f): continue
    an = json.load(open(f"{f}/analysis.json")) if os.path.exists(f"{f}/analysis.json") else {}
    pc = sf.info(f"{f}/piano_cello.wav").frames if os.path.exists(f"{f}/piano_cello.wav") else None
    st = {k: sf.info(f"{R}/stems/{sid}/{k}.wav").frames for k in ("mix", "vocals", "bass") if os.path.exists(f"{R}/stems/{sid}/{k}.wav")}
    vf = f"{R}/vocals_vc/{sid}/full"
    vv = {x: sf.info(f"{vf}/{x}").frames for x in sorted(os.listdir(vf)) if x.endswith(".wav")} if os.path.isdir(vf) else {}
    print(sid, "an.frames", an.get("frames"), "dur", an.get("duration_s"), "beat_end", an.get("beat_end"), "piano", pc, "stems", st, "vc_full", vv, sorted(os.listdir(vf)) if os.path.isdir(vf) else None)
