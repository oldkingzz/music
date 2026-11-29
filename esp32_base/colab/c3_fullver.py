import subprocess
code = r'''
import sys, os, json, subprocess
sys.path.insert(0, "/content/duet/c3/check")
import product_bundle as PB
import soundfile as sf
L = "/content/drive/MyDrive/duet_colab_run/library"
idx = json.load(open(f"{L}/index.json"))
for sid in sorted(idx["songs"]):
    d = f"{L}/{sid}/full"
    if not os.path.exists(f"{d}/DONE"):
        print(sid, "no full yet"); continue
    b, errs, warns = PB.validate(d)
    tb = b["songs"][0]["timebases"][0] if b else json.load(open(f"{d}/bundle.json"))["songs"][0]["timebases"][0]
    fr = {e["id"]: sf.info(f"{d}/{e['file']}").frames for g in ("vocals", "accompaniments") for e in tb[g]}
    pv = []
    for p in sorted(os.listdir(f"{d}/preview")):
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration,bit_rate", "-of", "json", f"{d}/preview/{p}"], capture_output=True, text=True)
        j = json.loads(r.stdout)["format"]; pv.append((p, round(float(j["duration"]), 1), int(j["bit_rate"]) // 1000))
    c = tb["checks"]
    print(sid, "VALID" if not errs else errs[:2], "warn", len(warns), "frames", tb["frames"], "dur", tb["duration_s"], "files", fr, "gain", tb["gain_db"],
          "mix", c["orig_vocal_plus_piano_cello_lufs"], "worst", c["worst_pair_peak_dbfs_after_gain"], "vocRMS", c["vocal_rms_db"],
          "lim", [(v["id"], v["peak_limiter"]["gain_reduction_max_db"], v["peak_limiter"]["share_touched"]) for v in tb["vocals"]])
    print("    align", json.dumps(c.get("alignment")), "previews", pv)
    print("    index full", json.dumps(idx["songs"][sid].get("full"))[:400])
'''
r = subprocess.run(["python3", "-c", code], capture_output=True, text=True, timeout=110)
print(r.stdout[-7000:], r.stderr[-1500:])
