import subprocess
code = r'''
import sys, os, json, subprocess
sys.path.insert(0, "/content/duet/c3/check")
import product_bundle as PB
L = "/content/drive/MyDrive/duet_colab_run/library"
idx = json.load(open(f"{L}/index.json"))
for sid in sorted(idx["songs"]):
    e = idx["songs"][sid]
    d = f"{L}/{sid}"
    if not os.path.exists(f"{d}/DONE"):
        print(sid, e.get("status"), e.get("why")); continue
    b, errs, warns = PB.validate(d)
    pv = []
    for p in sorted(os.listdir(f"{d}/preview")):
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration,bit_rate:stream=codec_name,sample_rate,channels", "-of", "json", f"{d}/preview/{p}"], capture_output=True, text=True)
        j = json.loads(r.stdout); s = j["streams"][0]; f = j["format"]
        pv.append((p, s["codec_name"], s["sample_rate"], s["channels"], round(float(f["duration"]), 1), int(f["bit_rate"]) // 1000))
    print(sid, "valid" if not errs else errs[:3], "warn", len(warns), "size", e.get("size_mb"), "piano", e.get("piano_shipped"), "tbs", list(e.get("timebases", {})), pv)
'''
r = subprocess.run(["python3", "-c", code], capture_output=True, text=True, timeout=110)
print(r.stdout[-5000:], r.stderr[-1500:])
