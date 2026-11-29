import json, tarfile
R = "/content/drive/MyDrive/duet_colab_run"
b = json.load(open(f"{R}/export_for_mac/bundle.json"))
print("rev", b["revision"], b["created"], [s["id"] for s in b["songs"]])
for s in b["songs"]:
    print(s["id"], s["key"], s["bpm"], "chorus", s["analysis"].get("chorus"))
    for tb in s["timebases"]:
        c = tb["checks"]
        print("  ", tb["id"], tb["frames"], "gain", tb["gain_db"], "mixLUFS", c["orig_vocal_plus_piano_cello_lufs"], "worst", c["worst_pair_peak_dbfs_after_gain"], "vocRMS", c["vocal_rms_db"], "accLUFS", c["accompaniment_lufs"], "lim", [(v["id"], (v.get("peak_limiter") or {}).get("limit_db"), (v.get("peak_limiter") or {}).get("share_touched")) for v in tb["vocals"]])
print(json.dumps(json.load(open(f"{R}/status/export.json")))[:1500])
names = [m.name for m in tarfile.open(f"{R}/export_for_mac.tar").getmembers()]
print(len(names), any("mcguinn" in n for n in names))
for n in b["notes_en"]: print("-", n)
