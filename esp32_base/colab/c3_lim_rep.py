import json, tarfile
R = "/content/drive/MyDrive/duet_colab_run"
b = json.load(open(f"{R}/export_for_mac/bundle.json"))
print("rev", b["revision"], "notebank", b.get("notebank", {}).get("files"))
for s in b["songs"]:
    for tb in s["timebases"]:
        c = tb["checks"]
        print(s["id"], tb["id"], "gain", tb["gain_db"], "worst_after", c["worst_pair_peak_dbfs_after_gain"], "mixLUFS", c["orig_vocal_plus_piano_cello_lufs"], "vocRMS", c["vocal_rms_db"])
        for v in tb["vocals"]:
            p = v["peak_limiter"]
            print("    ", v["id"], "limit", p["limit_db"], "GRmax", p["gain_reduction_max_db"], "touched", p["share_touched"], "crest", p["crest_source_db"], "->", p["crest_after_db"])
t = tarfile.open(f"{R}/export_for_mac.tar"); ns = [m.name for m in t.getmembers()]
print(len(ns), sum(1 for n in ns if "/notebank/" in n), any("mcguinn" in n for n in ns))
