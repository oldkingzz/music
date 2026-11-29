import json, tarfile, os
R = "/content/drive/MyDrive/duet_colab_run"
b = json.load(open(f"{R}/export_for_mac/bundle.json"))
for s in b["songs"]:
    for tb in s["timebases"]:
        print(s["id"], tb["id"], tb["frames"], tb["gain_db"], json.dumps(tb["checks"]))
        for v in tb["vocals"]: print("  vocal", v["id"], v.get("octave_shift"), json.dumps(v.get("metrics"))[:300])
t = tarfile.open(f"{R}/export_for_mac.tar")
for m in t.getmembers():
    if m.isfile(): print(m.name, m.size)
vc = json.load(open(f"{R}/vocals_vc/frost_dreamers/vc.json")); print(json.dumps(vc)[:1500])
print(os.listdir(f"{R}/vocals_vc/frost_dreamers"))
