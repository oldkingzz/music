import json, os, shutil, subprocess
R = "/content/drive/MyDrive/duet_colab_run"
src = "/content/duet/c3/export/rev19_1795913089/export_for_mac"
b = json.load(open(f"{src}/bundle.json")); print("stage rev", b["revision"], json.load(open(f"{R}/export_for_mac/bundle.json"))["revision"])
dst = f"{R}/c3_frozen_r19"
if not os.path.exists(f"{dst}/export_for_mac/bundle.json"):
    os.makedirs(dst, exist_ok=True)
    shutil.copytree(src, f"{dst}/export_for_mac.tmp")
    os.rename(f"{dst}/export_for_mac.tmp", f"{dst}/export_for_mac")
print(subprocess.run(f"du -sh {dst}; df -h /content/drive | tail -1", shell=True, capture_output=True, text=True).stdout)
m = json.load(open(f"{R}/stems/manifest.json"))
print([(s["id"], s.get("batch"), s.get("language"), s.get("unaccompanied"), s.get("status")) for s in m["songs"]])
print(sorted(os.listdir(f"{R}/stems")))
