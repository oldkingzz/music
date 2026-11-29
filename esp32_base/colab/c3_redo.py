# Redo frost_dreamers accompaniment with tuning correction: keep the old analysis under a new name, drop the
# accompaniment DONE and the night piano (night vocals / nodrums are recordings, unaffected), restart the poller.
import json, os, subprocess
R = "/content/drive/MyDrive/duet_colab_run"; a = f"{R}/accompaniment/frost_dreamers"
if os.path.exists(f"{a}/analysis.json"):
    os.replace(f"{a}/analysis.json", f"{a}/analysis_r3_no_third_check.json")
for f in (f"{a}/DONE", f"{a}/night/DONE"):
    if os.path.exists(f): os.remove(f)
nj = f"{a}/night/night.json"
if os.path.exists(nj):
    m = json.load(open(nj)); m["files"].pop("piano_cello", None); json.dump(m, open(nj, "w"), indent=1)
subprocess.Popen("cd /content/duet/c3 && nohup python3 c3_run.py --R /content/drive/MyDrive/duet_colab_run --minutes 90 >> /content/duet/c3/logs/c3_run.log 2>&1 &", shell=True)
print("restarted", os.listdir(a))
