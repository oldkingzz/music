# re-analyse one batch-2 song (argument): keep the old analysis under a new name, drop DONE markers, poller redoes it
import os, sys, json, subprocess, signal, time
sid = os.environ.get("C3_SID", "mason_down_in_the_valley")
R = "/content/drive/MyDrive/duet_colab_run"; a = f"{R}/accompaniment/{sid}"
ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
for l in ps.splitlines():
    p = l.strip().split(None, 1)
    if len(p) == 2 and p[1].startswith("python3 c3_run.py"):
        os.kill(int(p[0]), signal.SIGTERM)
time.sleep(1)
if os.path.exists(f"{a}/analysis.json"): os.replace(f"{a}/analysis.json", f"{a}/analysis_drift_on_stems_{int(time.time())}.json")
for f in (f"{a}/DONE", f"{a}/night/DONE"):
    if os.path.exists(f): os.remove(f)
st = json.load(open("/content/duet/c3/state.json")); st["errors"] = {}; json.dump(st, open("/content/duet/c3/state.json", "w"))
subprocess.Popen("cd /content/duet/c3 && nohup python3 c3_run.py --R /content/drive/MyDrive/duet_colab_run --b2 --minutes 110 >> /content/duet/c3/logs/c3_run.log 2>&1 &", shell=True)
print("redo", sid)
