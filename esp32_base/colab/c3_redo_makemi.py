import json, os, subprocess, signal, time
ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
for l in ps.splitlines():
    p = l.strip().split(None, 1)
    if len(p) == 2 and p[1].startswith("python3 c3_run.py --R /content/drive"):
        os.kill(int(p[0]), signal.SIGTERM); print("killed", p[0])
subprocess.run("pkill -f 'rubberband -q --fine'; pkill -f 'fluidsynth -ni'", shell=True)
time.sleep(1)
R = "/content/drive/MyDrive/duet_colab_run"; a = f"{R}/accompaniment/makemi_scarborough_fair"
if os.path.exists(f"{a}/analysis.json"): os.replace(f"{a}/analysis.json", f"{a}/analysis_unacc_centre_by_phrase_end.json")
for f in (f"{a}/DONE", f"{a}/night/DONE"):
    if os.path.exists(f): os.remove(f)
if os.path.exists(f"{a}/night/night.json"): os.replace(f"{a}/night/night.json", f"{a}/night/night_old3.json")
st = json.load(open("/content/duet/c3/state.json")); st["errors"] = {}; json.dump(st, open("/content/duet/c3/state.json", "w"))
subprocess.Popen("cd /content/duet/c3 && nohup python3 c3_run.py --R /content/drive/MyDrive/duet_colab_run --minutes 90 >> /content/duet/c3/logs/c3_run.log 2>&1 &", shell=True)
print("restarted", sorted(os.listdir(a)))
