# Re-render piano_cello (orig + night) for every song with the third-evidence rule; recordings untouched.
import json, os, subprocess, signal, time
ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
for l in ps.splitlines():
    p = l.strip().split(None, 1)
    if len(p) == 2 and p[1].startswith("python3 c3_run.py --R /content/drive"):
        os.kill(int(p[0]), signal.SIGTERM); print("killed", p[0])
subprocess.run("pkill -f 'rubberband -q --fine'; pkill -f 'fluidsynth -ni'", shell=True)
time.sleep(1)
R = "/content/drive/MyDrive/duet_colab_run"
for sid in os.listdir(f"{R}/accompaniment"):
    a = f"{R}/accompaniment/{sid}"
    if os.path.exists(f"{a}/DONE"): os.remove(f"{a}/DONE")
    if os.path.exists(f"{a}/night/DONE"): os.remove(f"{a}/night/DONE")
    nj = f"{a}/night/night.json"
    if os.path.exists(nj):
        m = json.load(open(nj)); m["files"].pop("piano_cello", None); json.dump(m, open(nj, "w"), indent=1)
    print(sid, sorted(os.listdir(a)))
subprocess.Popen("cd /content/duet/c3 && nohup python3 c3_run.py --R /content/drive/MyDrive/duet_colab_run --minutes 90 >> /content/duet/c3/logs/c3_run.log 2>&1 &", shell=True)
print("restarted")
