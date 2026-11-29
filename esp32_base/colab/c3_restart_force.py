import json, os, subprocess, signal, time
ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
for l in ps.splitlines():
    p = l.strip().split(None, 1)
    if len(p) == 2 and p[1].startswith("python3 c3_run.py --R /content/drive"):
        os.kill(int(p[0]), signal.SIGTERM); print("killed", p[0])
subprocess.run("pkill -f 'rubberband -q --fine'; pkill -f 'fluidsynth -ni'", shell=True)
time.sleep(1)
st = json.load(open("/content/duet/c3/state.json")); st["errors"] = {}; st["exported_sig_b2"] = "force"
json.dump(st, open("/content/duet/c3/state.json", "w"))
subprocess.Popen("cd /content/duet/c3 && nohup python3 c3_run.py --R /content/drive/MyDrive/duet_colab_run --b2 --minutes 110 >> /content/duet/c3/logs/c3_run.log 2>&1 &", shell=True)
print("restarted rev", st["revision"])
