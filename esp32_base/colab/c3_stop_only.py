import subprocess, os, signal, time
ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
for l in ps.splitlines():
    p = l.strip().split(None, 1)
    if len(p) == 2 and p[1].startswith("python3 c3_run.py --R /content/drive"):
        os.kill(int(p[0]), signal.SIGTERM); print("killed", p[0])
time.sleep(1)
print(subprocess.run("tail -4 /content/duet/c3/logs/c3_run.log", shell=True, capture_output=True, text=True).stdout)
