import os, signal, subprocess, time
try:
    pid = int(open("/content/duet/c3/night.lock").read()); os.kill(pid, signal.SIGTERM); print("killed", pid)
except Exception as e:
    print("no running driver", e)
time.sleep(2)
subprocess.Popen("cd /content/duet/c3 && nohup python3 c3_night.py >> /content/duet/c3/logs/night.log 2>&1 &", shell=True)
print("started")
