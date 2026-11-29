import subprocess, os
print(subprocess.run("cd /content/duet/c3 && python3 c3_publish_scripts.py", shell=True, capture_output=True, text=True).stdout)
ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
if not any(l.startswith("python3 c3_run.py --R /content/drive") for l in ps.splitlines()):
    subprocess.Popen("cd /content/duet/c3 && nohup python3 c3_run.py --R /content/drive/MyDrive/duet_colab_run --minutes 90 > /content/duet/c3/logs/c3_run.log 2>&1 &", shell=True)
    print("started real poller")
else:
    print("already running")
