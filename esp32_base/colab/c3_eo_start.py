import subprocess
subprocess.Popen("cd /content/duet/c3 && nohup python3 c3_export_once.py > /content/duet/c3/logs/export_once.log 2>&1 &", shell=True)
print("started")
