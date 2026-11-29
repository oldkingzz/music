import subprocess
subprocess.Popen("cd /content/duet/c3 && nohup python3 c3_notebank.py > /content/duet/c3/logs/notebank.log 2>&1 &", shell=True)
print("started")
