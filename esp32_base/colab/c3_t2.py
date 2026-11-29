import subprocess
subprocess.Popen("cd /content/duet/c3 && nohup python3 c3_run.py --R /content/duet/testR --once > /content/duet/c3/logs/test_run.log 2>&1 &", shell=True)
print("started")
