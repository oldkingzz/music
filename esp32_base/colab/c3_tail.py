import subprocess
print(subprocess.run("tail -c 3000 /content/duet/c3/logs/test_run.log; echo; ps aux | grep -c '[c]3_run'", shell=True, capture_output=True, text=True).stdout)
