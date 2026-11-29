import subprocess
print(subprocess.run("tail -c 2500 /content/duet/c3/logs/c3_run.log; echo; ps -eo args | grep -c '^python3 c3_run.py --R /content/drive'", shell=True, capture_output=True, text=True).stdout)
