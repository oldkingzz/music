import subprocess
print(subprocess.run("grep -E '^[0-9]{2}:' /content/duet/c3/logs/night.log | tail -8 | cut -c1-400; tail -c 1500 /content/duet/c3/logs/night.log", shell=True, capture_output=True, text=True).stdout)
