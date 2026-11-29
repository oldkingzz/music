import subprocess, time
subprocess.run("pkill -9 -f c2b_sep.py; pkill -9 -f c2b_driver.py", shell=True); time.sleep(2)
print(subprocess.run("ps aux | grep -v grep | grep -E 'c2b_|c2n_|demucs' | cut -c1-120", shell=True, capture_output=True, text=True).stdout)
