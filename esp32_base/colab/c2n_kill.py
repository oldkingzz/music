import subprocess, time
subprocess.run("pkill -f c2b_driver.py; pkill -f c2b_sep.py; pkill -f c2b_vc.py", shell=True); time.sleep(3)
print(subprocess.run("ps aux | grep -v grep | grep -E 'c2b_|c2_|demucs' | cut -c1-120", shell=True, capture_output=True, text=True).stdout or 'none running')
