import subprocess, os
print(subprocess.run("ps -eo pid,ni,pcpu,rss,args | grep -v grep | grep -i 'python3\\|pop909' | head; free -g | head -2", shell=True, capture_output=True, text=True).stdout)
subprocess.Popen("cd /content/duet/c3 && nohup python3 c3_night.py >> /content/duet/c3/logs/night.log 2>&1 &", shell=True)
print("started")
