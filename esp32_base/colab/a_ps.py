import subprocess
print(subprocess.run("ps -eo pid,ppid,ni,etime,cmd | grep -E 'a_driver|c3_' | grep -v grep | cut -c1-140; tail -4 /content/duet/pop909/driver.log", shell=True, capture_output=True, text=True).stdout)
