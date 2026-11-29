import subprocess; print(subprocess.run('grep -c STATUS /content/duet/logs/c1_refs2.log; tail -c 300 /content/duet/logs/c1_refs2.log',shell=True,capture_output=True,text=True).stdout)
