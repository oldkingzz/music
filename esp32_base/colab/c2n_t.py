import subprocess
print(subprocess.run('tail -c 600 /content/duet/logs/align_exp.log; ps aux|grep -v grep|grep c2n_|cut -c1-100', shell=True, capture_output=True, text=True, errors='replace').stdout)
