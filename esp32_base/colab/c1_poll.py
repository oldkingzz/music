import subprocess, glob, os
print(subprocess.run('tail -c 1500 /content/duet/logs/c1_run.log; ls /content/duet/status; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; df -h /content | tail -1', shell=True, capture_output=True, text=True).stdout)
