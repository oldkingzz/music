import subprocess
print(subprocess.run("ps -eo pid,ppid,stat,ni,etime,cmd | grep -E 'a_driver' | grep -v grep | cut -c1-130; tail -5 /content/duet/pop909/driver2.log; tail -2 /content/duet/pop909/driver.log; cat /content/drive/MyDrive/duet_colab_run/status/night/a_gru_render.json", shell=True, capture_output=True, text=True).stdout)
