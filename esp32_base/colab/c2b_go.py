import subprocess, os
print('input_song:', os.listdir('/content/drive/MyDrive/duet_colab_run/input_song'))
print(subprocess.run("ps aux | grep -v grep | grep -E 'c2b_|c2_run|demucs' | cut -c1-150", shell=True, capture_output=True, text=True).stdout)
subprocess.Popen('cd /content/duet && nohup python3 /content/duet/c2b_driver.py > /content/duet/logs/c2b_driver.log 2>&1 &', shell=True); print('driver launched')
