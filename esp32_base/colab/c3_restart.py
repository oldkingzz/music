import subprocess
subprocess.Popen("cd /content/duet/c3 && nohup python3 c3_run.py --R /content/drive/MyDrive/duet_colab_run --minutes 90 >> /content/duet/c3/logs/c3_run.log 2>&1 &", shell=True)
print("restarted")
