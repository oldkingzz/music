import subprocess, time, os, shutil
subprocess.run('pkill -f c2_run.py', shell=True); time.sleep(3)
d = '/content/drive/MyDrive/duet_colab_run/scripts/c2'
shutil.copyfile('/content/duet/c2_run.py', f'{d}/.tmp_c2_run.py'); os.replace(f'{d}/.tmp_c2_run.py', f'{d}/c2_run.py')
subprocess.Popen('cd /content/duet/seed-vc && nohup /content/duet/svenv/bin/python /content/duet/c2_run.py --bonus --max-wait-min 150 > /content/duet/logs/c2_run.log 2>&1 &', shell=True)
print('restarted')
