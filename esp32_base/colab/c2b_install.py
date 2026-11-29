import subprocess
subprocess.Popen('nohup pip install demucs==4.1.0 > /content/duet/logs/demucs_install.log 2>&1 &', shell=True); print('ok')
