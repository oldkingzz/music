import os, subprocess, sys
os.makedirs('/content/duet/logs', exist_ok=True)
p=subprocess.Popen(f'nohup {sys.executable} -m pip install demucs==4.1.0 > /content/duet/logs/pip_demucs.log 2>&1 && echo OK >> /content/duet/logs/pip_demucs.log &', shell=True)
print('started')
