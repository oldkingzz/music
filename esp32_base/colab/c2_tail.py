import subprocess, os
log = os.environ.get('C2_LOG', 'selftest')
r = subprocess.run(f'tail -c 4000 /content/duet/logs/{log}.log; echo; ls /content/drive/MyDrive/duet_colab_run/stems /content/drive/MyDrive/duet_colab_run/refs; nvidia-smi --query-gpu=memory.used --format=csv,noheader', shell=True, capture_output=True, text=True); print(r.stdout[-5000:], r.stderr[-500:])
