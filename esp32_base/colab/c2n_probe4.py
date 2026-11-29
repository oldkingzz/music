import os, subprocess, shutil
print('mounted', os.path.isdir('/content/drive/MyDrive'))
r = subprocess.run('nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader; python3 -V; which uv; df -h /content | tail -1; free -g | head -2; nproc', shell=True, capture_output=True, text=True); print(r.stdout, r.stderr[-300:])
