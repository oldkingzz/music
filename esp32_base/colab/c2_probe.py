import subprocess, os
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True); print('$', c); print(r.stdout[-3000:], r.stderr[-2000:])
os.makedirs('/content/duet', exist_ok=True)
sh('which uv conda micromamba python3.10; uv --version; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv')
sh('cd /content/duet && (test -d seed-vc || git clone --depth 1 https://github.com/Plachtaa/seed-vc.git) && cd seed-vc && git log -1 --format=%H%n%cd && ls')
sh('ls /content/drive/MyDrive/duet_colab_run/ /content/drive/MyDrive/duet_colab_run/stems 2>&1')
