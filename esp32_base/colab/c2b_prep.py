import subprocess, os, shutil, hashlib
os.makedirs('/content/duet/scripts', exist_ok=True); os.makedirs('/content/duet/batch', exist_ok=True)
shutil.copyfile('/content/drive/MyDrive/duet_colab_run/scripts/c1_stage.py', '/content/duet/scripts/c1_stage.py')
print(hashlib.sha1(open('/content/duet/scripts/c1_stage.py','rb').read()).hexdigest())
r = subprocess.run('tail -2 /content/duet/logs/demucs_install.log; python3 -c "import demucs, torch, torchaudio; print(demucs.__version__, torch.__version__, torchaudio.__version__)"', shell=True, capture_output=True, text=True); print(r.stdout, r.stderr[-500:])
