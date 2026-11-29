# Mac: colab exec -s duet1 --timeout 60 -f colab/c1_run_user.py   then poll R/status/c1_song_user_*.json
import subprocess, sys, os, shutil
R='/content/drive/MyDrive/duet_colab_run'
os.makedirs('/content/duet/scripts', exist_ok=True)
for f in ['c1_stage.py','c1_musicgen.py','c1_candidates.json']:
    if not os.path.exists('/content/duet/scripts/'+f): shutil.copy(R+'/scripts/'+f, '/content/duet/scripts/'+f)
try:
    import demucs
except ImportError:
    subprocess.run([sys.executable,'-m','pip','install','-q','demucs==4.1.0'], check=True)
print('input_song:', os.listdir(R+'/input_song'))
subprocess.Popen(f'cd /content/duet && nohup {sys.executable} /content/duet/scripts/c1_stage.py user > /content/duet/logs/c1_user.log 2>&1 &', shell=True); print('launched user stage; log /content/duet/logs/c1_user.log')
