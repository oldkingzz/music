import subprocess, sys, os, shutil
R='/content/drive/MyDrive/duet_colab_run'
os.makedirs(R+'/scripts', exist_ok=True)
for f in ['c1_stage.py','c1_musicgen.py','c1_candidates.json']:
    shutil.copy('/content/duet/scripts/'+f, R+'/scripts/'+f)
subprocess.Popen(f'cd /content/duet && nohup {sys.executable} /content/duet/scripts/c1_musicgen.py frost_dreamers 30 > /content/duet/logs/c1_musicgen_frost.log 2>&1 &', shell=True); print('launched')
print(subprocess.run('tail -c 300 /content/duet/logs/c1_song_mcguinn.log',shell=True,capture_output=True,text=True).stdout)
