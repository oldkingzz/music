import subprocess, sys
subprocess.Popen(f'cd /content/duet && nohup {sys.executable} /content/duet/scripts/c1_stage.py song makemi_scarborough_fair > /content/duet/logs/c1_song_makemi.log 2>&1 &', shell=True); print('launched')
