import subprocess; print(subprocess.run('tail -c 300 /content/duet/logs/c1_song_makemi.log',shell=True,capture_output=True).stdout.decode('utf-8','replace'))
