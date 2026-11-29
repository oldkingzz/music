import subprocess, json, os
print(subprocess.run("ps aux | grep -v grep | grep -E 'c2_run|c2_redo' ", shell=True, capture_output=True, text=True).stdout)
R='/content/drive/MyDrive/duet_colab_run'
m=json.load(open(f'{R}/stems/manifest.json')); print([(s['id'], s.get('origin'), s.get('excerpt_frames'), s.get('status')) for s in m['songs']])
print(os.listdir(f'{R}/stems/makemi_scarborough_fair'), os.listdir(f'{R}/stems/makemi_scarborough_fair/excerpt'))
