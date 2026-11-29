import os, subprocess
print(sorted(os.listdir('/content/duet/duet_host')))
print(subprocess.run('tail -25 /content/duet/c3/logs/setup.log', shell=True, capture_output=True, text=True).stdout)
R='/content/drive/MyDrive/duet_colab_run'
print(subprocess.run(f'find {R} -maxdepth 3 | head -50', shell=True, capture_output=True, text=True).stdout)
