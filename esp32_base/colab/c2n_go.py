import subprocess, os, shutil
R='/content/drive/MyDrive/duet_colab_run'
print('input_song:', os.listdir(f'{R}/input_song'))
print(subprocess.run("ps aux | grep -v grep | grep -E 'c2b_|c2n_|c2_run|demucs' | cut -c1-120", shell=True, capture_output=True, text=True).stdout or 'nothing running')
d=f'{R}/scripts/c2'
for f in ['c2_vc_lib.py','c2_run.py','c2b_sep.py','c2n_sep.py','c2n_vc.py','c2n_driver.py','c2_setup_env.sh']:
    shutil.copyfile(f'/content/duet/{f}', f'{d}/.tmp_{f}'); os.replace(f'{d}/.tmp_{f}', f'{d}/{f}')
subprocess.Popen('cd /content/duet && nohup python3 /content/duet/c2n_driver.py --worker duet2 > /content/duet/logs/c2n_driver.log 2>&1 &', shell=True); print('night driver launched')
