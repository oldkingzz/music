import shutil, os
d = '/content/drive/MyDrive/duet_colab_run/scripts/c2'; os.makedirs(d, exist_ok=True)
for f in ['c2_setup_env.sh', 'c2_vc_lib.py', 'c2_run.py', 'c2_selftest.py', 'c2_longtest.py']:
    shutil.copyfile(f'/content/duet/{f}', f'{d}/.tmp_{f}'); os.replace(f'{d}/.tmp_{f}', f'{d}/{f}')
print(os.listdir(d))
