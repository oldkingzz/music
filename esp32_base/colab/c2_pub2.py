import shutil, os
d='/content/drive/MyDrive/duet_colab_run/scripts/c2'
for f in ['c2_vc_lib.py','c2_run.py','c2_redo.py','c2_bonus2.py']:
    shutil.copyfile(f'/content/duet/{f}', f'{d}/.tmp_{f}'); os.replace(f'{d}/.tmp_{f}', f'{d}/{f}')
print(sorted(os.listdir(d)))
