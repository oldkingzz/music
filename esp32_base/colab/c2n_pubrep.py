import shutil, os
d='/content/drive/MyDrive/duet_colab_run/status/night'; os.makedirs(d, exist_ok=True)
shutil.copyfile('/content/duet/c2_report_night.md', f'{d}/.tmp_c2_report.md'); os.replace(f'{d}/.tmp_c2_report.md', f'{d}/c2_report.md'); print('ok')
