import os, shutil, subprocess, sys, platform
print("drive", os.path.isdir('/content/drive/MyDrive'))
R='/content/drive/MyDrive/duet_colab_run'
print("R", os.path.isdir(R), os.listdir(R)[:30] if os.path.isdir(R) else None)
print("notebank", os.path.isdir(R+'/export_for_mac/notebank'))
print(sys.version, platform.machine(), os.cpu_count())
print(shutil.disk_usage('/content'))
for m in ("mido","numpy","scipy","soundfile","torch","pretty_midi"):
    try: __import__(m); print(m, "ok")
    except Exception as e: print(m, "missing", e)
print(subprocess.run("ffmpeg -version | head -1; git --version; free -g | head -2", shell=True, capture_output=True, text=True).stdout)
