import subprocess, os, signal
ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
for l in ps.splitlines():
    p = l.strip().split(None, 1)
    if len(p) == 2 and p[1].startswith("python3 c3_run.py --R /content/drive"):
        os.kill(int(p[0]), signal.SIGTERM); print("killed", p[0])
subprocess.run("pkill -f 'rubberband -q --fine'", shell=True)
print(subprocess.run("tail -3 /content/duet/c3/logs/c3_run.log", shell=True, capture_output=True, text=True).stdout)
import librosa, sys
sys.path.insert(0, "/content/duet/c3"); import c3_lib as L
R = "/content/drive/MyDrive/duet_colab_run"; ex = f"{R}/stems/frost_dreamers/excerpt"
for k in ("vocals", "mix", "other", "bass"):
    y = L.to22(L.read(f"{ex}/{k}.wav"))
    print(k, "tuning", round(float(librosa.estimate_tuning(y=y, sr=22050)), 3))
