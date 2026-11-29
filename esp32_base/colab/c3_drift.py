import sys, json, numpy as np, librosa
sys.path.insert(0, "/content/duet/c3")
import c3_lib as L
R = "/content/drive/MyDrive/duet_colab_run"; sid = sys.argv[1] if len(sys.argv) > 1 else "mason_down_in_the_valley"
ex = f"{R}/stems/{sid}/excerpt"
for name, y in (("vocals", L.read(f"{ex}/vocals.wav")), ("bass+other", L.read(f"{ex}/bass.wav") + L.read(f"{ex}/other.wav")), ("mix", L.read(f"{ex}/mix.wav"))):
    y = L.to22(y); n = len(y) // 6
    t = [round(float(librosa.estimate_tuning(y=y[i*n:(i+1)*n], sr=22050)), 2) for i in range(6)]
    print(name, "tuning per sixth (semitones):", t)
