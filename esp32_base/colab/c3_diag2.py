import json, sys
sys.path.insert(0, "/content/duet/c3")
import numpy as np, librosa
import c3_lib as L
from duet_host import v1_analyze as A
R = "/content/drive/MyDrive/duet_colab_run"; sid = "frost_dreamers"
an = json.load(open(f"{R}/accompaniment/{sid}/analysis.json"))
ex = f"{R}/stems/{sid}/excerpt"
bt = np.array(an["beats"] + [an["beat_end"]])
out = {}
for name, y in (("other", L.read(f"{ex}/other.wav")), ("bass", L.read(f"{ex}/bass.wav")), ("vocals", L.read(f"{ex}/vocals.wav"))):
    y = librosa.effects.pitch_shift(L.to22(y), sr=22050, n_steps=-an["tuning_semitones"])
    C = librosa.feature.chroma_cqt(y=y, sr=22050, hop_length=512, tuning=0.0)
    ft = librosa.frames_to_time(np.arange(C.shape[1]), sr=22050, hop_length=512)
    for chord in ("Bbm", "Ab", "Fm", "Db"):
        ks = [k for k in range(len(bt)-1) if [c["name"] for c in an["chords"] if c["k0"] <= k <= c["k1"]][0] == chord]
        sel = np.zeros(len(ft), bool)
        for k in ks: sel |= (ft >= bt[k]) & (ft < bt[k+1])
        if sel.any():
            r = C[:, sel].mean(1); r = r / r.sum()
            out[f"{name}:{chord}({len(ks)} beats)"] = " ".join(f"{L.PC[i]}{r[i]:.2f}" for i in np.argsort(-r)[:7])
for k, v in out.items(): print(k, "|", v)
mel = an["melody"]
import collections
h = collections.Counter(L.PC[m["midi"] % 12] for m in mel)
print("melody pcs", h.most_common())
