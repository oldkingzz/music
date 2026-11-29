import json, sys, collections
sys.path.insert(0, "/content/duet/c3")
import numpy as np, librosa
import c3_lib as L
R = "/content/drive/MyDrive/duet_colab_run"; sid = "frost_dreamers"
an = json.load(open(f"{R}/accompaniment/{sid}/analysis.json"))
ex = f"{R}/stems/{sid}/excerpt"
nod = L.read(f"{ex}/bass.wav") + L.read(f"{ex}/other.wav")
y = L.to22(nod)
print("tuning (fraction of semitone):", librosa.estimate_tuning(y=y, sr=22050))
harm, _ = librosa.effects.hpss(y)
bt = np.array(an["beats"] + [an["beat_end"]])
from duet_host import v1_analyze as A
rows = A._beat_chroma(harm, 22050, bt)
base = L.baseline_chords(rows)
hm = [L.hmm_abs(z, an["tonic_pc"]) for z in an["chord_per_beat"]]
pairs = collections.Counter((L.PC[b[0]] + ("m" if b[1] == "min" else ""), L.PC[h[0]] + {"maj": "", "min": "m", "dim": "dim"}[h[1]]) for b, h in zip(base, hm) if b)
print("baseline -> hmm pairs:", pairs.most_common(15))
prof = rows.sum(0); prof /= prof.sum()
print("mean chroma:", {L.PC[i]: round(float(prof[i]), 3) for i in range(12)})
print("chords:", [(round(c["t"],1), c["name"], c["k1"]-c["k0"]+1) for c in an["chords"]][:60])
print("hist", an["chord_segment_beats_hist"], "pickup", an["pickup_beats"], an["downbeat_scores"], "chorus", an["chorus"])
print("melody n", len(an["melody"]), "range", an["vocal_range_midi"], an["melody_octave_fix_semitones"], an["melody_octave_reference"])
print("phrases", len(an["phrases"]), "warnings", an["warnings"])
print(json.dumps({k: v for k, v in json.load(open(f"{R}/accompaniment/{sid}/render.json")).items() if k != "arrangement"}))
