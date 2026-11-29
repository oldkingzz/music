import json, sys
sys.path.insert(0, "/content/duet/c3")
import c3_export as X
R = "/content/drive/MyDrive/duet_colab_run"
for sid, v in X.b2_state(R).items():
    print(sid, v["status"], v.get("why"), v.get("piano"), json.dumps(v.get("numbers")))
    an = json.load(open(f"{R}/accompaniment/{sid}/analysis.json"))
    print("  unacc", an.get("unaccompanied"), "drift", an.get("tuning_drift"), "third", {k: v for k, v in (an.get("third_evidence") or {}).items() if k != "rule"})
    print("  hist", an.get("chord_segment_beats_hist"), [(c["name"], c["k1"]-c["k0"]+1) for c in an["chords"]][:24])
