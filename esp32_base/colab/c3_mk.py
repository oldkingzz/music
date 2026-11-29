import json
R = "/content/drive/MyDrive/duet_colab_run"
an = json.load(open(f"{R}/accompaniment/makemi_scarborough_fair/analysis.json"))
for k in ("key", "bpm", "scale_fit", "chord_confidence", "tuning_semitones", "tuning_drift", "third_evidence", "chorus", "pickup_beats", "warnings", "vocal_range_midi", "melody_octave_fix_semitones", "chord_segment_beats_hist", "downbeat_scores"):
    print(k, json.dumps(an.get(k)))
print([(round(c["t"],1), c["name"], c.get("third"), c["k1"]-c["k0"]+1, c["p"]) for c in an["chords"]][:45])
print(len(an["melody"]), an["melody"][:8], len(an["phrases"]))
r = json.load(open(f"{R}/accompaniment/makemi_scarborough_fair/render.json"))
print({k: v for k, v in r.items() if k not in ("arrangement",)})
