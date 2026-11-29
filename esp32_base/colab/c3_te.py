import json, os
R = "/content/drive/MyDrive/duet_colab_run"
for sid in sorted(os.listdir(f"{R}/accompaniment")):
    p = f"{R}/accompaniment/{sid}/analysis.json"
    if not os.path.exists(p): continue
    an = json.load(open(p))
    print(sid, an["key"], an["bpm"], "tuning", an.get("tuning_semitones"), json.dumps(an["chord_agreement_with_baseline"])[150:], "chorus", an["chorus"], "pickup", an["pickup_beats"])
    print(" third", json.dumps({k: v for k, v in (an.get("third_evidence") or {}).items() if k != "rule"}))
    print(" chords", [(round(c["t"], 1), c["name"], c.get("hmm_name"), c.get("third"), c["k1"] - c["k0"] + 1) for c in an["chords"]][:40])
    print(" warn", an["warnings"], "hist", an.get("chord_segment_beats_hist"), "mel", len(an["melody"]), an.get("vocal_range_midi"), an.get("melody_octave_fix_semitones"))
    rp = f"{R}/accompaniment/{sid}/render.json"
    if os.path.exists(rp):
        r = json.load(open(rp)); print(" render", json.dumps({k: v for k, v in r.items() if k not in ("arrangement", "spectral_balance_db")}))
        print(" spectral diff", r["spectral_balance_db"]["diff"])
b = json.load(open(f"{R}/export_for_mac/bundle.json"))
for s in b["songs"]:
    for tb in s["timebases"]:
        print(s["id"], tb["id"], tb["gain_db"], json.dumps(tb["checks"]))
        for v in tb["vocals"]: print("   ", v["id"], v.get("peak_limiter"))
