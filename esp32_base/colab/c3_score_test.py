"""Score the TEST analysis against the synthetic song's known chords / beats / key; print the render checks."""
import json, sys, subprocess
import numpy as np
TR = "/content/duet/testR"
an = json.load(open(f"{TR}/accompaniment/test_song/analysis.json"))
tr = json.load(open(f"{TR}/test_truth.json"))
bt = np.array(an["beats"] + [an["beat_end"]])
bars = tr["bars"]
ok = tot = 0
for k in range(len(bt) - 1):
    mid = 0.5 * (bt[k] + bt[k + 1])
    b = [x for x in bars if x["t"] <= mid < x["t"] + x["dur"]]
    if not b:
        continue
    tot += 1
    z = an["chord_per_beat"][k]
    name = [c["name"] for c in an["chords"] if c["k0"] <= k <= c["k1"]][0]
    ok += name == b[0]["name"]
spb = 60 / tr["bpm"]
true_beats = tr["first_beat"] + spb * np.arange(200)
off = [float(true_beats[np.argmin(np.abs(true_beats - t))] - t) for t in an["beats"]]
true_db = [tr["first_beat"] + 4 * spb * i for i in range(40)]
dbok = np.mean([min(abs(d - t) for t in true_db) < 0.1 for d in an["downbeats"]])
print(json.dumps({"chord_beat_accuracy_vs_truth": round(ok / max(1, tot), 3), "beats_scored": tot, "key": an["key"], "bpm": an["bpm"],
                  "beat_offset_median_ms": round(1000 * float(np.median(off)), 1), "beat_offset_max_ms": round(1000 * float(np.max(np.abs(off))), 1),
                  "downbeats_on_true_bar_starts": round(float(dbok), 3), "pickup": an["pickup_beats"], "chorus": an["chorus"],
                  "segment_hist": an.get("chord_segment_beats_hist"), "n_melody": len(an["melody"]),
                  "agreement": an["chord_agreement_with_baseline"], "warnings": an["warnings"]}, indent=1))
print(json.dumps(json.load(open(f"{TR}/accompaniment/test_song/render.json")), indent=1)[:3500])
nj = json.load(open(f"{TR}/accompaniment/test_song/night/night.json"))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("spectral_balance_db", "arrangement")} for k, v in nj["files"].items()}, indent=1)[:2500])
print(open(f"{TR}/export_status.json").read()[:1500])
print(subprocess.run("grep -i -A3 'license\\|^Files' /usr/share/doc/musescore-general-soundfont/copyright | head -30; grep -i -B2 -A3 'license' /usr/share/doc/fluid-soundfont-gm/copyright | head -20; grep -i 'license' /usr/share/doc/rubberband-cli/copyright | head", shell=True, capture_output=True, text=True).stdout)
