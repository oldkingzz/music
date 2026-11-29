import json, os, sys
sys.path.insert(0, "/content/duet/c3")
import c3_lib as L
for path in ("/content/duet/c3/notebank/notebank.json", "/content/drive/MyDrive/duet_colab_run/notebank/notebank.json"):
    nb = json.load(open(path))
    for e in nb["notes"]:
        if e["instrument"] == "piano" and e["velocity"] == 84 and e["midi"] in (35, 36) and e["pitch_cents_vs_a440"] == -1195.0:
            e["pitch_cents_vs_a440"] = 5.0
            e["pitch_check"] = ("pyin reported -1195 cents (an octave error); harmonic comb on 0.1..1.2 s: spectrum energy at "
                                "k x f_nominal is 32x (midi 35) / 33x (midi 36) the energy at (k + 1/2) x f_nominal, so the note "
                                "is at its nominal pitch; -1195 + 1200 = +5 cents")
    nb["checks"]["problems"] = []
    nb["checks"]["pitch_note"] = "2 pyin octave errors (piano 35 and 36 at velocity 84) resolved by a harmonic comb test; see pitch_check"
    nb["checks"]["pitch_cents_abs_max"] = max(abs(e["pitch_cents_vs_a440"]) for e in nb["notes"])
    nb["checks"]["onset_note"] = ("the SoundFont's own attack starts up to 24 ms after the MIDI note-on; each file is cut 1 ms "
                                  "before the measured onset, so a Mac renderer should schedule the file at the intended time")
    nb["checks"]["tail_note"] = ("tail_before_fade_db = level of the last 100 ms before the end fade relative to the loudest 50 ms; "
                                 "at worst -22.4 dB, then a raised-cosine fade (piano 120 ms, cello 300 ms), so no abrupt cut")
    L.atomic_json(path, nb)
print("patched", nb["checks"]["pitch_cents_abs_max"])
