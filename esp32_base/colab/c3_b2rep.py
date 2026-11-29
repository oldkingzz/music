import json, os, sys
sys.path.insert(0, "/content/duet/c3")
import c3_lib as L
R = "/content/drive/MyDrive/duet_colab_run"
b = json.load(open(f"{R}/export_for_mac/bundle.json"))
print("rev", b["revision"])
for s in b["songs"]:
    if s.get("batch") != 2: continue
    print(s["id"], s.get("origin"), s.get("language"), s["key"], s["bpm"], "piano", s.get("piano_shipped"))
    for tb in s["timebases"]:
        c = tb["checks"]
        print("   ", tb["id"], "gain", tb["gain_db"], "mix", c["orig_vocal_plus_piano_cello_lufs"], "worst", c["worst_pair_peak_dbfs_after_gain"], "voc", [v["id"] for v in tb["vocals"]], "acc", [a["id"] for a in tb["accompaniments"]], "lim", [(v["id"], v["peak_limiter"]["gain_reduction_max_db"], v["peak_limiter"]["share_touched"]) for v in tb["vocals"]])
    print("    gates", json.dumps(s.get("gates")))
    vc = f"{R}/vocals_vc/{s['id']}/vc.json"
    if os.path.exists(vc):
        d = json.load(open(vc)); print("    vc voices", [(v.get("voice_id"), {k: v.get(k) for k in ("passed", "pass", "status", "ok") if k in v}) for v in d.get("voices", [])])
    L.voices_available(R, s["id"]); print("    skips", L.VOICE_SKIPS.get(s["id"]))
    r = json.load(open(f"{R}/accompaniment/{s['id']}/render.json"))
    print("    render", {k: r.get(k) for k in ("piano_time_within_2_semitones_of_vocal", "sung_time_semitone_off_chord_and_out_of_key", "beat_chroma_cosine_vs_bass_plus_other", "beat_chroma_cosine_chance_level_fourth_shift", "lag_vs_bass_plus_other_ms", "tuning_render_semitones", "tuning_target_semitones")})
