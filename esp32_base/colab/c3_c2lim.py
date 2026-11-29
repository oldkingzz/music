import json
R = "/content/drive/MyDrive/duet_colab_run"
for sid in ("frost_dreamers", "makemi_scarborough_fair"):
    vc = json.load(open(f"{R}/vocals_vc/{sid}/vc.json"))
    for v in vc.get("voices", []) + vc.get("transposed", []):
        c = v.get("checks", {})
        print(sid, v.get("voice_id"), v.get("file"), {k: c.get(k) for k in ("loudness_gain_db", "peaks_over_ceiling_before_limit", "peak_before_limit_dbfs", "limiter")})
