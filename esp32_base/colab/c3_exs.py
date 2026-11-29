import json
e = json.load(open("/content/drive/MyDrive/duet_colab_run/status/export.json"))
print({k: e.get(k) for k in ("revision", "time", "tar_mb", "songs", "sizes_mb", "missing", "excluded", "piano_left_out", "loudness_target_lufs", "error")})
