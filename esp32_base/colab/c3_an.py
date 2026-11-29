import json
an = json.load(open("/content/drive/MyDrive/duet_colab_run/accompaniment/frost_dreamers/analysis.json"))
print({k: an[k] for k in ("key", "bpm", "tuning_semitones", "tuning_vocals_semitones", "chord_agreement_with_baseline", "warnings", "chorus", "pickup_beats", "key_confidence")})
