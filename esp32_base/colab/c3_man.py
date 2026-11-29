import json
R="/content/drive/MyDrive/duet_colab_run"
print(open(f"{R}/stems/manifest.json").read()[:3000])
import soundfile as sf, os
for f in sorted(os.listdir(f"{R}/stems/frost_dreamers/excerpt")):
    print(f, sf.info(f"{R}/stems/frost_dreamers/excerpt/{f}").frames if f.endswith('.wav') else '')
