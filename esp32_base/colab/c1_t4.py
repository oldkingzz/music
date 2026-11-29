import json, subprocess, sys
R='/content/drive/MyDrive/duet_colab_run'
for r in json.load(open(R+'/refs/refs.json')): print(json.dumps(r, ensure_ascii=False))
print(json.load(open(R+'/stems/manifest.json'))['refs'][0]['id'])
# launch song-2 screen (traditional tunes) now that refs are out
subprocess.Popen(f'cd /content/duet && nohup {sys.executable} /content/duet/scripts/c1_stage.py screen > /content/duet/logs/c1_screen2.log 2>&1 &', shell=True); print('screen2 launched')
import transformers, inspect
from transformers import MusicgenMelodyForConditionalGeneration, AutoProcessor
print(transformers.__version__, 'MusicgenMelody OK')
