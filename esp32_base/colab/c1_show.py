import json, os
R='/content/drive/MyDrive/duet_colab_run'
e=json.load(open(f'{R}/stems/frost_dreamers/song.json'))
for k in ['title','title_ascii','artist','license','duration_s','bpm','key','key_method','singer_gender_guess','singer_gender_basis','vocal_median_f0_hz','excerpt','excerpt_frames','vocal_clarity','demucs']: print(k, '=', e.get(k))
print(os.listdir(f'{R}/stems/frost_dreamers'), os.listdir(f'{R}/stems/frost_dreamers/excerpt'))
