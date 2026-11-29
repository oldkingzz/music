import json, os, numpy as np, soundfile as sf
R='/content/drive/MyDrive/duet_colab_run'
m=json.load(open(R+'/stems/manifest.json'))
print('manifest songs', [s['id'] for s in m['songs']], 'refs', [r['id'] for r in m['refs']])
for s in m['songs']:
    print(s['id'], s['title_ascii'], s['bpm'], s['key'], s['key_method'][-45:], s['singer_gender_guess'], s['vocal_median_f0_hz'], s['excerpt'], s['excerpt_frames'], {k:v for k,v in s['vocal_clarity'].items() if k!='method'})
    ex=R+'/stems/'+s['id']+'/excerpt'
    for n in ['vocals','drums','bass','other']:
        x,_=sf.read(ex+'/'+n+'.wav'); print('   ', n, x.shape, 'rms dBFS %.1f'%(20*np.log10(np.sqrt((x**2).mean())+1e-12)))
print('input_song:', os.listdir(R+'/input_song'))
print(json.load(open(R+'/accompaniment/frost_dreamers/ambient_musicgen.json')))
print(os.listdir(R+'/accompaniment/frost_dreamers'))
