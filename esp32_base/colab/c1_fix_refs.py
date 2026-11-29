import json, os, subprocess, sys, shutil
R='/content/drive/MyDrive/duet_colab_run'
p='/content/duet/scripts/c1_candidates.json'; d=json.load(open(p))
d['ref_desc']['voice_b']=dict(description_zh='男声，中音区（不算低沉），无伴奏的美国阿巴拉契亚民歌演唱（Frank Vance 唱《When the Sun Goes Down Again》）',
    description_en='Male voice, middle range (not especially low), unaccompanied Appalachian folk singing (Frank Vance, "When the Sun Goes Down Again")')
d['voice_b_replaced']=dict(old='gardham_harvest_home', reason='window 48.62-60.62 s measured as speech, not singing: held notes >=200 ms cover 2% of the window (voice_a 64%, song vocals 65-69%); likely talk between concertina tunes')
json.dump(d, open(p,'w'), indent=1, ensure_ascii=False)
os.makedirs(R+'/logs', exist_ok=True)
shutil.copy(R+'/refs/voice_b.wav', R+'/logs/voice_b_REJECTED_gardham_speech.wav')
r=subprocess.run([sys.executable,'/content/duet/scripts/c1_stage.py','refs_publish','voice_a=toelken_shenandoah','voice_b=vance_sun_goes_down'],capture_output=True,text=True); print(r.stdout[-200:], r.stderr[-300:])
for x in json.load(open(R+'/refs/refs.json')):
    x['measured']['held_note_time_ratio']={'voice_a':0.641,'voice_b':None}[x['id']]
# song 2 key fix
q=R+'/stems/makemi_scarborough_fair/song.json'; e=json.load(open(q))
e['key']='D major'; e['key_method']='Krumhansl-Schmuckler on mean CQT chroma of the VOCAL stem (unaccompanied song; r=0.724, runner-up D minor r=0.627, A major 0.619). The tune is usually sung modally (Dorian), so D minor/Dorian is plausible: treat as uncertain'
e['bpm_method']='librosa.beat.beat_track on the full mix: UNRELIABLE for an unaccompanied, rubato solo voice'
json.dump(e, open(q+'.tmp_c1','w'), indent=1, ensure_ascii=False); os.replace(q+'.tmp_c1', q)
subprocess.run([sys.executable,'/content/duet/scripts/c1_stage.py','manifest'])
for fn in ['c1_stage.py','c1_musicgen.py','c1_candidates.json']: shutil.copy('/content/duet/scripts/'+fn, R+'/scripts/'+fn)
m=json.load(open(R+'/stems/manifest.json'))
print([(s['id'],s['key']) for s in m['songs']]); print(json.dumps(m['refs'][1], ensure_ascii=False))
