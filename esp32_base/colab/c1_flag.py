import json, os, subprocess, sys, shutil
R='/content/drive/MyDrive/duet_colab_run'
p=R+'/stems/makemi_scarborough_fair/song.json'; e=json.load(open(p))
e['unaccompanied']=True
e['note']='Unaccompanied solo singing: the drums/bass/other stems are near-silent (excerpt RMS -83/-87/-69 dBFS); there is no original backing, so the rendered piano_cello is the only real accompaniment. Chords must come from the vocal melody.'
e['composition_status']='traditional English ballad (offshoot of Child 2, The Elfin Knight), public domain'
e['title_zh']='斯卡布罗集市'
json.dump(e, open(p+'.tmp_c1','w'), indent=1, ensure_ascii=False); os.replace(p+'.tmp_c1', p)
q=R+'/stems/frost_dreamers/song.json'; f=json.load(open(q))
f['composition_status']='written by Edith Frost (all songs written and (c) Edith Frost, per the csr027 release notes); released by the Comfort Stand netlabel under CC BY-NC 1.0'
json.dump(f, open(q+'.tmp_c1','w'), indent=1, ensure_ascii=False); os.replace(q+'.tmp_c1', q)
r=subprocess.run([sys.executable,'/content/duet/scripts/c1_stage.py','manifest'],capture_output=True,text=True); print(r.stderr[-300:])
for fn in ['c1_stage.py','c1_musicgen.py','c1_candidates.json']: shutil.copy('/content/duet/scripts/'+fn, R+'/scripts/'+fn)
subprocess.Popen(f'cd /content/duet && nohup {sys.executable} /content/duet/scripts/c1_musicgen.py makemi_scarborough_fair 30 > /content/duet/logs/c1_musicgen_makemi.log 2>&1 &', shell=True); print('mg2 launched')
