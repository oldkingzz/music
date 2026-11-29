import json, subprocess, sys
p='/content/duet/scripts/c1_candidates.json'; d=json.load(open(p))
G={'clegg_the_river':'male','clegg_lost_without_you':'male','frost_dreamers':'female','frost_who':'female','sleeping_tree_a_bill':'male'}
for s in d['songs']: s['gender_meta']=G.get(s['id'])
for s in d['songs']:
    if s['id']=='frost_dreamers': s['rank']=1; s['title_ascii']='Dreamers'
json.dump(d, open(p,'w'), indent=1, ensure_ascii=False)
subprocess.Popen(f'cd /content/duet && nohup {sys.executable} /content/duet/scripts/c1_stage.py song frost_dreamers > /content/duet/logs/c1_song_frost_dreamers.log 2>&1 &', shell=True)
print('launched song1')
