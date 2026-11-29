import json, subprocess, sys
p='/content/duet/scripts/c1_candidates.json'; d=json.load(open(p))
for s in d['songs']:
    if s['title'].startswith('Derek Clegg-'):
        s['title']=s['title'][len('Derek Clegg-'):]
        s['attribution']=s['attribution'].replace('"Derek Clegg-','"')
json.dump(d, open(p,'w'), indent=1, ensure_ascii=False)
CMD = globals().get('CMD', 'refs && screen')
parts=' && '.join(f'{sys.executable} /content/duet/scripts/c1_stage.py {c.strip()}' for c in CMD.split('&&'))
subprocess.Popen(f'cd /content/duet && nohup sh -c "{parts}" >> /content/duet/logs/c1_run.log 2>&1 &', shell=True)
print('launched:', parts)
