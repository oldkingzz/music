import json, subprocess, sys
p='/content/duet/scripts/c1_candidates.json'; d=json.load(open(p))
for s in d['songs']:
    if s['id']=='mcguinn_auld_lang_syne':
        s.update(rank=2, title='Auld Lang Syne', title_ascii='Auld Lang Syne', title_zh='友谊地久天长', gender_meta='male')
        s['attribution']=s['attribution'].replace('"Auld lang syne 1"','"Auld Lang Syne" (archive.org title "Auld lang syne 1", Raretunes Archive)')
        print(s['attribution'])
json.dump(d, open(p,'w'), indent=1, ensure_ascii=False)
subprocess.Popen(f'cd /content/duet && nohup {sys.executable} /content/duet/scripts/c1_stage.py song mcguinn_auld_lang_syne > /content/duet/logs/c1_song_mcguinn.log 2>&1 &', shell=True); print('launched')
