# Runs on duet1: builds /content/duet/scripts/c1_candidates.json with licences read live from each source's own API.
import json, subprocess, os, re
os.makedirs('/content/duet/scripts', exist_ok=True)
def get(u):
    r=subprocess.run(['curl','-s','--max-time','40',u],capture_output=True,text=True); return json.loads(r.stdout)
def lic_name(url):
    m=re.search(r'licenses/([a-z\-]+)/([\d.]+)', url or '')
    if m: return f"CC {m.group(1).upper()} {m.group(2)}"
    if 'zero' in (url or ''): return 'CC0 1.0'
    return None
ALLOWED={'BY','BY-SA','BY-NC','BY-NC-SA'}
def ok(url):
    m=re.search(r'licenses/([a-z\-]+)/', url or ''); return bool(m and m.group(1).upper() in ALLOWED) or 'publicdomain/zero' in (url or '')
songs=[]
for sid, ident, fname, rank in [('clegg_the_river','diymAR06','01-Derek_Clegg-The_River.flac',1),
                                ('clegg_lost_without_you','diymAR06','03-Derek_Clegg-Lost_Without_You.flac',2),
                                ('frost_dreamers','csr027','csr027_edith-frost_06_dreamers.mp3',3),
                                ('frost_who','csr027','csr027_edith-frost_01_who.mp3',4),
                                ('sleeping_tree_a_bill','12rec.054','The_Sleeping_Tree_-_Leaves_And_Roots_-_05_A_Bill.mp3',5)]:
    d=get(f'https://archive.org/metadata/{ident}'); m=d['metadata']
    f=[x for x in d['files'] if x['name']==fname][0]
    lu=m.get('licenseurl'); title=f.get('title') or re.sub(r'^.*?-\s*','',fname.rsplit('.',1)[0]).replace('_',' ')
    artist=f.get('creator') or m.get('creator')
    if isinstance(artist,list): artist=artist[0]
    if not ok(lu): print('SKIP licence', sid, lu); continue
    src=f'https://archive.org/details/{ident}'
    songs.append(dict(id=sid, song_id=sid, rank=rank, title=title, artist=artist, album=m.get('title'), source_url=src,
        download_url=f'https://archive.org/download/{ident}/{fname}', license=lic_name(lu), license_url=lu,
        license_read_from=f'https://archive.org/metadata/{ident} (metadata.licenseurl)',
        attribution=f'"{title}" by {artist}, from "{m.get("title")}" ({src}), licensed {lic_name(lu)} ({lu})'))
refs=[]
for rid, uid, nick, gender_hint in [('snow_inpeace',33628,'flac lead pell','female'),('snow_imissyou',29407,'Pella - flac','female'),
                                    ('boheart_wayfaring',19749,'LeadVocals in FLAC fromat','male'),('loveshadow_tomorrow',29579,'Vox Dry','male')]:
    x=get(f'http://ccmixter.org/api/query?f=json&ids={uid}')[0]
    f=[y for y in x['files'] if y['file_nicname']==nick][0]
    lu=x['license_url']
    if not ok(lu): print('SKIP licence', rid, lu); continue
    who=x['user_real_name'] or x['user_name']
    refs.append(dict(id=rid, title=x['upload_name'], artist=who, ccmixter_user=x['user_name'], source_url=x['file_page_url'],
        download_url=f['download_url'], file_nicname=nick, license=lic_name(lu), license_url=lu, license_name_ccmixter=x['license_name'],
        license_read_from=f'http://ccmixter.org/api/query?f=json&ids={uid} (license_url)', gender_hint=gender_hint,
        attribution=f'a cappella "{x["upload_name"]}" ({nick}) by {who} ({x["file_page_url"]}), licensed {lic_name(lu)} ({lu})'))
json.dump(dict(songs=songs, refs=refs), open('/content/duet/scripts/c1_candidates.json','w'), indent=1, ensure_ascii=False)
for s in songs+refs: print(s['id'], '|', s['title'], '|', s['artist'], '|', s['license'], s['license_url'])
