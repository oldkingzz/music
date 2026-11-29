# Runs on duet1: reference-voice candidates from Derek Piotr's field recordings on archive.org (ccMixter files return 403 to the VM).
# Also song-2 candidates (traditional tunes). Licences read live from archive.org metadata.
import json, subprocess, re
def get(u):
    r=subprocess.run(['curl','-s','--max-time','40',u],capture_output=True,text=True); return json.loads(r.stdout)
def lic_name(url):
    m=re.search(r'licenses/([a-z\-]+)/([\d.]+)', url or '')
    if m: return f"CC {m.group(1).upper()} {m.group(2)}"
    if 'publicdomain/zero' in (url or ''): return 'CC0 1.0'
    if 'publicdomain/mark' in (url or ''): return 'Public Domain Mark 1.0'
    return None
def ok(url):
    m=re.search(r'licenses/([a-z\-]+)/', url or '')
    return bool(m and m.group(1).upper() in {'BY','BY-SA','BY-NC','BY-NC-SA'}) or 'publicdomain' in (url or '')
def singer_of(m):
    cr=m.get('creator'); crl=cr if isinstance(cr,list) else [cr]
    parts=[x.strip() for c in crl for x in (re.split(r',\s*(?![^()]*\))', c) if 'Derek Piotr' in c else [c])]
    rest=[x for x in parts if x!='Derek Piotr']
    return ', '.join(rest) if rest else ', '.join(parts)
p='/content/duet/scripts/c1_candidates.json'; d=json.load(open(p))
d['refs_ccmixter_failed']=d.get('refs_ccmixter_failed') or d['refs']
refs=[]
for rid, ident, gender_meta in [('gardham_cushie','cushie-butterfield','male'),('hands_king_of_rome','daniel-hands-the-king-of-rome','male'),
                                ('terrell_barbara_allen','duane-terrell-barbara-allen','male'),('cook_greencastle','greencastle-jenny','female'),
                                ('toelken_shenandoah','kazuko-toelken-shenandoah','female'),('robinson_married','i-wonder-when-i-shall-be-married','female')]:
    x=get(f'https://archive.org/metadata/{ident}'); m=x['metadata']
    fs=[f for f in x['files'] if f['name'].lower().endswith(('.flac','.wav'))] or [f for f in x['files'] if f['name'].lower().endswith('.mp3')]
    if not fs: print('no audio', ident); continue
    f=fs[0]; lu=m.get('licenseurl')
    if not ok(lu): print('SKIP', ident, lu); continue
    singer=singer_of(m)
    src=f'https://archive.org/details/{ident}'
    refs.append(dict(id=rid, title=m.get('title'), artist=singer, source_url=src, download_url=f'https://archive.org/download/{ident}/{f["name"]}'.replace(' ','%20'),
        license=lic_name(lu), license_url=lu, license_read_from=f'https://archive.org/metadata/{ident} (metadata.licenseurl)', gender_meta=gender_meta,
        description_src=re.sub('<[^>]+>',' ',str(m.get('description')))[:300],
        attribution=f'"{m.get("title")}" sung by {singer}, recorded by Derek Piotr ({src}), licensed {lic_name(lu)} ({lu})'))
d['refs']=refs
trad=[]
for sid, ident, fname, comp in [('wolff_scarborough_fair','scarborough-fair-guy-wolff',None,'traditional English ballad (Child 2), public domain'),
                                ('mcguinn_auld_lang_syne','raretunes_505_auld-lang-syne-1','raretunesmcguinnauld.flac','words Robert Burns 1788, traditional tune, public domain'),
                                ('metsika_scarborough_fair','ScarboroughFaircanticle','Scarborogh_fair.mp3','title says Scarborough Fair/Canticle: if it uses the Simon & Garfunkel Canticle counter-melody that part is NOT public domain'),
                                ('cuffe_auld_lang_syne','raretunes_275_auld-lang-syne-2','raretunescuffeauldlang.flac','words Robert Burns 1788, traditional tune, public domain')]:
    x=get(f'https://archive.org/metadata/{ident}'); m=x['metadata']
    if fname is None: fname=[f['name'] for f in x['files'] if f['name'].lower().endswith('.mp3')][0]
    lu=m.get('licenseurl')
    if not ok(lu): print('SKIP', ident, lu); continue
    singer=singer_of(m)
    src=f'https://archive.org/details/{ident}'
    t=m.get('title')
    trad.append(dict(id=sid, song_id=sid, title=t, artist=singer, source_url=src, download_url=f'https://archive.org/download/{ident}/{fname}'.replace(' ','%20'),
        license=lic_name(lu), license_url=lu, license_read_from=f'https://archive.org/metadata/{ident} (metadata.licenseurl)', gender_meta='male' if singer in ('Guy Wolff','Roger McGuinn','Tony Cuffe') else 'female',
        composition_status=comp, description_src=re.sub('<[^>]+>',' ',str(m.get('description')))[:300],
        attribution=f'"{t}" performed by {singer} ({src}), recording licensed {lic_name(lu)} ({lu}); composition: {comp}'))
d['songs']=[s for s in d['songs'] if s['id'] not in {t['id'] for t in trad}]+trad
json.dump(d, open(p,'w'), indent=1, ensure_ascii=False)
for s in refs+trad: print(s['id'],'|',s['artist'],'|',s['license'],'|',s['download_url'][-50:],'|',s['description_src'][:120])
print(subprocess.run('tail -c 300 /content/duet/logs/c1_song_frost_dreamers.log; tail -c 300 /content/duet/logs/c1_run.log',shell=True,capture_output=True,text=True).stdout)
