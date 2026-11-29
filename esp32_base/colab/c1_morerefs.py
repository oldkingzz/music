import json, subprocess, re, sys
def get(u):
    r=subprocess.run(['curl','-s','--max-time','40',u],capture_output=True,text=True); return json.loads(r.stdout)
p='/content/duet/scripts/c1_candidates.json'; d=json.load(open(p))
have={r['id'] for r in d['refs']}
for rid, ident in [('brennan_careless_love','martin-brennan-careless-love'),('vance_sun_goes_down','frank-vance-when-the-sun-goes-down-again'),
                   ('stewart_health','heres-a-health-to-the-company'),('gardham_harvest_home','harvest-home-steve-gardham'),('hawkins_baby','i-used-to-call-her-baby')]:
    if rid in have: continue
    x=get(f'https://archive.org/metadata/{ident}'); m=x['metadata']; lu=m.get('licenseurl')
    if 'by-nc-sa' not in (lu or '') and 'by/' not in (lu or ''): print('SKIP',ident,lu); continue
    f=[f for f in x['files'] if f['name'].lower().endswith('.mp3')][0]
    cr=m.get('creator'); crl=cr if isinstance(cr,list) else [cr]
    singer=', '.join(y for c in crl for y in [z.strip() for z in c.split(',')] if y!='Derek Piotr')
    src=f'https://archive.org/details/{ident}'
    ln='CC BY-NC-SA '+re.search(r'/([\d.]+)/',lu).group(1)
    d['refs'].append(dict(id=rid, title=m.get('title'), artist=singer, source_url=src, download_url=f'https://archive.org/download/{ident}/{f["name"]}'.replace(' ','%20'),
        license=ln, license_url=lu, license_read_from=f'https://archive.org/metadata/{ident} (metadata.licenseurl)', gender_meta='male',
        description_src=re.sub('<[^>]+>',' ',str(m.get('description')))[:300], attribution=f'"{m.get("title")}" sung by {singer}, recorded by Derek Piotr ({src}), licensed {ln} ({lu})'))
    print(rid, singer, ln, d['refs'][-1]['description_src'][:150])
json.dump(d, open(p,'w'), indent=1, ensure_ascii=False)
ids='gardham_cushie hands_king_of_rome terrell_barbara_allen toelken_shenandoah cook_greencastle brennan_careless_love vance_sun_goes_down stewart_health gardham_harvest_home hawkins_baby'
subprocess.Popen(f'cd /content/duet && nohup {sys.executable} /content/duet/scripts/c1_stage.py refs {ids} > /content/duet/logs/c1_refs2.log 2>&1 &', shell=True); print('launched')
