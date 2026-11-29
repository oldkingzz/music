import json, subprocess, urllib.parse
def get(u):
    r=subprocess.run(['curl','-s','--max-time','40',u],capture_output=True,text=True); return json.loads(r.stdout)
for ident in ['ScarboroughFaircanticle','scarorough-fair','scarborough-fair-guy-wolff','kazuko-toelken-shenandoah','raretunes_505_auld-lang-syne-1','raretunes_275_auld-lang-syne-2','ScarboroughFair_350']:
    d=get(f'https://archive.org/metadata/{ident}'); m=d['metadata']
    print('==',ident,'|',m.get('title'),'|',m.get('creator'),'|',m.get('licenseurl'),'|',str(m.get('description'))[:200].replace('\n',' '))
    for f in d['files']:
        if f['name'].lower().endswith(('.mp3','.flac','.ogg','.wav')): print('   ',f['name'],f.get('length'),f.get('format'),f.get('source'))
u='https://archive.org/advancedsearch.php?'+urllib.parse.urlencode({'q':'creator:("Derek Piotr") AND mediatype:audio','fl[]':['identifier','title','creator','licenseurl'],'rows':60,'output':'json'},doseq=True)
for x in get(u)['response']['docs']: print(x['identifier'],'|',x.get('title'),'|',x.get('creator'),'|',x.get('licenseurl'))
print(json.dumps(json.load(open('/content/duet/screen.json')),indent=0)[:3000])
