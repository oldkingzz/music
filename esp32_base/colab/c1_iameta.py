import json, subprocess
def get(u):
    r=subprocess.run(['curl','-s','--max-time','40',u],capture_output=True,text=True); return json.loads(r.stdout)
for ident in ['diymAR06','csr027','12rec.054']:
    d=get(f'https://archive.org/metadata/{ident}')
    m=d['metadata']; print('==',ident, m.get('title'), '|', m.get('creator'), '|', m.get('licenseurl'), '|', str(m.get('subject'))[:100])
    for f in d['files']:
        if f['name'].lower().endswith(('.mp3','.flac','.ogg')) and f.get('source')=='original':
            print('  ',f['name'], f.get('length'), f.get('format'), f.get('size'))
print(open('/content/duet/logs/pip_demucs.log').read()[-600:])
