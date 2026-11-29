import json, subprocess
def get(u):
    r=subprocess.run(['curl','-s','--max-time','40',u],capture_output=True,text=True); return json.loads(r.stdout)
d=get('https://archive.org/metadata/diymAR06')
for f in d['files']:
    if f['name'].lower().endswith(('.mp3','.flac','.ogg')): print('  ',f['name'], f.get('length'), f.get('format'), f.get('source'))
for uid in [29407,33628,19749,29579,24843]:
    x=get(f'http://ccmixter.org/api/query?f=json&ids={uid}')[0]
    print('==',uid,x['upload_name'],x['user_name'],x['user_real_name'],x['license_name'],x['license_url'],x['file_page_url'])
    for f in x['files']: print('   ',f['file_nicname'],f['file_format_info'].get('ps'),f['file_extra'].get('type'),f['download_url'])
