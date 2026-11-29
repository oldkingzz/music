import json, subprocess, urllib.parse
def get(u):
    r=subprocess.run(['curl','-s','--max-time','40',u],capture_output=True,text=True); return json.loads(r.stdout)
def ccm(tags, n=10, extra=''):
    d=get(f'http://ccmixter.org/api/query?f=json&tags={tags}&limit={n}&sort=rank{extra}')
    print('== ccm',tags,len(d))
    for x in d:
        fs=[(f['file_nicname'],f['file_format_info'].get('ps'),f['file_extra'].get('type','')) for f in x['files']]
        print(x['upload_id'],'|',x['upload_name'],'|',x['user_name'],'|',x['license_name'],'|',fs[:4])
ccm('acappella,female_vocals',12)
ccm('acappella,male_vocals',12)
q='mediatype:audio AND (subject:folk OR subject:"singer-songwriter" OR subject:acoustic) AND licenseurl:*creativecommons* AND NOT licenseurl:*nd*'
u='https://archive.org/advancedsearch.php?'+urllib.parse.urlencode({'q':q,'fl[]':['identifier','title','creator','licenseurl','downloads'],'rows':40,'sort[]':'downloads desc','output':'json'},doseq=True)
d=get(u); print('== IA', d['response']['numFound'])
for x in d['response']['docs']: print(x.get('identifier'),'|',str(x.get('title'))[:50],'|',str(x.get('creator'))[:30],'|',x.get('licenseurl'),'|',x.get('downloads'))
