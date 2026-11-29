import json, subprocess, re, urllib.parse
def sh(u): return subprocess.run(['curl','-sL','--max-time','25','-A','duet-research/0.1',u],capture_output=True).stdout.decode('utf-8','replace')
for ident in ['kazuko-toelken-shenandoah','harvest-home-steve-gardham','scarborough-fair-guy-wolff','cambric-shirt','ScarboroughFaircanticle','csr027','diymAR06']:
    m=json.loads(sh(f'https://archive.org/metadata/{ident}'))['metadata']
    print(ident,'| uploader',m.get('uploader'),'| coll',m.get('collection'),'|',m.get('licenseurl'),'|',re.sub('<[^>]+>',' ',str(m.get('description')))[:160])
u='https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(dict(action='query',format='json',titles='File:Scarborough Fair.ogg|File:Danny Boy - Stuart Burrows.ogg',prop='imageinfo',iiprop='url|size|user|extmetadata'))
for p in json.loads(sh(u))['query']['pages'].values():
    ii=p['imageinfo'][0]; em=ii['extmetadata']
    print(p['title'], ii['user'], ii['size'], {k:re.sub('<[^>]+>',' ',str(em.get(k,{}).get('value')))[:200] for k in ['Artist','LicenseShortName','LicenseUrl','ImageDescription','Credit']})
