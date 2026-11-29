import json, subprocess, re
def sh(u):
    return subprocess.run(['curl','-sL','--max-time','25',u],capture_output=True).stdout.decode('utf-8','replace')
m=json.loads(sh('https://archive.org/metadata/raretunes_505_auld-lang-syne-1'))['metadata']
print({k:m.get(k) for k in ['uploader','collection','creator','description','licenseurl','publicdate','rights','contributor','source','notes']})
for u in ['http://www.raretunes.org/recordings/auld-lang-syne-1/','https://www.ibiblio.org/jimmy/folkden-wp/','https://folkden.wordpress.com/?s=auld+lang+syne','https://www.ibiblio.org/jimmy/folkden-wp/?s=auld+lang+syne']:
    t=sh(u); txt=re.sub(r'<[^>]+>',' ',t); txt=re.sub(r'\s+',' ',txt)
    i=[mm.start() for mm in re.finditer(r'(?i)creative ?commons|licen[cs]e|auld', txt)][:6]
    print('==',u,len(t)); 
    for j in i: print('   ...',txt[max(0,j-150):j+200])
    print('   links:', sorted(set(re.findall(r'creativecommons\.org/licenses/[a-z\-]+/[\d.]+[a-z/]*', t)))[:5])
