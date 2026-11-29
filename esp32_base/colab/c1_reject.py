import os, json, subprocess, sys, time, urllib.parse
R='/content/drive/MyDrive/duet_colab_run'; sid='mcguinn_auld_lang_syne'
reason=dict(song_id=sid, rejected_by='C1', time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
  reason='Recording licence is NoDerivs at its origin. archive.org item raretunes_505_auld-lang-syne-1 was uploaded by a third party (raretunes@ganzie.com, Raretunes Archive) with CC BY-NC-SA 2.5 Scotland, '
         'but http://www.raretunes.org/recordings/auld-lang-syne-1/ says reworking requires the owner\'s agreement and links CC BY-NC-ND 4.0, and the performer\'s own Folk Den '
         '(https://www.ibiblio.org/jimmy/folkden-wp/) states "Folk Den Songs by Roger McGuinn is licensed under a Creative Commons Attribution-Noncommercial-No Derivative Works 3.0 United States License". '
         'ND is excluded by contract rule 5. Do not use these files.')
txt=json.dumps(reason, indent=1)+'\n'
for sub in ['stems','vocals_vc','accompaniment']:
    d=f'{R}/{sub}/{sid}'
    if os.path.isdir(d):
        open(d+'/REJECTED.tmp_c1','w').write(txt); os.replace(d+'/REJECTED.tmp_c1', d+'/REJECTED')
        # DONE renamed (not deleted) so no reader picks the song up
        if os.path.exists(d+'/DONE'): os.replace(d+'/DONE', d+'/DONE.rejected')
        print('rejected', d, os.listdir(d))
r=subprocess.run([sys.executable,'/content/duet/scripts/c1_stage.py','manifest'],capture_output=True,text=True); print(r.stderr[-300:])
print([s['id'] for s in json.load(open(R+'/stems/manifest.json'))['songs']])
# add Commons candidate
p='/content/duet/scripts/c1_candidates.json'; d=json.load(open(p))
u='https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(dict(action='query',format='json',titles='File:Scarborough Fair.ogg',prop='imageinfo',iiprop='url|user|extmetadata'))
pg=list(json.loads(subprocess.run(['curl','-s','-A','duet-research/0.1',u],capture_output=True).stdout)['query']['pages'].values())[0]
ii=pg['imageinfo'][0]; em=ii['extmetadata']
d['songs']=[s for s in d['songs'] if s['id']!='makemi_scarborough_fair']
d['songs'].append(dict(id='makemi_scarborough_fair', song_id='makemi_scarborough_fair', rank=2, title='Scarborough Fair', title_ascii='Scarborough Fair', title_zh='斯卡布罗集市',
   artist='Wikimedia Commons user Makemi', source_url=ii['descriptionurl'], download_url=ii['url'], license=em['LicenseShortName']['value'], license_url=em['LicenseUrl']['value'],
   license_read_from='Commons API imageinfo extmetadata (LicenseShortName, LicenseUrl, Artist)', gender_meta=None, composition_status='traditional English ballad (offshoot of Child 2, The Elfin Knight), public domain',
   attribution=f'"Scarborough Fair" performed and uploaded by Wikimedia Commons user Makemi ({ii["descriptionurl"]}), recording licensed {em["LicenseShortName"]["value"]} ({em["LicenseUrl"]["value"]}) by the uploader (Artist field: "traditional/ User:Makemi"); composition: traditional English ballad, public domain'))
json.dump(d, open(p,'w'), indent=1, ensure_ascii=False)
subprocess.Popen(f'cd /content/duet && nohup {sys.executable} /content/duet/scripts/c1_stage.py screen > /content/duet/logs/c1_screen3.log 2>&1 &', shell=True); print('screen3 launched', ii['url'])
