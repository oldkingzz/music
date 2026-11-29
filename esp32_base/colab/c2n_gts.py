import json, urllib.request, urllib.parse
R='/content/drive/MyDrive/duet_colab_run'
c=[x for x in json.load(open(f'{R}/candidates/batch_candidates.json')) if x['id']=='gts_juhuatai'][0]
print(json.dumps(c, ensure_ascii=False)[:1500])
u=c['audio_url']; path=urllib.parse.unquote(u.split('/resolve/main/')[1]); folder='/'.join(path.split('/')[:-1])
print('folder', folder)
api='https://huggingface.co/api/datasets/GTSinger/GTSinger/tree/main/'+urllib.parse.quote(folder)
for e in json.load(urllib.request.urlopen(api, timeout=30))[:60]: print(e['type'], e['path'].split('/')[-1], e.get('size'))
parent='/'.join(folder.split('/')[:-1]); print('parent', parent)
for e in json.load(urllib.request.urlopen('https://huggingface.co/api/datasets/GTSinger/GTSinger/tree/main/'+urllib.parse.quote(parent), timeout=30))[:30]: print(' ', e['type'], e['path'].split('/')[-1])
