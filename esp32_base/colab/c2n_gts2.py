import json, urllib.request, urllib.parse, re
base='https://huggingface.co/datasets/GTSinger/GTSinger/resolve/main/'+urllib.parse.quote('Chinese/ZH-Alto-1/Vibrato/菊花台/Control_Group')+'/'
for n in ['0000','0001']:
    j=json.load(urllib.request.urlopen(base+n+'.json', timeout=30))
    print(n, type(j), (list(j.keys()) if isinstance(j,dict) else (len(j), list(j[0].keys()) if j and isinstance(j[0],dict) else j[:2])))
    print(json.dumps(j, ensure_ascii=False)[:700])
    x=urllib.request.urlopen(base+n+'.musicxml', timeout=30).read().decode('utf-8','replace')
    print(re.findall(r'<measure[^>]*>', x)[:4], re.findall(r'<(?:sound|per-minute|beat-unit|offset|work-title|movement-title)[^>]*>[^<]*', x)[:8])
