import json, glob, os
for p in sorted(glob.glob('/content/duet/status/*.json')):
    d=json.load(open(p)); print(os.path.basename(p), d.get('state'), d.get('current',''), d.get('error','')[:200])
