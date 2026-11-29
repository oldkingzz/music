import json, os, subprocess, sys
R = '/content/drive/MyDrive/duet_colab_run/pop909'
g = json.load(open(R + '/gru_guard.json'))
for k, v in g['table'].items(): print(k, v)
code = ("import sys; sys.path.insert(0, '/content/duet/pop909/code')\nfrom duet_host import product_bundle\n"
        "for i in ('pop909_501','pop909_063','pop909_074','pop909_224','pop909_473','pop909_704'):\n"
        "    b, e, w = product_bundle.validate('%s/library/' + i)\n"
        "    tb = b['songs'][0]['timebases']\n"
        "    print(i, 'errors', e, [(t['id'], [a['id'] for a in t['accompaniments']]) for t in tb], sorted(os.listdir('%s/library/' + i + '/preview')))\n") % (R, R)
print(subprocess.run([sys.executable, '-c', 'import os\n' + code], capture_output=True, text=True).stdout[-2500:])
d = json.load(open(R + '/index.json'))
e = next(x for x in d['songs'] if x['pop909_id'] == '501')
print(e['gru_split'], e['previews'], json.dumps(e['gru_numbers'])[:600])
