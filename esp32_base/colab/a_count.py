import json, os
R = '/content/drive/MyDrive/duet_colab_run'
p = R + '/pop909/index.json'
n = len(json.load(open(p))['songs']) if os.path.isfile(p) else 0
e = os.path.isfile(R + '/pop909/experiment.md')
st = {w: json.load(open(R + '/status/night/%s.json' % w)) for w in ('a_pop909', 'a_train')}
print('COUNT', n, 'EXP', e, st['a_pop909']['state'], st['a_train']['state'], st['a_pop909']['note'], '|', st['a_train']['note'])
