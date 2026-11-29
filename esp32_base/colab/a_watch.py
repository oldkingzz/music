import json, subprocess
R = '/content/drive/MyDrive/duet_colab_run'
log = open('/content/duet/pop909/driver.log').read().split('==== restart')[-1]
r = log.count(' rendered '); e = log.count(' epoch ')
print('SINCE_RESTART renders', r, 'epochs', e, 'errors', log.count('Traceback'))
print('\n'.join(l for l in log.split('\n') if 'resuming' in l or 'epoch' in l or 'rendered' in l or 'FAILED' in l)[-900:])
for w in ('a_pop909', 'a_train'):
    print(w, open(R + '/status/night/' + w + '.json').read().replace('\n', ''))
