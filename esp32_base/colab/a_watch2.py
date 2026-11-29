log = open('/content/duet/pop909/driver2.log').read().split('==== start')[-1]
g = [l for l in log.split('\n') if ' gru ' in l]
print('GRUCOUNT', len(g), 'held', sum(1 for l in g if 'held-out' in l), 'ERR', log.count('Traceback') + log.count('FAILED'))
print('\n'.join(l for l in log.split('\n') if 'guard' in l or ' gru ' in l or 'FAILED' in l or 'rendered' in l)[-1500:])
print(open('/content/drive/MyDrive/duet_colab_run/status/night/a_gru_render.json').read().replace('\n', ''))
