import os
R = '/content/drive/MyDrive/duet_colab_run/pop909'
for f in ('hmm_scores.md', 'experiment.md'):
    p = R + '/' + f
    print(open(p).read() if os.path.isfile(p) else f + ' not yet')
