import json, os, subprocess
R = '/content/drive/MyDrive/duet_colab_run/pop909'
print(open(R + '/experiment.md').read())
d = json.load(open(R + '/index.json'))
for s in d['songs'][:25]:
    print(s['pop909_id'], s['title'], s['artist'], s['seconds'], round(s['bytes'] / 1e6, 1), s['hmm_vs_annotation_excerpt']['same_root'], s['split'])
print('failed', d['skipped_or_failed'])
print(subprocess.run('du -sh ' + R + '/library; ls ' + R + '/library/pop909_501/preview; grep -c epoch /content/duet/pop909/driver.log; grep -E "epoch|FAILED|Traceback" /content/duet/pop909/driver.log | tail -5; ps -eo pid,ni,pcpu,rss,etime,cmd | grep -E "a_driver|c3_" | grep -v grep | cut -c1-120', shell=True, capture_output=True, text=True).stdout)
