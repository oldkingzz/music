import json, os, subprocess
R = '/content/drive/MyDrive/duet_colab_run'
for w in ('a_pop909', 'a_train'):
    p = R + '/status/night/' + w + '.json'
    print(w, open(p).read().replace('\n', ' ') if os.path.isfile(p) else 'none')
print(subprocess.run('tail -5 /content/duet/pop909/driver.log; ps -eo pid,ni,pcpu,rss,etime,cmd | grep -E "a_driver|c3_" | grep -v grep | cut -c1-150; ls /content/drive/MyDrive/duet_colab_run/pop909 2>/dev/null',
                     shell=True, capture_output=True, text=True).stdout)
