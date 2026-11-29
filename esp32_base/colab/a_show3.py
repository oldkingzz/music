import json, subprocess
R = '/content/drive/MyDrive/duet_colab_run'
e = json.load(open(R + '/pop909/experiment.json'))
for r in e['results']:
    print(r['model'][:60], r['per_beat']['same_root'], r['per_beat']['same_root_and_quality'], r['clash_mean'], r['chord_changes_per_bar'])
print(e['sequence_model'].get('note'))
print(subprocess.run("ps -eo pid,ni,pcpu,etime,cmd | grep -E 'a_driver|c3_' | grep -v grep | cut -c1-120; ls " + R + "/pop909/models; tail -3 /content/duet/pop909/driver.log; cat " + R + "/status/night/a_pop909.json", shell=True, capture_output=True, text=True).stdout)
