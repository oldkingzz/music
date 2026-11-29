import json, subprocess
s=json.load(open('/content/duet/c2_status.json')); print('\n'.join(e[:400] for e in s['events'][-6:]))
print(subprocess.run('grep -E "Error|Traceback" /content/duet/logs/c2_redo.log | tail -5', shell=True, capture_output=True, text=True, errors='replace').stdout)
