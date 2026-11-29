import json, subprocess
print(subprocess.run("cd /content/duet/c3 && python3 c3_publish_scripts.py; grep -v '^  ' /content/duet/c3/logs/c3_run.log | tail -3 | cut -c1-200", shell=True, capture_output=True, text=True).stdout)
d = json.load(open("/content/duet/c3/status.json")); print(d.get("doing"), d.get("finished"), d.get("time"))
