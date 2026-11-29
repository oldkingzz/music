import json, os, subprocess
st = json.load(open("/content/duet/c3/state.json")); st["errors"] = {}; st["exported_sig_b2"] = "{}"
json.dump(st, open("/content/duet/c3/state.json", "w"))
ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
if any(l.startswith("python3 c3_run.py") for l in ps.splitlines()):
    print("already running")
else:
    subprocess.Popen("cd /content/duet/c3 && nohup python3 c3_run.py --R /content/drive/MyDrive/duet_colab_run --b2 --minutes 110 >> /content/duet/c3/logs/c3_run.log 2>&1 &", shell=True)
    print("started b2 poller, rev", st["revision"])
subprocess.run("cd /content/duet/c3 && python3 c3_publish_scripts.py", shell=True, capture_output=True)
