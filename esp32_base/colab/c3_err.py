import json, subprocess
print(json.load(open("/content/drive/MyDrive/duet_colab_run/status/export.json")).get("error"))
print(subprocess.run("grep -B2 -A12 FAILED /content/duet/c3/logs/c3_run.log | tail -22", shell=True, capture_output=True, text=True).stdout)
