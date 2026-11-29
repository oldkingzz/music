import subprocess, json, os
print(subprocess.run("grep -E '^[0-9]{2}:' /content/duet/c3/logs/night.log | grep -v 'c3_night start' | tail -40 | cut -c1-260; grep -E 'Error|error' /content/duet/c3/logs/night.log | sort | uniq -c | sort -rn | head -12", shell=True, capture_output=True, text=True).stdout)
R = "/content/drive/MyDrive/duet_colab_run"
for sid in ("hamel_danny_boy", "heinrich_redeemer", "frost_dreamers"):
    p = f"{R}/accompaniment/{sid}/full/analysis.json"
    an = json.load(open(p)); print(sid, an.get("created"), an.get("song_id"), an.get("unaccompanied"), os.path.getmtime(p), sorted(os.listdir(f"{R}/accompaniment/{sid}/full")))
