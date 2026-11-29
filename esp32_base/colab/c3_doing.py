import json; d = json.load(open("/content/duet/c3/status.json")); print(d.get("doing"), d.get("time"))
