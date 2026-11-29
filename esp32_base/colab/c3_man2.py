import json, os
R = "/content/drive/MyDrive/duet_colab_run"
m = json.load(open(f"{R}/stems/manifest.json"))
print([(s["id"], s.get("batch"), s.get("origin"), s.get("language"), s.get("unaccompanied"), os.path.exists(f"{R}/stems/{s['id']}/DONE"), os.path.exists(f"{R}/vocals_vc/{s['id']}/DONE")) for s in m["songs"]])
print(os.listdir(f"{R}/input_song"))
