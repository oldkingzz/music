import json, time
h = json.load(open("/content/drive/MyDrive/duet_colab_run/status/night/c3.json")); print("age s", int(time.time() - h["heartbeat"]), h)
