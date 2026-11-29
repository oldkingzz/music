import subprocess, json
print(subprocess.run("grep -E '^[0-9]{2}:' /content/duet/c3/logs/night.log | cut -c1-500", shell=True, capture_output=True, text=True).stdout)
h = json.load(open("/content/drive/MyDrive/duet_colab_run/status/night/c3.json")); print("HB", h)
