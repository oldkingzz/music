import subprocess, json
print(subprocess.run("grep -v '^  ' /content/duet/c3/logs/night.log | tail -12 | cut -c1-500; cat /content/drive/MyDrive/duet_colab_run/status/night/c3.json; echo; ls /content/drive/MyDrive/duet_colab_run/library/ 2>/dev/null", shell=True, capture_output=True, text=True).stdout)
