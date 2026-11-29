import subprocess
print(subprocess.run("date; ps aux --sort=-%cpu | head -6; cat /content/duet/testR/c3_status.json | head -c 600; ls -la /content/duet/testR/accompaniment/test_song/", shell=True, capture_output=True, text=True).stdout)
