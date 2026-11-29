import subprocess, sys
r = subprocess.run(["python3", "/content/duet/c3/c3_g.py"], capture_output=True, text=True, timeout=110)
print(r.stdout[-5000:], r.stderr[-1500:])
