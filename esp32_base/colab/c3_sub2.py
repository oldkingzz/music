import subprocess
r = subprocess.run(["python3", "/content/duet/c3/c3_drift.py"], capture_output=True, text=True, timeout=110)
print(r.stdout[-3000:], r.stderr[-800:])
