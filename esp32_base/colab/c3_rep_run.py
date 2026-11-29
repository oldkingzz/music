import subprocess
r = subprocess.run(["python3", "/content/duet/c3/c3_report.py"], capture_output=True, text=True, timeout=110)
print(r.stdout[-6000:], r.stderr[-1500:])
