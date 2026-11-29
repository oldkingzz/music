import subprocess, os
r = subprocess.run('cd /content/duet/seed-vc && /content/duet/svenv/bin/python ' + os.environ['C2_CMD'], shell=True, capture_output=True, text=True); print(r.stdout[-5000:], r.stderr[-1500:])
