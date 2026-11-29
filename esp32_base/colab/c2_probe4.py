import subprocess
r = subprocess.run('cd /content/duet/seed-vc && sed -n 140,430p inference.py; tail -5 /content/duet/logs/setup_env.log', shell=True, capture_output=True, text=True); print(r.stdout, r.stderr[-1000:])
