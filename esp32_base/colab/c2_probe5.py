import subprocess
r = subprocess.run('head -20 /content/duet/logs/setup_env.log; ls -la /content/duet/svenv/bin | head; /content/duet/svenv/bin/python -V; env | grep -i uv', shell=True, capture_output=True, text=True); print(r.stdout, r.stderr[-1000:])
