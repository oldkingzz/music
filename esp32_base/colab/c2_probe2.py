import subprocess
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True); print('$', c); print(r.stdout[-6000:], r.stderr[-2000:])
sh('cd /content/duet/seed-vc && cat requirements.txt && grep -n -i -A3 "inference.py\\|f0-condition\\|auto-f0\\|semi-tone\\|diffusion-steps\\|44k\\|svc" README.md | head -120')
sh('cd /content/duet/seed-vc && ls examples examples/* | head -40; grep -n "add_argument" inference.py')
