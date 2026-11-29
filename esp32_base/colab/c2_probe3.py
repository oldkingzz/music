import subprocess
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True); print('$', c); print(r.stdout[-8000:], r.stderr[-2000:])
sh('cd /content/duet/seed-vc && grep -rhn "^import\\|^from" inference.py modules/commons.py hf_utils.py | sort -u | head -60')
sh('cd /content/duet/seed-vc && sed -n 1,140p inference.py')
