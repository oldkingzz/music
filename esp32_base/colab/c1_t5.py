import subprocess, sys, json
r=subprocess.run(f'cd /content/duet && {sys.executable} /content/duet/scripts/c1_stage.py refs_publish voice_a=toelken_shenandoah voice_b=gardham_harvest_home',shell=True,capture_output=True,text=True); print(r.stdout[-300:], r.stderr[-500:])
print([ (x['id'],x['gender_guess'],x['gender_basis']) for x in json.load(open('/content/drive/MyDrive/duet_colab_run/refs/refs.json'))])
