import subprocess, json, os, hashlib, glob, time
subprocess.run('pkill -f c2_run.py', shell=True); time.sleep(2)
print('runner alive:', subprocess.run('pgrep -f c2_run.py', shell=True, capture_output=True, text=True).stdout.strip())
R='/content/drive/MyDrive/duet_colab_run'
def sha(p): return hashlib.sha1(open(p,'rb').read()).hexdigest()
for p in sorted(glob.glob(f'{R}/refs/*.wav')) + glob.glob(f'{R}/logs/voice_b_REJECTED*'):
    print(p, sha(p)[:12], time.strftime('%H:%M:%S', time.gmtime(os.path.getmtime(p))))
print(json.dumps(json.load(open(f'{R}/refs/refs.json')), indent=0)[:1500])
for d in sorted(os.listdir(f'{R}/vocals_vc')):
    print('==', d, sorted(os.listdir(f'{R}/vocals_vc/{d}')))
    for f in sorted(os.listdir(f'{R}/vocals_vc/{d}')):
        p=f'{R}/vocals_vc/{d}/{f}'
        if os.path.isfile(p): print('  ', f, time.strftime('%H:%M:%S', time.gmtime(os.path.getmtime(p))))
print(open('/content/duet/logs/c2_run.log', errors='replace').read()[-200:] if False else '')
s=json.load(open('/content/duet/c2_status.json')); print('\n'.join(s['events'][-8:]))
