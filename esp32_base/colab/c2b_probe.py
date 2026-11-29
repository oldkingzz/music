import subprocess, shutil, os, json
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, errors='replace'); print('$', c); print(r.stdout[-2500:], r.stderr[-800:])
R='/content/drive/MyDrive/duet_colab_run'
du = shutil.disk_usage('/content/drive'); print('drive total/used/free GB', [round(x/1e9,1) for x in du])
du2 = shutil.disk_usage('/content'); print('vm disk free GB', round(du2.free/1e9,1))
sh('ps aux | grep -v grep | grep -E "python|demucs" | cut -c1-200 | tail -5; nvidia-smi --query-gpu=memory.used --format=csv,noheader')
sh('python3 -c "import demucs; print(demucs.__version__)"; python3 -V; ls /content/duet/svenv/bin/python /content/duet/seed-vc | head -3')
sh(f'ls {R} {R}/stems {R}/scripts {R}/vocals_vc; ls {R}/stems/mcguinn_auld_lang_syne 2>&1 | head')
m=json.load(open(f'{R}/stems/manifest.json')); print([s['id'] for s in m['songs']], [r['id'] for r in m['refs']], list(m.keys()))
print(json.dumps(m['songs'][0], ensure_ascii=False)[:2500])
