import subprocess, json
r = subprocess.run('R=/content/drive/MyDrive/duet_colab_run; tail -5 /content/duet/logs/c2_run.log | cut -c1-300; ls $R/stems $R/refs $R/stems/* 2>&1 | head -30; ls $R/vocals_vc/* 2>&1 | head', shell=True, capture_output=True, text=True, errors='replace'); print(r.stdout[-4000:], r.stderr[-500:])
try:
    s = json.load(open('/content/duet/c2_status.json')); print(s.get('waiting'), s['events'][-4:])
except Exception as e: print(e)
