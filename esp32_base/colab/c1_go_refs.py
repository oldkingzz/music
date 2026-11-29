import subprocess, sys, json
subprocess.Popen(f'cd /content/duet && nohup {sys.executable} /content/duet/scripts/c1_stage.py refs > /content/duet/logs/c1_refs.log 2>&1 &', shell=True)
for r in json.load(open('/content/duet/screen.json')):
    print(r['id'], r.get('vocal_energy_share'), r.get('vocal_active_ratio'), r.get('drums_energy_share'), (r.get('f0') or {}).get('voiced_frame_ratio'), (r.get('f0') or {}).get('median_f0_hz'), r.get('error','')[:80])
