import subprocess, json; print(subprocess.run('tail -c 300 /content/duet/logs/c1_screen3.log',shell=True,capture_output=True).stdout.decode('utf-8','replace'))
for r in json.load(open('/content/duet/screen.json'))[9:]:
    print(r['id'], r.get('duration_s'), r.get('vocal_energy_share'), r.get('vocal_active_ratio'), r.get('drums_energy_share'), (r.get('f0') or {}).get('voiced_frame_ratio'), (r.get('f0') or {}).get('median_f0_hz'), (r.get('f0') or {}).get('steady_frame_ratio'), r.get('error','')[:300])
