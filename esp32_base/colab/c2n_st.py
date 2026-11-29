import json, os, time, subprocess
N='/content/drive/MyDrive/duet_colab_run/status/night'
try:
    hb=json.load(open(f'{N}/c2_duet2.json')); print('HB', round(time.time()-hb['heartbeat']), 's ago', hb)
except Exception as e: print('no hb', e)
for fn in sorted(os.listdir(f'{N}/c2_items')) if os.path.isdir(f'{N}/c2_items') else []:
    r=json.load(open(f'{N}/c2_items/{fn}')); sc=r.get('screen') or {}
    vs=' '.join(f"{v['voice_id']}:k{v['octave_shift']},w{v['within_50c']},o{v['octave_errors']},seg{v['segment_offsets_ms']},{'OK' if v['shipped'] else 'FAIL'+str(v['gate_failures'])}" for v in (r.get('voices') or []))
    print(r['id'], r.get('state'), r.get('screen_class'), 'share', sc.get('vocal_energy_share'), 'voiced', sc.get('voiced_frame_ratio'), (r.get('reason') or '')[:110], vs, 't', r.get('seconds_total') or r.get('seconds'))
print(subprocess.run('grep -h -E "Traceback|Error" /content/duet/logs/c2n_driver.log | tail -3', shell=True, capture_output=True, text=True, errors='replace').stdout)
