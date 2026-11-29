import json, subprocess
try:
    s = json.load(open('/content/duet/batch/batch.json'))
    print('elapsed', s.get('elapsed_min'), 'accepted', s.get('accepted_count'), 'user', s.get('user_songs_done'), 'waiting', s.get('waiting'), 'stop', s.get('stop_reason'), 'input_song', s.get('input_song_seen'))
    for e in s['entries']:
        sc = e.get('screen') or {}
        vs = ' '.join(f"{v['voice_id']}:k{v['octave_shift']},w{v['f0_within_50c_ratio']},o{v['octave_error_ratio']},{'OK' if v['shipped'] else 'FAIL'+str(v['gate_failures'])}" for v in (e.get('voices') or []))
        print(' ', e['id'], e['state'], 'share', sc.get('vocal_energy_share'), 'voiced', sc.get('voiced_frame_ratio'), 'reason', (e.get('reason') or '')[:150], vs, 't', e.get('seconds_total'))
except Exception as ex:
    print('no status', ex)
print(subprocess.run('grep -h -E "Traceback|Error" /content/duet/logs/c2b_driver.log | tail -2', shell=True, capture_output=True, text=True, errors='replace').stdout)
