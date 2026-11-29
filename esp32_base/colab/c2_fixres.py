import subprocess, json
r = subprocess.run('UV_SYSTEM_PYTHON=false uv pip install --python /content/duet/svenv/bin/python "setuptools<81" 2>&1 | tail -2; /content/duet/svenv/bin/python -c "from resemblyzer import VoiceEncoder; VoiceEncoder(device=\'cpu\'); print(\'RES_OK\')" 2>&1 | tail -2; grep "^load_s" /content/duet/logs/selftest.log', shell=True, capture_output=True, text=True); print(r.stdout[-3000:], r.stderr[-500:])
d = json.load(open('/content/duet/selftest.json'))['s1p1.wav']
print({k: d[k] for k in ['seconds_to_convert','raw_length_diff_ms','offset_ms_corrected','rms_diff_db','peak_dbfs','octave_shift','src_median_f0','ref_median_f0']}, d['f0'], d['speaker_similarity']['campplus'])
