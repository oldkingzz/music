import json, os
R='/content/drive/MyDrive/duet_colab_run'
print(os.listdir(f'{R}/candidates'))
d=json.load(open(f'{R}/candidates/batch_candidates.json')); l=d if isinstance(d,list) else d.get('candidates')
print(type(d), len(l))
for c in l: print(c.get('rank'), c['id'], c.get('language'), c.get('license'), (c.get('audio_url') or '')[:100], {k:v for k,v in c.items() if k in ('style','dataset','phrase','notes')})
if os.path.exists(f'{R}/candidates/batch_datasets.json'): print(open(f'{R}/candidates/batch_datasets.json').read()[:3000])
for s in ['woodward_let_me_down','makemi_scarborough_fair','frost_dreamers']:
    vc=json.load(open(f'{R}/vocals_vc/{s}/vc.json'))
    for v in vc.get('voices',[])+vc.get('rejected_voices',[]):
        print(s, v['voice_id'], 'segs', v['checks'].get('segment_offsets_ms_after_fix'), 'off', v['offset_ms_corrected'])
    for b in vc.get('full',[]): print(s, 'full', b['voice_id'], b['checks'].get('segment_offsets_ms_after_fix'), b['offset_ms_corrected'])
s=json.load(open('/content/duet/batch/batch.json')); print('batch', s.get('stop_reason'), [(e['id'], e['state']) for e in s['entries']])
