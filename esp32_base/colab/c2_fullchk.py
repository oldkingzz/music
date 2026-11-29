import json
R='/content/drive/MyDrive/duet_colab_run'
for s in ['frost_dreamers','makemi_scarborough_fair']:
    vc=json.load(open(f'{R}/vocals_vc/{s}/vc.json'))
    for b in vc.get('full',[])+vc.get('transposed',[]):
        print(s, b['file'], b.get('ref_sha1','')[:8], 'rms', b['rms_diff_db'], 'peak', b['checks']['peak_dbfs'], 'w50', b['f0_within_50c_ratio'], 'fails', (b.get('checks_pass') or {}).get('failed'))
