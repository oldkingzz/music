import json, subprocess, sys
p='/content/duet/scripts/c1_candidates.json'; d=json.load(open(p))
d['ref_desc']={
 'voice_a': dict(description_zh='温暖的女声，中低音区，无伴奏民歌演唱（Kazuko Toelken 唱《Shenandoah》）',
                 description_en='Warm female voice, lower-middle range, unaccompanied folk singing (Kazuko Toelken, "Shenandoah")'),
 'voice_b': dict(description_zh='低沉的男声，英格兰传统民歌歌手（Steve Gardham 唱《Harvest Home》）',
                 description_en='Low male voice, English traditional singer (Steve Gardham, "Harvest Home")')}
json.dump(d, open(p,'w'), indent=1, ensure_ascii=False)
cmd=f'{sys.executable} /content/duet/scripts/c1_stage.py'
subprocess.Popen(f'cd /content/duet && nohup sh -c "{cmd} refs toelken_shenandoah gardham_harvest_home && {cmd} refs_publish voice_a=toelken_shenandoah voice_b=gardham_harvest_home" > /content/duet/logs/c1_refs3.log 2>&1 &', shell=True); print('launched')
