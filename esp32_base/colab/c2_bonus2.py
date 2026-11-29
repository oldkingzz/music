"""C2 bonus after the redo: (b) opposite-gender transposed version, (a) full-length conversions,
only for voices whose current reference sha1 matches vc.json; excerpt files and DONE are not touched.
usage: cd /content/duet/seed-vc && /content/duet/svenv/bin/python /content/duet/c2_bonus2.py song1 [song2 ...]"""
import sys, os, json
songs = sys.argv[1:]; sys.argv = ['c2_run.py']
sys.path.insert(0, '/content/duet')
import numpy as np, soundfile as sf
import c2_run as C, c2_vc_lib as L
R = C.R
man = {s['id']: s for s in json.load(open(f'{R}/stems/manifest.json'))['songs']}
refs = {r['id']: r for r in C.read_refs()}
L.load()
for song in songs:
    dst = f'{R}/vocals_vc/{song}'; loc = f'{C.LOCAL}/{song}'; os.makedirs(f'{loc}/full', exist_ok=True)
    if os.path.exists(f'{dst}/REJECTED'):
        continue
    vc = json.load(open(f'{dst}/vc.json'))
    singer = (man.get(song, {}).get('singer_gender_guess') or '').lower()
    ex, _ = L.load_mono(f'{R}/stems/{song}/excerpt/vocals.wav'); N = len(ex)
    vc.setdefault('transposed', [])
    for v in vc['voices']:
        r = refs[v['voice_id']]
        if C.sha1(r['_path']) != v['ref_sha1']:
            C.status(f'{song}/{v["voice_id"]}: ref changed since excerpt conversion, bonus skipped'); continue
        g = (r.get('gender_guess') or '').lower()
        k = int(round(12 * np.log2(v['ref_median_f0_hz'] / vc['source_median_f0_hz'])))
        if singer and g and g != singer and k not in (0, 12, -12) and not any(t['voice_id'] == v['voice_id'] for t in vc['transposed']):
            ref, _ = L.load_mono(r['_path'])
            out, m = L.process_one(ex, ref, N, k, C.args.steps, C.args.cfg, gate=True)
            f0m = L.f0_compare(ex, out, k); name = f"{v['voice_id']}__st{k}.wav"
            sf.write(f'{loc}/{name}', out, L.SR, subtype='PCM_16'); C.publish(f'{loc}/{name}', f'{dst}/{name}')
            vc['transposed'].append({'voice_id': v['voice_id'], 'file': name, 'semitones': k, 'ref_sha1': v['ref_sha1'],
                'why': 'nearest semitone to 12*log2(ref median F0 / source median F0); NOT the original key: needs a backing transposed by the same k',
                'f0_median_abs_cents': f0m.get('f0_median_abs_cents'), 'f0_within_50c_ratio': f0m.get('f0_within_50c_ratio'),
                'rms_diff_db': m['rms_diff_db'], 'f0_detail': f0m, 'checks': m, 'checks_pass': L.evaluate_checks(m, f0m, N, len(out))})
            C.write_json(vc, f'{loc}/vc.json', f'{dst}/vc.json'); C.status(f'{song}/{name}: transposed k={k} w50={f0m.get("f0_within_50c_ratio")}')
    full_src = f'{R}/stems/{song}/vocals.wav'
    src, _ = L.load_mono(full_src); NF = sf.info(full_src).frames
    vc.setdefault('full', [])
    for v in vc['voices']:
        if any(b['voice_id'] == v['voice_id'] and b.get('ref_sha1') == v['ref_sha1'] for b in vc['full']):
            continue
        r = refs[v['voice_id']]
        if C.sha1(r['_path']) != v['ref_sha1']:
            continue
        ref, _ = L.load_mono(r['_path'])
        out, m = L.process_one(src, ref, NF, v['octave_shift'], C.args.steps, C.args.cfg, gate=True)
        f0m = L.f0_compare(src, out, v['octave_shift']); name = f"full/{v['voice_id']}.wav"
        sf.write(f'{loc}/{name}', out, L.SR, subtype='PCM_16'); C.publish(f'{loc}/{name}', f'{dst}/{name}')
        vc['full'] = [b for b in vc['full'] if b['voice_id'] != v['voice_id']] + [{
            'voice_id': v['voice_id'], 'file': name, 'frames': int(NF), 'source': f'stems/{song}/vocals.wav', 'ref_sha1': v['ref_sha1'],
            'octave_shift': v['octave_shift'], 'offset_ms_corrected': m['offset_ms_corrected'],
            'f0_median_abs_cents': f0m.get('f0_median_abs_cents'), 'f0_within_50c_ratio': f0m.get('f0_within_50c_ratio'),
            'rms_diff_db': m['rms_diff_db'], 'seconds_to_convert': m['seconds_to_convert'], 'f0_detail': f0m, 'checks': m,
            'checks_pass': L.evaluate_checks(m, f0m, NF, len(out))}]
        C.write_json(vc, f'{loc}/vc.json', f'{dst}/vc.json')
        C.status(f'{song}/{name}: full {m["seconds_to_convert"]}s w50={f0m.get("f0_within_50c_ratio")} rms={m["rms_diff_db"]} peak={m["peak_dbfs"]}')
C.status('bonus2 exit')
