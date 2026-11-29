"""C2 batch 2 driver (system Python). One candidate at a time on the T4: stage A (Demucs, system Python) then
stage B (Seed-VC, svenv) -- never both at once. Re-reads /content/duet/batch/batch_candidates.json (uploaded from the
Mac every few minutes). Stops at 6 accepted songs, an exhausted list (no new entry for --idle-min), or --max-min.
Status: R/status/batch.json. usage: nohup python3 /content/duet/c2b_driver.py > /content/duet/logs/c2b_driver.log 2>&1 &
"""
import os, sys, json, time, subprocess, shutil, argparse
R = '/content/drive/MyDrive/duet_colab_run'
B = '/content/duet/batch'
ap = argparse.ArgumentParser()
ap.add_argument('--max-accepted', type=int, default=4, help='cap for C1 candidates; owner songs do not count')
ap.add_argument('--max-min', type=float, default=90)
ap.add_argument('--idle-min', type=float, default=20)
args = ap.parse_args()
T0 = time.time()
os.makedirs(B, exist_ok=True)


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


ST = {'stage': 'c2_batch2', 'started': now(), 'limits': {'max_accepted': args.max_accepted, 'max_minutes': args.max_min},
      'gates': {'song': 'vocal energy share >= 0.5, voiced ratio >= 0.75 on the 60 s screen chunk, language zh/en, file tags not contradicting the entry',
                'voice': 'within 50 cents >= 0.90, octave errors <= 2 %, all structural checks pass'},
      'entries': [], 'stop_reason': None}


def publish_status():
    ST['updated'] = now(); ST['elapsed_min'] = round((time.time() - T0) / 60, 1)
    ST['accepted_count'] = sum(1 for e in ST['entries'] if e['state'] == 'accepted' and e.get('origin') != 'user')
    ST['user_songs_done'] = sum(1 for e in ST['entries'] if e['state'] == 'accepted' and e.get('origin') == 'user')
    p = f'{B}/batch.json'
    json.dump(ST, open(p, 'w'), indent=1, ensure_ascii=False)
    try:
        os.makedirs(f'{R}/status', exist_ok=True)
        shutil.copyfile(p, f'{R}/status/.batch.json.tmp'); os.replace(f'{R}/status/.batch.json.tmp', f'{R}/status/batch.json')
    except Exception as e:
        print('status publish failed', e, flush=True)


def cands():
    try:
        d = json.load(open(f'{B}/batch_candidates.json'))
    except Exception:
        return [], False
    lst = d if isinstance(d, list) else (d.get('candidates') or d.get('songs') or [])
    final = isinstance(d, dict) and bool(d.get('final') or d.get('complete'))
    lst = [c for c in lst if c.get('id')]
    lst.sort(key=lambda c: (c.get('rank') if isinstance(c.get('rank'), (int, float)) else 999))
    return lst, final


AUDIO = ('.mp3', '.m4a', '.flac', '.wav', '.ogg', '.aac')
sys.path.insert(0, '/content/duet')
from c2b_sep import user_id


def user_files():
    try:
        return sorted(f for f in os.listdir(f'{R}/input_song') if f.lower().endswith(AUDIO) and not f.startswith('.'))
    except Exception:
        return []


def run(cmd, log, timeout):
    with open(log, 'a') as f:
        return subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode


last_new = time.time(); seen = set()
publish_status()
while True:
    done_ids = {e['id'] for e in ST['entries']}
    # owner songs first, whenever they appear
    users = [(user_id(f), f) for f in user_files()]
    users = [(i, f) for i, f in users if i not in done_ids and not os.path.exists(f'{R}/stems/{i}/DONE')]
    ST['input_song_seen'] = user_files()
    cand_cap = ST.get('accepted_count', 0) >= args.max_accepted
    timeup = (time.time() - T0) / 60 > args.max_min
    if users:
        cid, uf = users[0]; c = {'id': cid, 'title': os.path.splitext(uf)[0], 'artist': '(owner supplied)', 'rank': 0,
                                 'license': 'user-supplied, private use', 'origin': 'user'}
    else:
        if timeup:
            ST['stop_reason'] = f'{args.max_min} minutes passed'; break
        lst, final = cands()
        ids = [x['id'] for x in lst]
        if set(ids) - seen:
            last_new = time.time(); seen |= set(ids)
        todo = [x for x in lst if x['id'] not in done_ids]
        if cand_cap or not todo:
            exhausted = not todo and (final or (time.time() - last_new) / 60 > args.idle_min)
            if exhausted and not cand_cap:
                ST['stop_reason'] = 'candidate list exhausted' + (' (marked final)' if final else f' (no new entry for {args.idle_min} min)'); break
            ST['waiting'] = ('candidate cap reached; ' if cand_cap else '') + 'watching R/input_song/ for owner songs' + ('' if cand_cap else ' and the list')
            publish_status(); time.sleep(60); continue
        c = todo[0]; cid = c['id']; uf = None
    ST.pop('waiting', None)
    e = {'id': cid, 'title': c.get('title'), 'artist': c.get('artist'), 'language': c.get('language'), 'rank': c.get('rank'),
         'license': c.get('license'), 'origin': 'user' if uf else 'cc', 'state': 'running', 'started': now()}
    if uf:
        e['user_file'] = uf
    ST['entries'].append(e); publish_status()
    t = time.time()
    try:
        extra = f' --user-file "{uf}"' if uf else ''
        rc = run(f'python3 /content/duet/c2b_sep.py {cid}{extra}', f'/content/duet/logs/c2b_{cid}.log', 2400)
    except subprocess.TimeoutExpired:
        rc = 'timeout'
    try:
        res = json.load(open(f'{B}/res_{cid}.json'))
    except Exception:
        res = {'state': 'rejected', 'reason': f'stage A crashed (rc={rc}), see logs/c2b_{cid}.log'}
    e.update({k: res.get(k) for k in ('duration_s', 'file_tags', 'excerpt', 'excerpt_frames', 'key', 'bpm', 'language',
                                       'vocal_median_f0_hz', 'singer_gender_guess', 'demucs_full_seconds', 'seconds_stage_a', 'screen_warnings')})
    e['screen'] = {k: v for k, v in (res.get('screen') or {}).items() if k != 'f0'} or None
    if res.get('state') != 'stems_done':
        e.update(state='rejected', reason=res.get('reason'), seconds_total=round(time.time() - t, 1)); publish_status(); continue
    try:
        rc = run(f'cd /content/duet/seed-vc && /content/duet/svenv/bin/python /content/duet/c2b_vc.py {cid}',
                 f'/content/duet/logs/c2b_{cid}.log', 1200)
        vcr = json.load(open(f'{B}/vc_{cid}.json'))
    except Exception as ex:
        vcr = {'error': f'stage B failed: {ex!r}'}
    e['voices'] = vcr.get('voices')
    if 'error' in vcr:
        e.update(state='accepted', reason='stems shipped; voice conversion FAILED: ' + vcr['error'], original_voice_only=True)
        try:  # C3 waits for vocals_vc/<id>/DONE: say clearly that there is no converted voice
            d = f'{R}/vocals_vc/{cid}'; os.makedirs(d, exist_ok=True)
            json.dump({'schema': 1, 'song_id': cid, 'batch': 2, 'voices': [], 'original_voice_only': True, 'error': vcr['error']},
                      open(f'{d}/.vc.json.tmp', 'w'), indent=1); os.replace(f'{d}/.vc.json.tmp', f'{d}/vc.json')
            open(f'{d}/.DONE.tmp', 'w').write(now() + ' (no converted voice)\n'); os.replace(f'{d}/.DONE.tmp', f'{d}/DONE')
        except Exception as ex2:
            print('could not write fallback DONE', ex2, flush=True)
    else:
        shipped = [v['voice_id'] for v in vcr['voices'] if v['shipped']]
        e.update(state='accepted', original_voice_only=not shipped, voices_shipped=shipped,
                 reason=None if shipped else 'no converted voice passed the gates: original voice only')
    e['seconds_total'] = round(time.time() - t, 1)
    publish_status()
ST['finished'] = now(); publish_status()
print('DRIVER EXIT', ST['stop_reason'], flush=True)
