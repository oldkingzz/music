"""C2 NIGHT driver (system Python). Detached, resumable, safe to start twice (pid lock on the VM + per-item locks on Drive).
Order: owner files in R/input_song/ -> candidates of R/candidates/batch_candidates.json in rank order -> full-length versions
of every song that passed -> idle, polling for new owner files / candidates.
One GPU job at a time: stage A (Demucs, system Python) or stage B (Seed-VC, svenv), as subprocesses run one after another.
Item results: R/status/night/c2_items/<id>.json (and <id>__full.json). Heartbeat: R/status/night/c2_<worker>.json.
usage: nohup python3 /content/duet/c2n_driver.py --worker duet2 > /content/duet/logs/c2n_driver.log 2>&1 &
"""
import os, sys, json, time, subprocess, shutil, argparse, threading, socket
R = '/content/drive/MyDrive/duet_colab_run'
NIGHT = f'{R}/status/night'
ITEMS = f'{NIGHT}/c2_items'
B = '/content/duet/night'
ap = argparse.ArgumentParser()
ap.add_argument('--worker', default='duet2')
ap.add_argument('--poll-s', type=int, default=120)
args = ap.parse_args()
os.makedirs(B, exist_ok=True); os.makedirs(ITEMS, exist_ok=True)
sys.path.insert(0, '/content/duet')

# one driver per VM
PID = f'{B}/driver.pid'
if os.path.exists(PID):
    try:
        old = int(open(PID).read().strip()); os.kill(old, 0)
        print('driver already running as', old); sys.exit(0)
    except (ValueError, ProcessLookupError, PermissionError):
        pass
open(PID, 'w').write(str(os.getpid()))

HB = {'state': 'running', 'done': 0, 'queued': 0, 'failed': 0, 'note': 'starting'}
LOCK = threading.Lock()


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def wjson(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = os.path.join(os.path.dirname(path), '.tmp_' + os.path.basename(path))
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def beat(**kw):
    with LOCK:
        HB.update(kw); HB['note'] = str(HB.get('note', ''))[:80]; HB['heartbeat'] = int(time.time()); HB['worker'] = f'c2_{args.worker}'
        try:
            wjson(dict(HB), f'{NIGHT}/c2_{args.worker}.json')
        except Exception as e:
            print('heartbeat failed', e, flush=True)


def hb_thread():
    while True:
        time.sleep(60); beat()


threading.Thread(target=hb_thread, daemon=True).start()

AUDIO = ('.mp3', '.m4a', '.flac', '.wav', '.ogg', '.aac')
from c2b_sep import user_id  # C1 convention for owner ids


def item(i):
    p = f'{ITEMS}/{i}.json'
    try:
        return json.load(open(p))
    except Exception:
        return None


def save_item(i, d):
    d['updated'] = now(); d['worker'] = args.worker
    wjson(d, f'{ITEMS}/{i}.json')


def take_lock(i):
    """Drive lock per item: write ours, wait past Drive's sync delay, lowest worker name wins a tie."""
    d = f'{R}/candidates/{i}'; os.makedirs(d, exist_ok=True)
    mine = f'{d}/LOCK_{args.worker}'
    others = [f for f in os.listdir(d) if f.startswith('LOCK_') and f != f'LOCK_{args.worker}']
    for f in others:
        try:
            t = json.load(open(f'{d}/{f}')).get('t', 0)
        except Exception:
            t = time.time()
        if time.time() - t < 3 * 3600:
            return False
    wjson({'t': time.time(), 'worker': args.worker, 'host': socket.gethostname()}, mine)
    if args.worker != 'duet2':
        time.sleep(40)  # a second worker waits past Drive's sync delay before trusting its lock
    others = [f for f in os.listdir(d) if f.startswith('LOCK_') and f != f'LOCK_{args.worker}']
    return not any(f[5:] < args.worker for f in others)


def release_lock(i):
    p = f'{R}/candidates/{i}/LOCK_{args.worker}'
    if os.path.exists(p):
        os.replace(p, p + '.released')


def run(cmd, log, timeout):
    with open(log, 'a') as f:
        f.write(f'\n=== {now()} {cmd}\n'); f.flush()
        try:
            return subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return 'timeout'


def cands():
    try:
        d = json.load(open(f'{R}/candidates/batch_candidates.json'))
    except Exception:
        return []
    lst = d if isinstance(d, list) else (d.get('candidates') or d.get('songs') or [])
    lst = [c for c in lst if c.get('id')]
    lst.sort(key=lambda c: (c.get('rank') if isinstance(c.get('rank'), (int, float)) else 999))
    return lst


def user_files():
    try:
        return sorted(f for f in os.listdir(f'{R}/input_song') if f.lower().endswith(AUDIO) and not f.startswith('.'))
    except Exception:
        return []


def vcj(i, full=False):
    try:
        return json.load(open(f'{R}/vocals_vc/{i}/{"vc_full.json" if full else "vc.json"}'))
    except Exception:
        return None


def summarize_vc(v):
    out = []
    for e in (v or {}).get('voices', []) + (v or {}).get('rejected_voices', []):
        out.append({'voice_id': e['voice_id'], 'shipped': e.get('shipped', True), 'octave_shift': e['octave_shift'],
                    'within_50c': e['f0_within_50c_ratio'], 'median_abs_cents': e['f0_median_abs_cents'],
                    'octave_errors': e['f0_detail'].get('octave_error_ratio'), 'rms_diff_db': e['rms_diff_db'],
                    'peak_dbfs': e['checks'].get('peak_dbfs'), 'segment_offsets_ms': e['checks'].get('segment_offsets_ms_after_fix'),
                    'warp': {k: (e['checks'].get('drift_fix') or {}).get(k) for k in ('applied', 'delay_curve_ms', 'windows_used')} if e['checks'].get('drift_fix') else None,
                    'sim_converted_vs_ref': e['speaker_similarity']['converted_vs_ref'], 'sim_source_vs_ref': e['speaker_similarity']['source_vs_ref'],
                    'seconds_to_convert': e['seconds_to_convert'], 'gate_failures': e.get('gate_failures', [])})
    return out


def stage_b(i, full=False):
    t = time.time()
    rc = run(f'cd /content/duet/seed-vc && /content/duet/svenv/bin/python /content/duet/c2n_vc.py {i}{" --full" if full else ""}',
             f'/content/duet/logs/c2n_{i}.log', 3600 if full else 1500)
    v = vcj(i, full)
    ok = v is not None and os.path.exists(f'{R}/vocals_vc/{i}/{"FULL_DONE" if full else "DONE"}') and rc == 0
    return ok, v, round(time.time() - t, 1), rc


def process_song(i, c, user_file=None):
    """Stage A (unless stems exist) + stage B. Returns the item record."""
    rec = item(i) or {'id': i}
    rec.update({k: c.get(k) for k in ('title', 'artist', 'language', 'rank', 'license', 'style', 'dataset') if c.get(k) is not None})
    rec['origin'] = 'user' if user_file else 'cc'
    t0 = time.time()
    if i.startswith('gts_') or c.get('dataset') == 'GTSinger':
        rec.update(state='skipped', reason='GTSinger phrase files: each phrase JSON/MusicXML/TextGrid starts at 0 s and measure 1, '
                   'the dataset gives no position of a phrase in the song, so the real time line cannot be rebuilt (joining '
                   'phrases end to end would give the wrong rhythm). Checked on Chinese/ZH-Alto-1/Vibrato/菊花台/Control_Group 0000-0001.')
        return rec
    stems_done = os.path.exists(f'{R}/stems/{i}/DONE')
    prev_vc = vcj(i)
    if stems_done and os.path.exists(f'{R}/vocals_vc/{i}/DONE') and prev_vc is not None:
        rej = prev_vc.get('rejected_voices', [])
        alignment_only = [e for e in rej if e.get('gate_failures') and any('segment_offsets' in g for g in e['gate_failures'])]
        if not alignment_only or rec.get('stage_b_redone'):
            rec.update(state='accepted', reason='already complete before the night run', voices=summarize_vc(prev_vc),
                       original_voice_only=not prev_vc.get('voices'))
            return rec
        rec['stage_b_redone'] = 'voices had failed the per-third offset check; re-converted with the drift fix'
    elif not stems_done:
        beat(note=f'{i}: separation + screen')
        extra = f' --user-file "{user_file}"' if user_file else ''
        rc = run(f'python3 /content/duet/c2n_sep.py {i}{extra}', f'/content/duet/logs/c2n_{i}.log', 3000)
        try:
            res = json.load(open(f'{B}/res_{i}.json'))
        except Exception:
            res = {'state': 'rejected', 'reason': f'stage A crashed (rc={rc}); see /content/duet/logs/c2n_{i}.log'}
        rec.update({k: res.get(k) for k in ('duration_s', 'file_tags', 'excerpt', 'excerpt_frames', 'key', 'bpm', 'vocal_median_f0_hz',
                                           'singer_gender_guess', 'seconds_stage_a', 'screen_class', 'borderline', 'screen_warnings')})
        rec['screen'] = {k: v for k, v in (res.get('screen') or {}).items() if k != 'f0'} or None
        if res.get('state') != 'stems_done':
            rec.update(state='rejected', reason=res.get('reason'), seconds_total=round(time.time() - t0, 1))
            return rec
    beat(note=f'{i}: voice conversion (excerpt)')
    ok, v, secs, rc = stage_b(i)
    rec['seconds_stage_b'] = secs
    if not ok:
        rec.update(state='accepted', original_voice_only=True, reason=f'stems shipped; voice conversion failed (rc={rc})')
        d = f'{R}/vocals_vc/{i}'
        if not os.path.exists(f'{d}/DONE'):
            wjson({'schema': 1, 'song_id': i, 'voices': [], 'original_voice_only': True, 'error': f'stage B failed rc={rc}'}, f'{d}/vc.json')
            open(f'{d}/.DONE.tmp', 'w').write(now() + ' (no converted voice)\n'); os.replace(f'{d}/.DONE.tmp', f'{d}/DONE')
    else:
        shipped = [e['voice_id'] for e in v.get('voices', [])]
        rec.update(state='accepted', voices=summarize_vc(v), voices_shipped=shipped, original_voice_only=not shipped,
                   borderline=bool(v.get('borderline')) or rec.get('borderline', False),
                   reason=None if shipped else 'no converted voice passed the gates: original voice only')
    rec['seconds_total'] = round(time.time() - t0, 1)
    return rec


def counts():
    d = q = f = 0
    for fn in os.listdir(ITEMS):
        try:
            r = json.load(open(f'{ITEMS}/{fn}'))
        except Exception:
            continue
        if r.get('state') in ('accepted', 'full_done', 'skipped'):
            d += 1
        elif r.get('state') in ('rejected', 'failed'):
            f += 1
    return d, f


def next_work():
    """(kind, id, cand, user_file) or None. Owner files always first, then the list, then full-length versions."""
    for fn in user_files():
        i = user_id(fn)
        r = item(i)
        if not r or r.get('state') in (None, 'running'):
            return ('song', i, {'id': i, 'title': os.path.splitext(fn)[0]}, fn)
    for c in cands():
        r = item(c['id'])
        if not r or r.get('state') in (None, 'running'):
            return ('song', c['id'], c, None)
    # full-length: every song in the manifest with a vocals_vc DONE
    try:
        songs = json.load(open(f'{R}/stems/manifest.json'))['songs']
    except Exception:
        songs = []
    for s in songs:
        i = s['id']
        if os.path.exists(f'{R}/stems/{i}/REJECTED') or not os.path.exists(f'{R}/vocals_vc/{i}/DONE'):
            continue
        r = item(i + '__full')
        if not r or r.get('state') in (None, 'running'):
            return ('full', i, s, None)
    return None


beat(state='running', note='driver started')
while True:
    w = next_work()
    d, f = counts()
    if w is None:
        beat(state='idle', done=d, failed=f, queued=0, note='all done; polling input_song/ and the candidate list')
        time.sleep(args.poll_s); continue
    kind, i, c, uf = w
    key = i if kind == 'song' else i + '__full'
    prev = item(key) or {}
    att = prev.get('attempts', 0)
    if prev.get('state') == 'running' and att >= 2:  # crashed twice mid-item: give up on it
        save_item(key, dict(prev, state='failed', reason='interrupted twice while running (VM/driver restart?)')); continue
    if not take_lock(key):
        save_item(key, {'id': key, 'state': 'taken_by_other_worker'}); continue
    beat(state='running', done=d, failed=f, note=f'{kind} {i}')
    try:
        if kind == 'song':
            save_item(i, dict(item(i) or {'id': i}, state='running', started=now(), attempts=att + 1))
            rec = process_song(i, c, uf)
            rec['attempts'] = att + 1
            save_item(i, rec)
        else:
            save_item(key, {'id': key, 'song_id': i, 'state': 'running', 'started': now(), 'attempts': att + 1})
            ok, v, secs, rc = stage_b(i, full=True)
            rec = {'id': key, 'song_id': i, 'kind': 'full_length', 'seconds': secs}
            if ok:
                rec.update(state='full_done', voices=summarize_vc(v), voices_shipped=[e['voice_id'] for e in v.get('voices', [])],
                           frames=v.get('frames'))
            else:
                rec.update(state='failed', reason=f'full-length conversion failed (rc={rc}); see /content/duet/logs/c2n_{i}.log')
            save_item(key, rec)
    except Exception as e:
        import traceback; traceback.print_exc()
        save_item(key, {'id': key, 'state': 'failed', 'reason': f'driver error {e!r}'[:300]})
    finally:
        release_lock(key)
    d, f = counts()
    beat(done=d, failed=f, note=f'finished {kind} {i}')
