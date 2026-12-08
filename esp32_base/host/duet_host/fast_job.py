"""The Mac side of the fast path: two short recordings go to the warm Colab worker (colab/fast_worker.py) and come back
as a one-song library folder songs/library/<id>/ that /verify can play at once.

    info = run(s1, s2, 16000, songs_dir, sid, on_stage=print)

Nothing heavy runs on this Mac: Demucs, Seed-VC and the piano render run on the Colab VM. This module only cleans
the two recordings (prepare), talks to the VM through the `colab` command line tool (one exec that carries the audio
and waits, one download) and unpacks the answer. The VM session must already be up with the worker READY.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import threading
import time
from pathlib import Path

import numpy as np

SESSION = os.environ.get("DUET_COLAB_SESSION", "duetlive")
COLAB = os.environ.get("DUET_COLAB_BIN") or shutil.which("colab") or str(Path.home() / ".local/bin/colab")
ID_RE = re.compile(r"^[a-z0-9_]{3,32}$")
TARGET_RMS_DB = -20.0      # the level the cleaned recording is brought to
PEAK_CAP = 0.89            # -1 dBFS: never above this after the gain
STEPS = 10
FIRST_LINE_S = 30.0        # no line from the VM within this: the colab call is stuck, kill it and try again


class FastError(RuntimeError):
    pass


def prepare(x, sr):
    """A board-microphone recording (int16 or float mono) -> float32 in -1..1: DC and rumble out (4th-order high-pass
    at 70 Hz, which also flattens the microphone's start-up swing), 30 ms fades, then one gain: RMS of the loud
    part to TARGET_RMS_DB, limited so the 99.9th percentile stays under PEAK_CAP (a few taller samples are clipped
    softly). Returns (y, facts)."""
    from scipy import signal
    x = np.asarray(x)
    x = x.astype(np.float32) / 32768.0 if x.dtype.kind == "i" else x.astype(np.float32)
    clipped = float(np.mean(np.abs(x) >= 0.999)) if len(x) else 0.0
    if len(x) < sr // 2:
        raise FastError("the recording is shorter than half a second")
    sos = signal.butter(4, 70.0, "highpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos, x).astype(np.float32)
    n = int(0.03 * sr)
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    fr = y[: len(y) // 1024 * 1024].reshape(-1, 1024)
    e = np.sqrt(np.mean(fr.astype(np.float64) ** 2, axis=1) + 1e-12)
    loud = e[e >= np.percentile(e, 50)]                    # the louder half: pauses do not pull the level down
    rms = float(np.sqrt(np.mean(loud ** 2)))
    p999 = float(np.percentile(np.abs(y), 99.9)) + 1e-9
    gain = min(10 ** (TARGET_RMS_DB / 20) / max(rms, 1e-6), PEAK_CAP / p999, 10 ** (36 / 20))
    y = np.tanh(y * gain / PEAK_CAP).astype(np.float32) * PEAK_CAP if np.max(np.abs(y)) * gain > PEAK_CAP else y * gain
    return y.astype(np.float32), {"seconds": round(len(x) / sr, 2), "rms_in_db": round(20 * np.log10(max(rms, 1e-9)), 1),
                                  "gain_db": round(20 * np.log10(gain), 1), "clipped_share_in": round(clipped, 5),
                                  "peak_out_db": round(20 * np.log10(float(np.max(np.abs(y))) + 1e-9), 1)}


def _flac_b64(y, sr):
    import soundfile as sf
    b = io.BytesIO()
    sf.write(b, np.clip(y, -1, 1), sr, format="FLAC", subtype="PCM_16")
    return base64.b64encode(b.getvalue()).decode()


_REMOTE = r'''
import os, base64, json, time
import soundfile as sf
J = '/content/duet/jobs/%(sid)s'
os.makedirs(J, exist_ok=True)
B = %(blobs)s
if not os.path.exists(J + '/GO'):                      # a second try of the same job changes nothing
    for k, v in B.items():
        open(J + '/' + k + '.flac', 'wb').write(base64.b64decode(v))
        x, sr = sf.read(J + '/' + k + '.flac', dtype='int16')
        sf.write(J + '/' + k + '.wav', x, sr, subtype='PCM_16')
    json.dump(%(job)s, open(J + '/job.json', 'w'))
hb = '/content/duet/jobs/HEARTBEAT'
alive = os.path.exists(hb) and time.time() - float(open(hb).read() or 0) < 30
if not alive:
    print('FAILED the worker is not running on the VM', flush=True)
else:
    open(J + '/GO', 'w').write('1')
    last, t0 = None, time.time()
    while time.time() - t0 < %(timeout)d:
        try: s = open(J + '/stage.txt').read()
        except OSError: s = None
        if s != last:
            last = s; print('STAGE %%.1f %%s' %% (time.time() - t0, s), flush=True)
        if os.path.exists(J + '/DONE'):
            print('TIMING ' + open(J + '/DONE').read(), flush=True); break
        if os.path.exists(J + '/FAILED'):
            print('FAILED ' + open(J + '/FAILED').read()[-1200:].replace('\n', ' | '), flush=True); break
        time.sleep(0.1)
    else:
        print('FAILED timed out on the VM', flush=True)
'''


def ready(session=SESSION, timeout=40):
    """(ok, text): is the worker on the VM alive? One short exec."""
    code = ("import os,time\nhb='/content/duet/jobs/HEARTBEAT'\n"
            "print('WORKER', 'up' if os.path.exists(hb) and time.time()-float(open(hb).read() or 0) < 30 else 'down')\n")
    try:
        r = subprocess.run([COLAB, "exec", "-s", session], input=code, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"{type(e).__name__}: {e}"
    if "WORKER up" in r.stdout:
        return True, "worker up"
    return False, (r.stdout + r.stderr).strip()[-300:] or "no answer"


def run(s1, s2, sr, songs_dir, sid, title=None, steps=STEPS, on_stage=None, session=SESSION, timeout=240, mode="voice"):
    """s1, s2: prepared float32 mono at sr. Blocks until songs/library/<sid>/ is complete; returns its facts.
    on_stage(text) is called with "0/3 SEND", "1/3 SPLIT", "2/3 VOICE", "3/3 PIANO", "FETCH"."""
    if not ID_RE.match(sid):
        raise FastError(f"bad id {sid!r}")
    say = on_stage or (lambda s: None)
    lib = Path(songs_dir) / "library"
    dest = lib / sid
    if dest.exists():
        raise FastError(f"{dest} exists already")
    T, t_all = {}, time.monotonic()
    say("0/3 SEND")
    job = {"id": sid, "steps": int(steps), "title": title or "Live take", "mode": mode,
           "title_ascii": "LIVE S1+S2" if mode == "voice" else "LIVE HARMONY"}
    blobs = {"s1": _flac_b64(s1, sr)}
    if mode == "voice":
        blobs["s2"] = _flac_b64(s2, sr)
    code = _REMOTE % {"sid": sid, "blobs": json.dumps(blobs),
                      "job": repr(job), "timeout": int(timeout)}
    T["request_kb"] = round(len(code) / 1024)
    t = time.monotonic()
    timing, failed, tail = None, None, []
    for attempt in range(3):                               # the colab tool sometimes hangs before it runs anything
        p = subprocess.Popen([COLAB, "exec", "-s", session], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        seen = threading.Event()
        threading.Timer(FIRST_LINE_S, lambda p=p, seen=seen: None if seen.is_set() else p.kill()).start()
        p.stdin.write(code)
        p.stdin.close()
        for line in p.stdout:
            line = line.rstrip("\n")
            tail = (tail + [line])[-12:]
            if line.startswith("STAGE "):
                seen.set()
                parts = line.split(" ", 2)
                if len(parts) == 3 and parts[2] not in ("None", "DONE"):
                    say(parts[2])
                if "send_s" not in T:
                    T["send_s"] = round(time.monotonic() - t - float(parts[1]), 2)   # until the VM had the audio
            elif line.startswith("TIMING "):
                seen.set()
                timing = json.loads(line[7:])
            elif line.startswith("FAILED "):
                seen.set()
                failed = line[7:]
        p.wait()
        if seen.is_set():
            break
        T["retries"] = attempt + 1
    T["exec_s"] = round(time.monotonic() - t, 2)
    if failed or timing is None:
        raise FastError(failed or ("the VM gave no result: " + " / ".join(tail)[-400:]))
    say("FETCH")
    t = time.monotonic()
    stage_dir = lib / f".incoming_{sid}"
    stage_dir.mkdir(parents=True, exist_ok=False)
    tar_path = stage_dir / "out.tar"
    r = subprocess.run([COLAB, "download", "-s", session, f"/content/duet/jobs/{sid}/out.tar", str(tar_path)],
                       capture_output=True, text=True, timeout=120)
    if not tar_path.is_file():
        raise FastError("download failed: " + (r.stdout + r.stderr).strip()[-300:])
    T["download_s"] = round(time.monotonic() - t, 2)
    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():                          # plain files and folders under <sid>/ only
            if not (m.isfile() or m.isdir()) or m.name.startswith("/") or ".." in m.name.split("/") \
                    or m.name.split("/")[0] != sid:
                raise FastError(f"unexpected entry in the result: {m.name}")
        tf.extractall(stage_dir)
    got = stage_dir / sid
    bundle = json.loads((got / "bundle.json").read_text(encoding="utf-8"))
    T["vm"] = timing
    T["total_s"] = round(time.monotonic() - t_all, 2)
    bundle.setdefault("fast", {})["mac_timing"] = T
    (got / "bundle.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=1), encoding="utf-8")
    os.rename(got, dest)                                   # the folder appears whole; DONE goes in last
    (dest / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n", encoding="utf-8")
    tar_path.rename(lib / f".incoming_{sid}.tar")          # nothing is deleted here; the tar stays beside the folder
    try:
        stage_dir.rmdir()
    except OSError:
        pass
    song = bundle["songs"][0]
    vs = song["timebases"][0]["vocals"]
    v = vs[1] if len(vs) > 1 else {}
    return {"id": sid, "mode": mode, "harmony": bundle.get("fast", {}).get("harmony"), "folder": str(dest), "timing": T, "key": song.get("key"), "bpm": song.get("bpm"),
            "pitch_within_50c": (v.get("metrics") or {}).get("f0_within_50c_ratio"),
            "piano_error": bundle.get("fast", {}).get("piano_error"),
            "accompaniments": [a["id"] for a in song["timebases"][0]["accompaniments"]]}
