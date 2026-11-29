"""The board stream of /verify (VERIFY_CONTRACT.md sections 2.4, 3, 5): BoardPlayer.

    p = BoardPlayer(get_link, bundle, clock=time.monotonic)      # bundle: verify_web.Catalog (.bundle, .file)
    p.load(song_id); p.set_recipe({"timebase", "vocal", "accompaniment", "rain"}); p.play(); p.pause(); p.seek(s)
    p.on_spk(ev)          # the hub forwards every {"kind": "spk", ...} event it drains from link.events()
    p.status()            # {playing, position_s, duration_s, level_ms, latency_ms, underruns, muted, error, ...}
    p.close()

Threads and the link. The public methods only record what is wanted (they never touch the link: the hub calls them
from its tick while it holds the link lock). One sender thread does all link work, each driver call inside its own
`with get_link() as link:` (a callable that returns the link itself is accepted too); it never holds the link across
a sleep or a decode. get_link raising LookupError = no board: the player stops with that error. A LookupError
subclass named BoardBusy is waited out for up to BUSY_FAIL_S.

Pacing. The board reports its ring about every 50 ms (`spk` events: level_ms, underruns, muted, open). Between
reports the level is estimated as (last level + what was sent since - time elapsed). The sender tops the ring up to
TARGET_MS in writes of at most MAX_CHUNK_MS, never above CEIL_MS (the board's ring holds at least 500 ms), and only
while reports keep coming: none for STALE_HOLD_S -> it sends nothing; none for STALE_FAIL_S -> error and stop
(never a busy loop). Sleeping only spaces the checks; how much is sent comes from the reported level.

Position = what the board has played: frames sent - ring level (estimated as above), mapped through the epoch of
the last switch (a switch is heard one ring later: until then the position holds at the switch's target). While the
board says the stream is muted (a take is recording) the position holds and nothing is sent; when it unmutes the
ring is flushed and playback resumes from the held position with a short fade-in.

Mix. Stems of the current timebase only, decoded lazily (on first use) and kept as float32 mono at the board's rate:
stereo summed to mono ((L + R) / 2), resampled once per stem with scipy.signal.resample_poly, high-passed once per
stem (HIGHPASS_HZ, first-order Butterworth run forward and backward: zero phase, 12 dB/oct; parameter, on by default,
nobody has heard it), the previous timebase's / song's stems dropped. A recipe change is an equal-power crossfade of
XF_S inside the mix (stems common to both recipes simply continue); a timebase change maps the position by
tempo_ratio; an unaligned backing (`aligned: false`) plays alone, voice and rain muted, looped over its own length,
and leaving it resumes the song where it was (the same rules as verify_state). The end of the excerpt wraps to the
start with a LOOP_FADE_S fade out / in. int16 with HEADROOM_DB, clipped (never wrapped), clipped samples counted.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque

import numpy as np

TARGET_MS = 200.0
MIN_CHUNK_MS = 20.0
MAX_CHUNK_MS = 100.0
CEIL_MS = 400.0
STALE_HOLD_S = 0.25
STALE_FAIL_S = 3.0
BUSY_FAIL_S = 3.0
OPEN_RETRY_S = 0.5
OPEN_RETRIES = 3
XF_S = 0.08
LOOP_FADE_S = 0.03
START_FADE_S = 0.01
HIGHPASS_HZ = 100.0
HEADROOM_DB = 1.0
TICK_S = 0.02
IDLE_S = 0.25
DEFAULT_FS = 16000
STALE_SEEK_S = 0.5
STALE_SEEK_TOL_S = 0.3          # verify_board seeks when it differs by more than 0.3 s


# ---------------------------------------------------------------------------------------------------- signal helpers
def to_mono(x):
    """(n,) or (n, ch) -> float32 (n,): channels averaged ((L + R) / 2 keeps a centred source at its level)."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x
    return x.mean(axis=1).astype(np.float32)


def resample(y, sr_from, sr_to):
    """Polyphase resampling (scipy.signal.resample_poly, its default Kaiser-windowed FIR)."""
    from scipy import signal
    sr_from, sr_to = int(sr_from), int(sr_to)
    if sr_from == sr_to:
        return np.asarray(y, dtype=np.float32)
    g = math.gcd(sr_from, sr_to)
    return signal.resample_poly(np.asarray(y, dtype=np.float32), sr_to // g, sr_from // g).astype(np.float32, copy=False)


def highpass(y, fs, hz):
    if not hz or hz <= 0 or len(y) < 16:
        return np.asarray(y, dtype=np.float32)
    from scipy import signal
    sos = signal.butter(1, float(hz), btype="high", fs=float(fs), output="sos")
    return signal.sosfiltfilt(sos, np.asarray(y, dtype=np.float64)).astype(np.float32)


def to_int16(x, headroom_db=HEADROOM_DB):
    """float (1.0 = full scale) -> (int16 array, number of clipped samples). Clipped, never wrapped."""
    g = 32767.0 * 10 ** (-float(headroom_db) / 20.0)
    v = np.nan_to_num(np.asarray(x, dtype=np.float64)) * g
    clipped = int(np.count_nonzero((v > 32767.0) | (v < -32767.0)))
    return np.clip(np.round(v), -32767, 32767).astype(np.int16), clipped


# ---------------------------------------------------------------------------------------------------- bundle access
class _Songs:
    """verify_web.Catalog (.bundle dict, .file(song_id, rel)), product_bundle.Loaded (.bundle, .folder), a dict
    {"bundle": ..., "folder": ...}, or None."""

    def __init__(self, src):
        self.src = src

    def _bundle(self):
        s = self.src
        if s is None:
            return {"songs": []}
        if isinstance(s, dict):
            return s.get("bundle", s)
        return getattr(s, "bundle", None) or {"songs": []}

    def song(self, song_id):
        return next((x for x in self._bundle().get("songs", []) if x.get("id") == song_id), None)

    def file(self, song_id, rel):
        from pathlib import Path
        from . import product_bundle
        s = self.src
        if s is not None and hasattr(s, "file") and callable(s.file):
            return s.file(song_id, rel)
        folder = s.get("folder") if isinstance(s, dict) else getattr(s, "folder", None)
        return product_bundle.inside(Path(folder), rel) if folder else None


def song_sig(song):
    """Identity of a song's audio: a new recorded take keeps the id "recorded" but changes this."""
    if not song:
        return None
    return (song.get("id"), song.get("stamp"), song.get("entry_id"),
            tuple((t.get("id"), t.get("frames"), tuple(v.get("file") for v in t.get("vocals") or []))
                  for t in song.get("timebases") or []))


def _tb(song, tb_id):
    return next((t for t in (song or {}).get("timebases", []) if t.get("id") == tb_id), None)


def _item(tb, key, iid):
    return next((x for x in (tb or {}).get(key, []) or [] if x.get("id") == iid), None)


def _aligned(it):
    return it is not None and it.get("aligned", True) is not False


def _ratio(song, tb_id):
    try:
        return float((_tb(song, tb_id) or {}).get("tempo_ratio", 1.0)) or 1.0
    except (TypeError, ValueError):
        return 1.0


def _tb_seconds(song, tb):
    if tb.get("duration_s"):
        return float(tb["duration_s"])
    sr = song.get("_sr") or song.get("sr") or 44100
    return float(tb.get("frames") or 0) / float(sr)


def fit_recipe(song, want):
    """A recipe that exists for the song, as close to `want` as possible."""
    tbs = (song or {}).get("timebases") or []
    if not tbs:
        return None
    want = dict(want or {})
    tb = _tb(song, want.get("timebase")) or tbs[0]
    vocals = tb.get("vocals") or []
    accs = tb.get("accompaniments") or []
    v = want.get("vocal")
    if v not in (None, "", "none") and not _item(tb, "vocals", v):
        v = vocals[0]["id"] if vocals else "none"
    if v in (None, ""):
        v = "none"
    a = want.get("accompaniment")
    if a in (None, "", "none"):
        a = "none"
    elif not _item(tb, "accompaniments", a):
        al = [x for x in accs if _aligned(x)]
        a = al[0]["id"] if al else (accs[0]["id"] if accs else "none")
    rain = bool(want.get("rain")) and _item(tb, "layers", "rain") is not None
    return {"timebase": tb["id"], "vocal": v, "accompaniment": a, "rain": rain}


def default_recipe(song):
    tbs = (song or {}).get("timebases") or [{}]
    tb = tbs[0]
    accs = [x for x in tb.get("accompaniments") or [] if _aligned(x)]
    vocals = tb.get("vocals") or []
    return fit_recipe(song, {"timebase": tb.get("id"), "vocal": vocals[0]["id"] if vocals else "none",
                             "accompaniment": accs[0]["id"] if accs else None, "rain": False})


def unaligned(song, recipe):
    tb = _tb(song, (recipe or {}).get("timebase"))
    it = _item(tb, "accompaniments", (recipe or {}).get("accompaniment"))
    return it is not None and not _aligned(it)


def recipe_seconds(song, recipe):
    tb = _tb(song, (recipe or {}).get("timebase"))
    if tb is None:
        return 0.0
    if unaligned(song, recipe):
        it = _item(tb, "accompaniments", recipe["accompaniment"])
        return float(it.get("duration_s") or 0.0)
    return _tb_seconds(song, tb)


class _Busy(Exception):
    pass


class _Fail(Exception):
    pass


# ---------------------------------------------------------------------------------------------------- the player
class BoardPlayer:
    def __init__(self, get_link, bundle, clock=time.monotonic, *, spk_fs=None, highpass_hz=HIGHPASS_HZ,
                 headroom_db=HEADROOM_DB, target_ms=TARGET_MS, threaded=True, pull_events=False):
        self.get_link = get_link
        self.songs = _Songs(bundle)
        self.clock = clock
        self.highpass_hz = highpass_hz
        self.headroom_db = float(headroom_db)
        self.target_ms = float(target_ms)
        self.threaded = threaded
        self.pull_events = pull_events          # True only when nobody else drains link.events() (tests, sim runs)
        self.other_events = deque(maxlen=200)   # non-spk events seen in pull mode
        self.fs = int(spk_fs) if spk_fs else None
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self.cpu_s = 0.0
        self.steps = 0
        # wanted (public methods)
        self._rev = 0
        self._song_id = None
        self._recipe = None
        self._playing = False
        self._seek = None
        self._req_pos = 0.0                     # logical position (s) of the wanted recipe at the last request
        self._aligned_saved = None              # (pos_s, tb) while an unaligned backing plays
        # applied (sender)
        self._applied = -1
        self._cur_song_id = None
        self._cur_recipe = None
        self._cache_key = None
        self._cache = {}
        self._sources = []
        self._open = False
        self._muted = False
        self._hold = 0.0
        self._sent = 0                          # frames sent since the last start / flush
        self._epoch = (0, 0, 1)                 # (stream frame, prog position, prog length) of the last switch
        self._rep = None                        # last report {level_ms, t, sent_at, underruns, muted, open, ...}
        self._base = None                       # level estimate base (level_ms, t, sent_at)
        self._t_open = None
        self._open_retries = 0
        self._busy_since = None
        self._played_hi = 0
        self.error = None
        self.clipped = 0
        self.underruns = None
        self.writes = 0
        self.note = ""
        self.load_s = None
        self._paused_prog = None
        self._song_sig = None
        self._cur_sig = None
        self._mapped = None                     # (clock, position before, position after) of the last recipe change

    # ------------------------------------------------------------------------------------------ public (no link I/O)
    def load(self, song_id):
        with self._lock:
            song = self.songs.song(song_id)
            if song_id == self._song_id and song_sig(song) == self._song_sig:
                return
            self._song_sig = song_sig(song)
            self._song_id = song_id
            self._recipe = default_recipe(song) if song else None
            self._seek = 0.0
            self._req_pos = 0.0
            self._aligned_saved = None
            self._rev += 1
        self._wake.set()

    def set_recipe(self, recipe):
        with self._lock:
            song = self.songs.song(self._song_id)
            if song is None:
                return
            new = fit_recipe(song, recipe)
            if new is None:
                return
            if song_sig(song) != self._song_sig:
                # the same id now names other audio (a new recorded take): start it from the top
                self._song_sig = song_sig(song)
                self._recipe, self._seek, self._req_pos, self._aligned_saved = new, 0.0, 0.0, None
                self._rev += 1
                self._wake.set()
                return
            if new == self._recipe:
                return
            old = self._recipe
            p = self._position_locked()
            self._req_pos = self._next_pos(song, old, p, new)
            self._recipe = new
            self._mapped = (self.clock(), p, self._req_pos)
            self._rev += 1
        self._wake.set()

    def seek(self, seconds):
        with self._lock:
            song = self.songs.song(self._song_id)
            dur = recipe_seconds(song, self._recipe) if song else 0.0
            s = max(0.0, float(seconds or 0.0))
            mp = self._mapped
            if mp is not None and self.clock() - mp[0] < STALE_SEEK_S and abs(s - mp[1]) < STALE_SEEK_TOL_S \
                    and abs(mp[2] - mp[1]) > STALE_SEEK_TOL_S:
                # a seek to the position from BEFORE the recipe change just mapped (a caller comparing with a stale
                # position): the mapped position stands
                self.note = f"ignored a seek to {s:.2f} s: the recipe change just mapped it to {mp[2]:.2f} s"
                return
            if dur > 0:
                s = s % dur
            self._seek = s
            self._req_pos = s
            self._rev += 1
        self._wake.set()

    def play(self):
        with self._lock:
            if self.error is not None:          # a fresh start after an error
                self.error = None
                self._open = False
                self._muted = False
                self._rep = None
                self._applied = -1
                self._cur_song_id = None
                self._cur_sig = None
                self._cur_recipe = None
                self._sources = []
                self._stop.clear()
                self._seek = self._req_pos
                self._rev += 1
            if self._playing:
                return
            self._playing = True
        self._ensure_thread()
        self._wake.set()

    def pause(self):
        with self._lock:
            if not self._playing:
                return
            self._req_pos = self._position_locked()
            self._playing = False
        self._wake.set()

    def on_spk(self, ev):
        """One board report (the hub forwards it from link.events()). Cheap and thread-safe."""
        if not isinstance(ev, dict):
            return
        with self._lock:
            now = self.clock()
            lv = ev.get("level_ms")
            r = {"t": now, "sent_at": self._sent, "level_ms": float(lv) if lv is not None else None,
                 "underruns": ev.get("underruns"), "muted": bool(ev.get("muted")), "open": ev.get("open"),
                 "gain": ev.get("gain"), "played": ev.get("played")}
            self._rep = r
            if r["underruns"] is not None:
                self.underruns = int(r["underruns"])
            if r["level_ms"] is not None and self.fs:
                lvl = min(r["level_ms"], self._sent * 1000.0 / self.fs)    # a report from before a flush
                self._base = (max(0.0, lvl), now, self._sent)
        self._wake.set()

    def status(self):
        with self._lock:
            song = self.songs.song(self._song_id)
            lvl = self._level_locked() if (self._open and self.fs) else 0.0
            rep = self._rep or {}
            return {
                "playing": bool(self._playing and self.error is None),
                "position_s": round(float(self._position_locked()), 3),
                "duration_s": round(float(recipe_seconds(song, self._recipe)), 3) if song else None,
                "level_ms": round(float(rep["level_ms"]), 1) if rep.get("level_ms") is not None else None,
                "latency_ms": round(float(lvl), 1),
                "underruns": self.underruns,
                "muted": bool(rep.get("muted")) if rep else False,
                "error": self.error,
                "song": self._song_id,
                "recipe": dict(self._recipe) if self._recipe else None,
                "loop": ("unaligned" if unaligned(song, self._recipe) else "aligned") if song else None,
                "spk_fs": self.fs,
                "stream_open": self._open,
                "loading": self._applied != self._rev,
                "sent_s": round(self._sent / self.fs, 3) if self.fs else 0.0,
                "clipped": self.clipped,
                "highpass_hz": self.highpass_hz,
                "headroom_db": self.headroom_db,
                "load_s": self.load_s,
                "cpu_s": round(self.cpu_s, 3),
                "note": self.note,
            }

    def close(self):
        self._stop.set()
        self._wake.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(1.0)
        with self._lock:
            self._sources = []
            self._cache = {}
            self._cache_key = None

    # ------------------------------------------------------------------------------------------ position rules
    def _next_pos(self, song, old, p, new):
        """verify_state's rules: timebase change maps by tempo_ratio; entering an unaligned backing starts its loop at
        0 (the aligned position is saved); leaving it resumes the saved position mapped to the new timebase."""
        if old is None:
            return 0.0
        was_un, now_un = unaligned(song, old), unaligned(song, new)
        if now_un and not was_un:
            self._aligned_saved = (p, old["timebase"])
            return 0.0
        if was_un and not now_un:
            sp, stb = self._aligned_saved or (0.0, new["timebase"])
            self._aligned_saved = None
            return sp * _ratio(song, stb) / _ratio(song, new["timebase"])
        if now_un and was_un:
            return 0.0 if old.get("accompaniment") != new.get("accompaniment") else p
        if old["timebase"] != new["timebase"]:
            return p * _ratio(song, old["timebase"]) / _ratio(song, new["timebase"])
        return p

    def _level_locked(self):
        """Estimated ring level now (ms)."""
        if not self.fs:
            return 0.0
        b = self._base
        if b is None:
            return 0.0
        lvl, t, sent_at = b
        v = lvl + (self._sent - sent_at) * 1000.0 / self.fs - (self.clock() - t) * 1000.0
        return float(min(max(v, 0.0), self._sent * 1000.0 / self.fs))

    def _played_locked(self):
        if not self.fs:
            return 0
        played = int(self._sent - self._level_locked() * self.fs / 1000.0)
        self._played_hi = max(min(self._played_hi, self._sent), played)
        return self._played_hi

    def _position_locked(self):
        if self._applied != self._rev:
            return float(self._req_pos)
        if not self._open or self._muted or not self.fs:
            return float(self._hold)
        f0, p0, n = self._epoch
        played = self._played_locked()
        return float(((p0 + max(0, played - f0)) % max(n, 1)) / self.fs)

    # ------------------------------------------------------------------------------------------ thread
    def _ensure_thread(self):
        if not self.threaded:
            return
        t = self._thread
        if t is not None and t.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="duet-verify-boardplayer", daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            c0 = time.thread_time()
            self.step()
            self.cpu_s += time.thread_time() - c0
            if self.error is not None:
                break
            with self._lock:
                busy = self._playing or self._open or self._applied != self._rev
            self._wake.wait(TICK_S if busy else IDLE_S)
            self._wake.clear()
        if self._open and self.error is None:
            try:
                self._call("spk_ctrl", "flush")
                self._call("spk_ctrl", "stop")
            except Exception:                    # noqa: BLE001 - closing: best effort
                pass
            self._open = False

    # ------------------------------------------------------------------------------------------ link
    def _call(self, name, *a, **kw):
        try:
            cm = self.get_link()
        except LookupError as e:
            if type(e).__name__ == "BoardBusy":
                raise _Busy(str(e))
            raise _Fail(f"no board: {e}")
        try:
            if hasattr(cm, "__enter__"):
                with cm as link:
                    return getattr(link, name)(*a, **kw)
            return getattr(cm, name)(*a, **kw)
        except LookupError as e:
            if type(e).__name__ == "BoardBusy":
                raise _Busy(str(e))
            raise _Fail(f"no board: {e}")
        except (_Busy, _Fail):
            raise
        except Exception as e:                   # noqa: BLE001 - a link error ends the stream with a clear message
            raise _Fail(f"link error in {name}: {type(e).__name__}: {e}")

    def _fail(self, msg):
        with self._lock:
            self.error = str(msg)[:300]
            self._playing = False
            self._req_pos = self._position_locked() if self._applied == self._rev else self._req_pos
            self._hold = self._req_pos
            self._open = False
            self._sources = []
        self._stop.set()

    # ------------------------------------------------------------------------------------------ one step
    def step(self):
        """One pass of the sender: apply what is wanted, open / close the stream, top the ring up. Returns False once
        the player has stopped (error or close)."""
        if self.error is not None or self._stop.is_set():
            return False
        self.steps += 1
        try:
            if self.pull_events:
                for ev in self._call("events") or []:
                    if isinstance(ev, dict) and ev.get("kind") == "spk":
                        self.on_spk(ev)
                    else:
                        self.other_events.append(ev)
            if self.fs is None:
                self._find_fs()
            with self._lock:
                rev, playing = self._rev, self._playing
            if rev != self._applied:
                self._apply(rev)
            if playing and not self._open and self._cur_prog() is not None:
                self._start()
            elif not playing and self._open:
                self._stop_stream()
            if self._open:
                self._service()
            self._busy_since = None
        except _Busy as e:
            now = self.clock()
            if self._busy_since is None:
                self._busy_since = now
            elif now - self._busy_since > BUSY_FAIL_S:
                self._fail(f"the link stayed busy for more than {BUSY_FAIL_S:g} s: {e}")
                return False
        except _Fail as e:
            self._fail(str(e))
            return False
        except Exception as e:                   # noqa: BLE001 - a bug or a bad file: say it, stop
            self._fail(f"{type(e).__name__}: {e}")
            return False
        return True

    def _find_fs(self):
        info = self._call("hello") or {}
        fs = info.get("spk_fs")
        if not fs:
            raise _Fail("the board's INFO has no spk_fs: this firmware has no speaker stream")
        self.fs = int(fs)

    # ------------------------------------------------------------------------------------------ decoding
    def _stem(self, song_id, tb_id, kind, iid):
        """float32 mono at fs, high-passed; decoded on first use; the cache holds one (song, timebase) only."""
        song = self.songs.song(song_id)
        key = (song_id, tb_id, song_sig(song))
        if self._cache_key != key:
            self._cache = {}
            self._cache_key = key
        ck = (kind, iid)
        if ck in self._cache:
            return self._cache[ck]
        tb = _tb(song, tb_id)
        it = _item(tb, {"v": "vocals", "a": "accompaniments", "r": "layers"}[kind], iid)
        if it is None:
            raise _Fail(f"{song_id}/{tb_id} has no {kind} {iid!r}")
        path = self.songs.file(song_id, it.get("file", ""))
        if path is None or not path.is_file():
            raise _Fail(f"file of {song_id}/{tb_id} {iid!r} is missing")
        if self._open:
            self._service(fill=True)             # top the ring up near its ceiling before a decode (~0.1 s a stem)
        import soundfile as sf
        t0 = time.perf_counter()
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        y = to_mono(x)
        del x
        y = highpass(resample(y, sr, self.fs), self.fs, self.highpass_hz)
        if kind != "r" and _aligned(it) and tb.get("frames"):
            n = int(round(int(tb["frames"]) * self.fs / sr))
            if len(y) != n:
                y = y[:n] if len(y) > n else np.concatenate([y, np.zeros(n - len(y), np.float32)])
        self._cache[ck] = y
        self.load_s = round((self.load_s or 0.0) + time.perf_counter() - t0, 3)
        if self._open:
            self._service()
        return y

    def _prog(self, song_id, recipe):
        """{"n", "parts": {key: array}, "loop": set(keys looped by their own length), "un": bool}."""
        song = self.songs.song(song_id)
        if song is None or recipe is None:
            return None
        tb_id = recipe["timebase"]
        tb = _tb(song, tb_id)
        if unaligned(song, recipe):
            y = self._stem(song_id, tb_id, "a", recipe["accompaniment"])
            return {"n": max(1, len(y)), "parts": {("a", recipe["accompaniment"]): y}, "loop": set(), "un": True,
                    "tb": tb_id}
        parts, loop = {}, set()
        if recipe.get("vocal") not in (None, "", "none"):
            parts[("v", recipe["vocal"])] = self._stem(song_id, tb_id, "v", recipe["vocal"])
        if recipe.get("accompaniment") not in (None, "", "none"):
            parts[("a", recipe["accompaniment"])] = self._stem(song_id, tb_id, "a", recipe["accompaniment"])
        if recipe.get("rain"):
            parts[("r", "rain")] = self._stem(song_id, tb_id, "r", "rain")
            loop.add(("r", "rain"))
        lens = [len(y) for k, y in parts.items() if k not in loop]
        n = max(1, lens[0] if lens else int(round(_tb_seconds(song, tb) * self.fs)))
        return {"n": n, "parts": parts, "loop": loop, "un": False, "tb": tb_id}

    def _cur_prog(self):
        return self._sources[-1]["prog"] if self._sources else getattr(self, "_paused_prog", None)

    # ------------------------------------------------------------------------------------------ applying a request
    def _apply(self, rev):
        with self._lock:
            song_id, recipe, seek = self._song_id, dict(self._recipe or {}) or None, self._seek
            req_pos = self._req_pos
        song = self.songs.song(song_id)
        if song is None or recipe is None:
            with self._lock:
                self._applied = rev
                self.note = f"unknown song {song_id!r}" if song_id else "no song loaded"
            return
        old_song, old_recipe = self._cur_sig, self._cur_recipe
        sig = song_sig(song)
        live = self._open and not self._muted and bool(self._sources)
        cur = self._sources[-1] if self._sources else None
        t0 = time.perf_counter()
        if sig != old_song or old_recipe is None:
            kind, pos_s = "jump", (seek if seek is not None else req_pos)
        elif seek is not None:
            kind, pos_s = "jump", seek
        elif recipe == old_recipe:
            with self._lock:
                if self._rev == rev:
                    self._applied = rev
            return
        else:
            both_aligned = not unaligned(song, old_recipe) and not unaligned(song, recipe)
            if live and cur and both_aligned:
                # continue from where the mix is now (the sent position), mapped by tempo_ratio
                pos_s = (cur["pos"] / self.fs) * _ratio(song, old_recipe["timebase"]) / _ratio(song, recipe["timebase"])
            else:
                pos_s = req_pos                  # verify_state's rules, computed by set_recipe
            same_tb = old_recipe["timebase"] == recipe["timebase"]
            kind = "blend" if (same_tb and both_aligned) else "jump"
        prog = self._prog(song_id, recipe)
        pos = int(round(pos_s * self.fs)) % prog["n"]
        with self._lock:
            if self._rev != rev and (self._song_id != song_id or self._recipe != recipe):
                return                           # superseded while decoding: the next step applies the newer one
            self._cur_song_id, self._cur_recipe, self._cur_sig = song_id, recipe, sig
            if live:
                self._switch(prog, pos, blend=(kind == "blend"))
            else:
                self._paused_prog = prog
                self._hold = pos / self.fs
                self._sources = []
            if self._rev == rev:
                self._seek = None                # a seek that came in while decoding stays wanted
            self._applied = rev
            self.note = ""
        if sig != old_song:
            self.load_s = round(time.perf_counter() - t0, 3)

    def _new_source(self, prog, pos, mode=None, start_fade=False):
        return {"prog": {"n": prog["n"], "loop": set(prog["loop"]), "parts": dict(prog["parts"])}, "pos": int(pos),
                "age": 0, "keys": {k: [mode, 0] for k in prog["parts"]},
                "start_fade": int(START_FADE_S * self.fs) if start_fade else 0}

    def _gain_at(self, mode, t0, age):
        f = min(1.0, max(0.0, (age - t0) / max(1, int(XF_S * self.fs))))
        return 1.0 if mode is None else (math.sin(math.pi / 2 * f) if mode == "in" else math.cos(math.pi / 2 * f))

    def _begin(self, src, k, mode):
        """Start fading key k of src in / out from the gain it has now (a fade reversed mid-way does not jump)."""
        st = src["keys"][k]
        g = self._gain_at(st[0], st[1], src["age"])
        f = (2 / math.pi) * (math.asin(min(1.0, g)) if mode == "in" else math.acos(min(1.0, g)))
        src["keys"][k] = [mode, src["age"] - f * max(1, int(XF_S * self.fs))]

    def _switch(self, prog, pos, blend):
        """Crossfade from the sources now playing to `prog` at `pos` (caller holds the lock). blend = same timebase,
        continuous: the stems both recipes share simply continue; the others fade out / in. Otherwise every stem
        now sounding fades out and the new program fades in. Sources already fading out are left as they are."""
        new_keys = set(prog["parts"])
        if blend and self._sources:
            cur = self._sources[-1]
            cur["prog"]["parts"].update(prog["parts"])
            cur["prog"]["loop"] |= set(prog["loop"])
            for k, st in list(cur["keys"].items()):
                if k not in new_keys and st[0] != "out":
                    self._begin(cur, k, "out")
            for k in new_keys:
                if k not in cur["keys"]:
                    cur["keys"][k] = ["in", cur["age"]]
                elif cur["keys"][k][0] == "out":
                    self._begin(cur, k, "in")
            self._epoch = (self._sent, cur["pos"], cur["prog"]["n"])
        else:
            for src in self._sources:
                for k, st in list(src["keys"].items()):
                    if st[0] != "out":
                        self._begin(src, k, "out")
            self._sources.append(self._new_source(prog, pos, mode="in"))
            self._epoch = (self._sent, int(pos), prog["n"])
        self._paused_prog = prog

    # ------------------------------------------------------------------------------------------ stream
    def _start(self):
        with self._lock:
            prog = self._cur_prog()
            pos = int(round(self._hold * self.fs)) % prog["n"]
        self._call("spk_ctrl", "start")
        with self._lock:
            self._open = True
            self._muted = False
            self._sent = 0
            self._played_hi = 0
            self._base = (0.0, self.clock(), 0)
            self._t_open = self.clock()
            self._open_retries = 0
            self._rep = None
            self._sources = [self._new_source(prog, pos, start_fade=True)]
            self._epoch = (0, pos, prog["n"])

    def _stop_stream(self):
        with self._lock:
            hold = self._req_pos if self._applied != self._rev else self._position_locked()
        self._call("spk_ctrl", "flush")
        self._call("spk_ctrl", "stop")
        with self._lock:
            self._open = False
            self._hold = hold
            if self._applied == self._rev:
                self._req_pos = hold
            self._sources = []

    def _restart_after_mute(self):
        self._call("spk_ctrl", "flush")
        with self._lock:
            prog = self._cur_prog()
            pos = int(round(self._hold * self.fs)) % prog["n"]
            self._muted = False
            self._sent = 0
            self._played_hi = 0
            self._base = (0.0, self.clock(), 0)
            self._sources = [self._new_source(prog, pos, start_fade=True)]
            self._epoch = (0, pos, prog["n"])

    def _service(self, fill=False):
        now = self.clock()
        with self._lock:
            rep = self._rep
            t_last = rep["t"] if rep is not None else self._t_open
        age = now - t_last
        if age > STALE_FAIL_S:
            raise _Fail(f"no spk reports from the board for {age:.1f} s (are spk events forwarded to "
                        "BoardPlayer.on_spk?)")
        with self._lock:
            if rep is not None and rep["muted"]:
                if not self._muted:
                    self._hold = self._position_locked()
                    self._muted = True
                return
            was_muted = self._muted
        if was_muted:
            self._restart_after_mute()
            return
        if age > STALE_HOLD_S:
            return
        if rep is not None and rep.get("open") is False and now - self._t_open > OPEN_RETRY_S \
                and rep["t"] > self._t_open + 0.1:
            if self._open_retries >= OPEN_RETRIES:
                raise _Fail("the board keeps reporting the stream closed after start")
            self._open_retries += 1
            self._t_open = now
            self._call("spk_ctrl", "start")
            return
        while True:
            with self._lock:
                lvl = self._level_locked()
                want = ((CEIL_MS - MIN_CHUNK_MS) if fill else min(self.target_ms, CEIL_MS)) - lvl
                room = CEIL_MS - lvl
                if want < MIN_CHUNK_MS or room <= 0:
                    return
                n = int(min(want, MAX_CHUNK_MS, room) * self.fs / 1000.0)
                if n <= 0:
                    return
                block = self._mix(n)
            pcm, clipped = to_int16(block, self.headroom_db)
            self._call("spk_write", pcm)
            with self._lock:
                self._sent += n
                self.clipped += clipped
                self.writes += 1

    # ------------------------------------------------------------------------------------------ the mix
    def _render(self, prog, pos, n, k):
        N = prog["n"]
        y = prog["parts"].get(k)
        if y is None or not len(y):
            return None
        if k in prog["loop"]:
            return np.take(y, (pos + np.arange(n)) % len(y))
        idx = (pos + np.arange(n)) % N
        v = np.take(y, np.minimum(idx, len(y) - 1))
        if len(y) < N:
            v[idx >= len(y)] = 0.0
        return v

    def _mix(self, n):
        out = np.zeros(n, dtype=np.float32)
        xf = max(1, int(XF_S * self.fs))
        nf = int(LOOP_FADE_S * self.fs)
        keep = []
        for src in self._sources:
            prog = src["prog"]
            N = prog["n"]
            age = src["age"] + np.arange(n)
            blk = np.zeros(n, dtype=np.float32)
            for k, (mode, t0) in list(src["keys"].items()):
                v = self._render(prog, src["pos"], n, k)
                if v is None:
                    continue
                if mode is not None:
                    th = (np.pi / 2) * np.clip((age - t0) / xf, 0.0, 1.0)
                    v = v * (np.sin(th) if mode == "in" else np.cos(th)).astype(np.float32)
                blk += v
            if nf > 0 and N > 4 * nf:                 # the excerpt's end wraps to its start through silence
                idx = (src["pos"] + np.arange(n)) % N
                blk *= np.minimum(1.0, np.minimum((idx + 1) / nf, (N - idx) / nf)).astype(np.float32)
            sf_ = src.get("start_fade", 0)
            if sf_:
                total = int(START_FADE_S * self.fs)
                ramp = np.clip((total - sf_ + np.arange(n) + 1) / total, 0.0, 1.0).astype(np.float32)
                blk *= ramp
                src["start_fade"] = max(0, sf_ - n)
            out += blk
            src["pos"] = (src["pos"] + n) % N
            src["age"] += n
            for k, (mode, t0) in list(src["keys"].items()):
                if mode is not None and src["age"] - t0 >= xf:
                    if mode == "out":
                        del src["keys"][k]
                        src["prog"]["parts"].pop(k, None)
                    else:
                        src["keys"][k] = [None, 0]
            if src["keys"]:
                keep.append(src)
        self._sources = keep or self._sources[-1:]
        return out
