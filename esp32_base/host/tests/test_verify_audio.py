"""Tests of verify_audio.BoardPlayer against a fake board ring (no board, no sound, no real sleeping except the one
CPU measurement). Plain unittest.

    cd host && $PY tests/test_verify_audio.py            (prints OK)

The fake ring models section 2.4: it fills when written, drains in real time at spk_fs on an injectable clock,
reports level_ms / played / underruns / muted / open, counts underruns (a drained ring plays silence), and keeps
every sample it played so the tests can read the mix back. The bundle is a tiny synthetic one in a temporary
folder: constant or ramp signals so the mix value tells which stem and which song position is playing.
"""
import contextlib
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))

from duet_host import verify_audio as va  # noqa: E402

SR = 8000              # bundle rate of the synthetic songs (resampled to FS by the player)
FS = 16000
DUR = 3.0
N = int(SR * DUR)


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class BoardBusy(LookupError):
    pass


class Ring:
    def __init__(self, clock, fs=FS, ring_ms=500, drain_while_muted=True):
        self.clock, self.fs, self.cap = clock, fs, int(ring_ms * fs / 1000)
        self.drain_while_muted = drain_while_muted
        self.buf = np.zeros(0, np.int16)
        self.open = False
        self.muted = False
        self.played = 0
        self.underruns = 0
        self.overflows = 0
        self.max_level = 0
        self.out = []                 # (clock time, samples) as played; silence on underrun is not recorded
        self.ctrl = []
        self.t = clock()
        self.fail_write = None
        self.dry = False              # currently in an underrun episode
        self.writes = 0
        self.write_times = []
        self.primed = False

    def hello(self):
        return {"ver": "fake", "cap": {"spk"}, "spk_fs": self.fs}

    def spk_ctrl(self, cmd, gain=None):
        self.advance()
        self.ctrl.append(cmd)
        if cmd == "start":
            self.open = True
            self.primed = False
        elif cmd == "stop":
            self.open = False
            self.buf = self.buf[:0]
        elif cmd == "flush":
            self.buf = self.buf[:0]
            self.primed = False

    def spk_write(self, samples):
        self.advance()
        if self.fail_write:
            raise self.fail_write
        assert samples.dtype == np.int16 and samples.ndim == 1
        self.writes += 1
        self.write_times.append(self.clock())
        room = self.cap - len(self.buf)
        if len(samples) > room:
            self.overflows += 1
            samples = samples[:room]
        self.buf = np.concatenate([self.buf, samples])
        self.primed = True
        self.max_level = max(self.max_level, len(self.buf))

    def advance(self):
        now = self.clock()
        n = int(round((now - self.t) * self.fs))
        if n <= 0:
            return
        self.t += n / self.fs
        if not self.open or (self.muted and not self.drain_while_muted):
            return
        take = min(n, len(self.buf))
        if take:
            self.out.append((now, self.buf[:take].copy()))
            self.buf = self.buf[take:]
            self.played += take
            self.dry = False
        if take < n and self.primed:             # silence before the first write after start / flush is not one
            if not self.dry:
                self.underruns += 1
            self.dry = True

    @property
    def level_ms(self):
        return len(self.buf) * 1000.0 / self.fs

    def report(self):
        self.advance()
        return {"kind": "spk", "level_ms": self.level_ms, "played": self.played, "underruns": self.underruns,
                "muted": self.muted, "gain": 0, "open": self.open}

    def audio(self):
        return np.concatenate([x for _, x in self.out]) if self.out else np.zeros(0, np.int16)


def write(path, y):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, SR, subtype="PCM_16", format="FLAC")


def make_bundle(root):
    """song s1: orig (vocal ramp 0 -> 0.8, voice_a constant 0.2, acc const 0.05 stereo, amb unaligned 1 s,
    rain 0.25 s) and night (tempo_ratio 0.5: twice as long, the same ramp)."""
    a = root / "audio" / "s1"
    t = np.arange(N) / N
    write(a / "orig" / "vocal_orig.flac", (0.8 * t).astype(np.float32))
    write(a / "orig" / "vocal_voice_a.flac", np.full(N, 0.2, np.float32))
    write(a / "orig" / "acc_orig.flac", np.full((N, 2), 0.05, np.float32))
    write(a / "orig" / "acc_amb.flac", np.tile(np.linspace(-0.3, 0.3, SR, dtype=np.float32), 1))
    write(a / "orig" / "layer_rain.flac", np.full(SR // 4, 0.01, np.float32))
    t2 = np.arange(2 * N) / (2 * N)
    write(a / "night" / "vocal_orig.flac", (0.8 * t2).astype(np.float32))
    write(a / "night" / "acc_orig.flac", np.full((2 * N, 2), 0.05, np.float32))

    def tb(tid, ratio, frames, vocals, accs, layers=()):
        return {"id": tid, "tempo_ratio": ratio, "frames": frames, "duration_s": frames / SR, "gain_db": 0.0,
                "vocals": [{"id": v, "kind": "original", "file": f"audio/s1/{tid}/vocal_{v}.flac"} for v in vocals],
                "accompaniments": [dict({"id": x, "file": f"audio/s1/{tid}/acc_{x}.flac"}, **extra)
                                   for x, extra in accs],
                "layers": [{"id": "rain", "file": f"audio/s1/{tid}/layer_rain.flac", "loop": True} for _ in layers]}
    song = {"id": "s1", "title": "S1", "timebases": [
        tb("orig", 1.0, N, ["orig", "voice_a"], [("orig", {"aligned": True}),
                                                 ("amb", {"aligned": False, "duration_s": 1.0})], ["rain"]),
        tb("night", 0.5, 2 * N, ["orig"], [("orig", {"aligned": True})])]}
    b = {"schema": 1, "revision": 1, "sr": SR, "songs": [song]}
    (root / "bundle.json").write_text(json.dumps(b))
    return b


class Catalog:
    def __init__(self, root, b):
        self.root, self.bundle = root, b

    def file(self, song_id, rel):
        return self.root / rel


class Rig:
    def __init__(self, test, **kw):
        self.clock = Clock()
        self.ring = Ring(self.clock, **{k: v for k, v in kw.items() if k in ("ring_ms", "drain_while_muted")})
        self.busy_until = None
        self.gone = False
        self.reporting = True
        self.p = va.BoardPlayer(self.get_link, test.cat, clock=self.clock, threaded=False,
                                **{k: v for k, v in kw.items() if k in ("highpass_hz", "spk_fs", "headroom_db")})
        self.levels = []
        self.next_report = self.clock()

    @contextlib.contextmanager
    def _cm(self):
        yield self.ring

    def get_link(self):
        if self.gone:
            raise LookupError("no board connected to /verify")
        if self.busy_until is not None and self.clock() < self.busy_until:
            raise BoardBusy("busy")
        return self._cm()

    def run(self, seconds, dt=0.01):
        end = self.clock.t + seconds
        alive = True
        while self.clock.t < end - 1e-9:
            self.clock.t += dt
            self.ring.advance()
            if self.reporting and self.clock.t >= self.next_report - 1e-9:
                self.p.on_spk(self.ring.report())
                self.next_report = self.clock.t + 0.05
            alive = self.p.step()
            self.levels.append((self.clock.t, self.ring.level_ms))
            if not alive:
                break
        return alive


def value_at(ring, headroom_db=va.HEADROOM_DB):
    """The played stream back in float (undo the int16 scaling)."""
    g = 32767.0 * 10 ** (-headroom_db / 20.0)
    return ring.audio().astype(np.float64) / g


class TestHelpers(unittest.TestCase):
    def test_int16_limits(self):
        pcm, clipped = va.to_int16(np.array([2.0, -2.0, 0.5, 0.0, 1.0, -1.0, np.nan]), headroom_db=1.0)
        self.assertEqual(pcm.dtype, np.int16)
        self.assertEqual(int(pcm[0]), 32767)
        self.assertEqual(int(pcm[1]), -32767)           # clipped, never wrapped to a positive value
        self.assertEqual(clipped, 2)
        self.assertAlmostEqual(int(pcm[2]), round(0.5 * 32767 * 10 ** (-1 / 20)), delta=1)
        self.assertLess(int(pcm[4]), 32767)              # full scale keeps 1 dB of headroom
        self.assertEqual(int(pcm[6]), 0)
        pcm, clipped = va.to_int16(np.array([1e9, -1e9]), headroom_db=0.0)
        self.assertEqual(pcm.tolist(), [32767, -32767])

    def test_mono_resample_highpass(self):
        t = np.arange(44100) / 44100
        st = np.stack([np.sin(2 * np.pi * 1000 * t), np.sin(2 * np.pi * 1000 * t)], 1).astype(np.float32)
        m = va.to_mono(st)
        self.assertAlmostEqual(float(np.max(np.abs(m))), 1.0, places=3)     # (L + R) / 2: centred stays at level
        y = va.resample(m, 44100, 16000)
        self.assertEqual(len(y), 16000)
        self.assertAlmostEqual(float(np.sqrt(np.mean(y[1000:-1000] ** 2))), 1 / np.sqrt(2), places=2)
        hi = va.resample(np.sin(2 * np.pi * 10000 * t).astype(np.float32), 44100, 16000)   # above 8 kHz Nyquist
        self.assertLess(float(np.sqrt(np.mean(hi[1000:-1000] ** 2))), 0.01)            # filtered, not aliased
        lo = va.highpass(np.sin(2 * np.pi * 30 * np.arange(16000) / 16000), 16000, 100)
        mid = va.highpass(np.sin(2 * np.pi * 1000 * np.arange(16000) / 16000), 16000, 100)
        self.assertLess(float(np.max(np.abs(lo[2000:-2000]))), 0.12)
        self.assertGreater(float(np.max(np.abs(mid[2000:-2000]))), 0.98)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.cat = Catalog(root, make_bundle(root))

    def tearDown(self):
        self.tmp.cleanup()

    def rig(self, **kw):
        kw.setdefault("highpass_hz", None)
        r = Rig(self, **kw)
        r.p.load("s1")
        r.p.set_recipe({"timebase": "orig", "vocal": "orig", "accompaniment": "orig", "rain": False})
        return r


class TestPacing(Base):
    def test_steady_state_no_underrun(self):
        r = self.rig()
        r.p.play()
        self.assertTrue(r.run(5.0))
        st = r.p.status()
        self.assertIsNone(st["error"])
        self.assertEqual(r.ring.underruns, 0)
        self.assertEqual(r.ring.overflows, 0)
        late = [lv for t, lv in r.levels if t > r.clock.t - 4.0]
        self.assertGreater(min(late), 60.0)
        self.assertLess(max(late), va.CEIL_MS)
        self.assertLessEqual(r.ring.max_level * 1000 / FS, va.CEIL_MS + 1)
        self.assertEqual(st["spk_fs"], FS)                       # from hello(), not assumed
        self.assertAlmostEqual(st["position_s"], 5.0 - 3.0, delta=0.08)   # looped once: what was played
        self.assertGreater(st["latency_ms"], 50)
        self.assertEqual(r.ring.ctrl[:1], ["start"])

    def test_recovery_after_stall(self):
        r = self.rig()
        r.p.play()
        r.run(1.0)
        r.reporting = False                                      # the board goes quiet for 1.2 s
        t_last = r.clock.t
        r.run(1.2)
        late = [t for t in r.ring.write_times if t > t_last + va.STALE_HOLD_S + 0.03]
        self.assertEqual(late, [])                               # held after STALE_HOLD_S: not paced by the clock
        self.assertGreaterEqual(r.ring.underruns, 1)             # the ring ran dry meanwhile
        self.assertIsNone(r.p.status()["error"])
        r.reporting = True
        r.next_report = r.clock.t
        u = r.ring.underruns
        r.run(2.0)
        self.assertEqual(r.ring.underruns, u)                    # recovered, no new underrun
        self.assertGreater(min(lv for t, lv in r.levels if t > r.clock.t - 1.5), 60.0)

    def test_stop_when_board_stops_reporting(self):
        r = self.rig()
        r.p.play()
        r.run(0.5)
        r.reporting = False
        alive = r.run(5.0)
        self.assertFalse(alive)
        st = r.p.status()
        self.assertIn("no spk reports", st["error"])
        self.assertFalse(st["playing"])
        w = r.ring.writes
        self.assertFalse(r.p.step())                             # stopped: no busy loop, nothing sent
        self.assertEqual(r.ring.writes, w)

    def test_hold_while_muted(self):
        r = self.rig()
        r.p.play()
        r.run(1.0)
        r.ring.muted = True
        r.run(0.1)
        hold = r.p.status()["position_s"]
        w = r.ring.writes
        r.run(1.5)
        self.assertEqual(r.ring.writes, w)                       # nothing sent while recording
        self.assertTrue(r.p.status()["muted"])
        self.assertAlmostEqual(r.p.status()["position_s"], hold, delta=1e-6)
        n_before = len(r.ring.audio())
        r.ring.muted = False
        r.run(0.6)
        self.assertIn("flush", r.ring.ctrl)
        # resumed from the held position: the vocal ramp value right after the restart (past the 10 ms fade-in)
        v = value_at(r.ring)[n_before:]
        resumed = v[int(0.02 * FS)] - 0.05                       # minus the constant accompaniment
        self.assertAlmostEqual(resumed / 0.8 * DUR, hold, delta=0.06)
        self.assertAlmostEqual(r.p.status()["position_s"], hold + 0.6, delta=0.04)   # what was played

    def test_muted_board_that_keeps_the_ring(self):
        r = self.rig(drain_while_muted=False)
        r.p.play()
        r.run(1.0)
        r.ring.muted = True
        r.run(1.0)
        r.ring.muted = False
        r.run(1.0)
        self.assertIsNone(r.p.status()["error"])
        self.assertEqual(r.ring.overflows, 0)

    def test_link_error_stops(self):
        r = self.rig()
        r.p.play()
        r.run(0.5)
        r.ring.fail_write = OSError("serial port gone")
        self.assertFalse(r.run(0.5))
        st = r.p.status()
        self.assertIn("link error in spk_write", st["error"])
        self.assertIn("serial port gone", st["error"])
        self.assertFalse(st["playing"])

    def test_no_board(self):
        r = self.rig()
        r.gone = True
        r.p.play()
        self.assertFalse(r.run(0.1))
        self.assertIn("no board", r.p.status()["error"])
        r.gone = False                                           # play() after an error starts again cleanly
        r.p.play()
        self.assertTrue(r.run(1.0))
        self.assertIsNone(r.p.status()["error"])
        self.assertGreater(r.ring.writes, 3)

    def test_busy_link(self):
        r = self.rig()
        r.p.play()
        r.run(0.5)
        r.busy_until = r.clock.t + 1.0
        self.assertTrue(r.run(2.0))                              # waited out
        self.assertIsNone(r.p.status()["error"])
        r.busy_until = r.clock.t + 10.0
        self.assertFalse(r.run(5.0))
        self.assertIn("busy", r.p.status()["error"])

    def test_pause_play_keeps_position(self):
        r = self.rig()
        r.p.play()
        r.run(1.2)
        r.p.pause()
        r.run(0.05)
        self.assertEqual(r.ring.ctrl[-2:], ["flush", "stop"])
        p = r.p.status()["position_s"]
        self.assertAlmostEqual(p, 1.2, delta=0.1)
        r.run(1.0)
        self.assertEqual(r.p.status()["position_s"], p)
        r.p.play()
        n0 = len(r.ring.audio())
        r.run(0.5)
        v = value_at(r.ring)[n0:]
        self.assertAlmostEqual((v[int(0.02 * FS)] - 0.05) / 0.8 * DUR, p, delta=0.03)

    def test_public_methods_never_touch_the_link(self):
        r = self.rig()
        r.gone = True                                            # any link use would raise
        r.p.play()
        r.p.set_recipe({"timebase": "night", "vocal": "orig", "accompaniment": "orig"})
        r.p.seek(1.0)
        r.p.pause()
        r.p.status()
        r.p.close()

    def test_cpu_share_of_the_sender_thread(self):
        """Real time, 3 s: the threaded player against the fake ring; a reporter thread plays the board."""
        clock = time.monotonic
        ring = Ring(clock)

        @contextlib.contextmanager
        def cm():
            yield ring
        lock = threading.Lock()

        def get_link():
            @contextlib.contextmanager
            def locked():
                with lock:
                    yield ring
            return locked()
        p = va.BoardPlayer(get_link, self.cat, clock=clock)      # high-pass on (default), threaded
        stop = threading.Event()

        def board():
            while not stop.is_set():
                with lock:
                    ev = ring.report()
                p.on_spk(ev)
                stop.wait(0.05)
        th = threading.Thread(target=board, daemon=True)
        th.start()
        p.load("s1")
        p.set_recipe({"timebase": "orig", "vocal": "orig", "accompaniment": "orig", "rain": True})
        p.play()
        t0 = time.monotonic()
        stop.wait(3.0)
        wall = time.monotonic() - t0
        st = p.status()
        p.close()
        stop.set()
        th.join(1)
        share = p.cpu_s / wall
        print(f"\n  sender thread CPU {100 * share:.2f} % of one core over {wall:.1f} s, {p.writes} writes, "
              f"{ring.underruns} underruns after the start, load {st['load_s']} s")
        self.assertIsNone(st["error"])
        self.assertLessEqual(ring.underruns, 2)                 # real time on a busy Mac: a measurement, loose
        self.assertLess(share, 0.5)


class TestMix(Base):
    def test_voice_crossfade_equal_power(self):
        r = self.rig()
        r.p.play()
        r.run(0.5)
        queued = r.ring.level_ms
        r.p.set_recipe({"timebase": "orig", "vocal": "voice_a", "accompaniment": "orig"})
        st = r.p.status()
        self.assertGreater(st["latency_ms"], 50)                 # heard one ring later, and the status says so
        self.assertAlmostEqual(st["latency_ms"], queued, delta=25)
        r.run(0.01)
        n0 = r.p._epoch[0]                                       # stream frame where the crossfade starts
        r.run(0.8)
        v = value_at(r.ring)
        xf = int(va.XF_S * FS)
        i = np.arange(-160, xf + 400)
        th = np.pi / 2 * np.clip(i / xf, 0, 1)
        ramp = 0.8 * (n0 + i) / (DUR * FS)                       # orig vocal: the ramp (no wrap in this window)
        expect = 0.05 + np.where(i < 0, ramp, ramp * np.cos(th) + 0.2 * np.sin(th))
        got = v[n0 - 160:n0 + xf + 400]
        self.assertLess(float(np.max(np.abs(got - expect))), 2e-3)          # equal-power cos / sin over 80 ms
        self.assertLess(float(np.max(np.abs(np.diff(got)))), 0.01)          # no step anywhere: no click

    def test_two_switches_inside_one_crossfade(self):
        r = self.rig()
        r.p.play()
        r.run(0.5)
        r.p.set_recipe({"timebase": "orig", "vocal": "voice_a", "accompaniment": "orig"})
        r.run(0.03)
        r.p.set_recipe({"timebase": "orig", "vocal": "orig", "accompaniment": "orig"})     # back, mid-fade
        r.run(0.02)
        r.p.set_recipe({"timebase": "night", "vocal": "orig", "accompaniment": "orig"})    # and a jump
        r.run(1.0)
        v = value_at(r.ring)
        self.assertLess(float(np.max(np.abs(np.diff(v)))), 0.01)          # no step: no click
        self.assertLess(float(np.max(v)), 0.05 * 1.5 + 0.25 * 1.5)         # nothing doubled
        self.assertIsNone(r.p.status()["error"])
        self.assertEqual(len(r.p._sources), 1)                             # the faded sources are gone

    def test_timebase_change_maps_position(self):
        r = self.rig()
        r.p.play()
        r.run(1.0)
        p_before = r.p.status()["position_s"]
        r.p.set_recipe({"timebase": "night", "vocal": "orig", "accompaniment": "orig"})
        p_after = r.p.status()["position_s"]
        self.assertAlmostEqual(p_after, p_before * 1.0 / 0.5, delta=0.02)   # S sees the mapped position at once
        r.p.seek(p_before - 0.08)                                # S's _player_sync with its stale (older) position
        self.assertAlmostEqual(r.p.status()["position_s"], p_after, delta=0.02)      # ignored: mapped stands
        n0 = len(r.ring.audio())
        r.run(1.0)
        st = r.p.status()
        self.assertEqual(st["recipe"]["timebase"], "night")
        self.assertAlmostEqual(st["duration_s"], 2 * DUR, delta=0.01)
        v = value_at(r.ring)[n0:] - 0.05
        # the ramp is the musical moment (same value in both timebases): continuous through the switch
        self.assertLess(float(np.max(np.abs(np.diff(v)))), 0.01)
        self.assertGreater(st["position_s"], p_after)
        # night plays half as fast: the ramp rises half as fast after the switch
        slope = (v[-1] - v[-FS // 2]) / 0.5
        self.assertAlmostEqual(slope, 0.8 / (2 * DUR), delta=0.02)

    def test_unaligned_plays_alone_and_loops(self):
        r = self.rig()
        r.p.set_recipe({"timebase": "orig", "vocal": "orig", "accompaniment": "orig", "rain": True})
        r.p.play()
        r.run(1.5)
        saved = r.p.status()["position_s"]
        r.p.set_recipe({"timebase": "orig", "vocal": "orig", "accompaniment": "amb", "rain": True})
        r.p.seek(saved - 0.06)                                   # S's stale position: ignored
        st = r.p.status()
        self.assertEqual(st["position_s"], 0.0)
        self.assertEqual(st["loop"], "unaligned")
        self.assertAlmostEqual(st["duration_s"], 1.0, delta=0.01)
        n0 = len(r.ring.audio())
        r.run(3.0)
        v = value_at(r.ring)[n0 + int(0.5 * FS):]
        # alone: the ambient ramp -0.3..0.3 only (no vocal ramp, no accompaniment, no rain), period 1 s
        self.assertLess(float(np.max(v)), 0.31)
        self.assertGreater(float(np.min(v)), -0.31)
        per = FS
        a, b = v[:per], v[per:2 * per]
        self.assertLess(float(np.median(np.abs(a - b))), 1e-3)
        self.assertLess(r.p.status()["position_s"], 1.0)
        # leaving it resumes the song where it was
        p_loop = r.p.status()["position_s"]
        r.p.set_recipe({"timebase": "orig", "vocal": "orig", "accompaniment": "orig"})
        r.p.seek(p_loop - 0.05)                                  # S's stale position (inside the loop): ignored
        self.assertAlmostEqual(r.p.status()["position_s"], saved, delta=0.02)
        n1 = len(r.ring.audio()) + int(r.ring.level_ms * FS / 1000)
        r.run(1.0)
        v = value_at(r.ring)
        k = n1 + int(0.15 * FS)
        self.assertAlmostEqual((v[k] - 0.05) / 0.8 * DUR, saved + 0.15, delta=0.05)

    def test_loop_at_end_fades(self):
        r = self.rig()
        r.p.play()
        r.p.seek(DUR - 0.5)
        r.run(1.2)
        v = value_at(r.ring) - 0.05 * 0                          # vocal ramp + acc, through the wrap
        d = np.abs(np.diff(v))
        self.assertLess(float(np.max(d)), 0.01)                  # faded: no jump from 0.85 to 0.05
        wrap = int(np.argmin(v[int(0.2 * FS):])) + int(0.2 * FS)
        self.assertLess(v[wrap], 0.01)                           # it went through silence
        self.assertLess(r.p.status()["position_s"], 1.0)         # and the position wrapped

    def test_seek_and_status_shape(self):
        r = self.rig()
        r.p.seek(2.0)
        st = r.p.status()
        for k in ("playing", "position_s", "duration_s", "level_ms", "underruns", "muted", "error", "latency_ms"):
            self.assertIn(k, st)
        self.assertEqual(st["position_s"], 2.0)
        json.dumps(st)
        r.p.play()
        r.run(0.5)
        self.assertAlmostEqual(r.p.status()["position_s"], 2.5, delta=0.03)   # played, not sent

    def test_highpass_default_on_and_memory(self):
        r = Rig(self)                                            # default: high-pass on
        r.p.load("s1")
        r.p.play()
        r.run(0.5)
        self.assertEqual(r.p.status()["highpass_hz"], va.HIGHPASS_HZ)
        cache = r.p._cache
        self.assertTrue(all(y.dtype == np.float32 and y.ndim == 1 for y in cache.values()))
        self.assertEqual(r.p._cache_key[:2], ("s1", "orig"))
        r.p.set_recipe({"timebase": "night", "vocal": "orig", "accompaniment": "orig"})
        r.run(0.5)
        self.assertEqual(r.p._cache_key[:2], ("s1", "night"))       # the previous timebase's stems are dropped
        self.assertEqual(set(k for k in r.p._cache), {("v", "orig"), ("a", "orig")})
        self.assertEqual(len(r.p._cache[("v", "orig")]), 2 * N * FS // SR)

    def test_new_take_under_the_same_id_reloads(self):
        r = self.rig()
        r.p.play()
        r.run(0.5)
        song = dict(self.cat.bundle["songs"][0], stamp="take2")
        tb = dict(song["timebases"][0])
        tb["vocals"] = [dict(tb["vocals"][1], id="orig")]       # the new take's "orig" is another file
        song["timebases"] = [tb] + song["timebases"][1:]
        self.cat.bundle = dict(self.cat.bundle, songs=[song])
        r.p.set_recipe({"timebase": "orig", "vocal": "orig", "accompaniment": "orig"})   # S: no load() again
        self.assertTrue(r.p.status()["loading"])
        r.run(1.0)
        v = value_at(r.ring)
        self.assertAlmostEqual(float(v[-100]), 0.25, delta=0.003)  # constant 0.2 + accompaniment 0.05
        self.assertIsNone(r.p.status()["error"])

    def test_plays_a_rendered_take(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_verify_render import make_bank, take
        from duet_host import verify_render
        root = Path(self.tmp.name)
        bank = make_bank(root / "bank")
        out = root / "rec"
        entry = verify_render.render_recorded(take([60, 64, 67, 72, 67, 64, 60]), out_dir=out, bank_dir=bank)
        cat = Catalog(out, {"songs": [dict(entry, id="recorded", stamp="x")]})
        clock = Clock()
        ring = Ring(clock)

        @contextlib.contextmanager
        def cm():
            yield ring
        p = va.BoardPlayer(lambda: cm(), cat, clock=clock, threaded=False)
        p.load("recorded")
        p.set_recipe({"timebase": "orig", "vocal": "orig", "accompaniment": "piano_cello", "rain": True})
        self.assertEqual(p.status()["recipe"]["rain"], False)    # no rain layer: the recipe is fitted
        p.play()
        nxt = clock.t
        for _ in range(200):
            clock.t += 0.01
            ring.advance()
            if clock.t >= nxt:
                p.on_spk(ring.report())
                nxt = clock.t + 0.05
            self.assertTrue(p.step())
        self.assertGreater(float(np.max(np.abs(ring.audio()))), 1000)
        self.assertEqual(ring.underruns, 0)
        self.assertAlmostEqual(p.status()["duration_s"], entry["timebases"][0]["duration_s"], delta=0.01)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=1, exit=True)
