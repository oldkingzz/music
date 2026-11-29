"""Tests of the /verify HTTP API and its board thread through the REAL panel server (webapp.serve ->
ThreadingHTTPServer) on an ephemeral port of 127.0.0.1, with a FAKE link that implements VERIFY_CONTRACT.md section 3
(events queue included) plus the take mode the panel already uses. Plain unittest.

    cd host && $PY tests/test_verify_api.py

Nothing real is used: webapp.Link is replaced by a factory that hands out the fake link (no serial port, no
simulator); the songs folder is a temporary one holding the small synthetic bundle of test_product_bundle; the state
folder is temporary; weather is a stand-in; the audio engine is a stand-in that writes a few kB of FLAC into the
temporary songs folder. The real runs/verify_* files are checked to be untouched. Uses http.client (this Mac's
shells export HTTP_PROXY).
"""
import collections
import datetime as dt
import http.client
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
ROOT = HOST.parent
sys.path.insert(0, str(HOST))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from duet_host import proto, runlog, verify_engine, webapp  # noqa: E402
from duet_host.clips import ClipStore  # noqa: E402
from test_product_bundle import make_bundle  # noqa: E402
from test_product_context import RAW  # noqa: E402

TZ = dt.timezone(dt.timedelta(hours=-5))
STAMP = "20261128_180000_r1"
CAP_S1 = {"btn", "oled", "rgb"}
NOTES = [(60, 100, 500), (64, 600, 1000), (67, 1100, 1500), (72, 1600, 2400)]


def real_state():
    pats = list((ROOT / "runs").glob("verify_*.json")) + list((ROOT / "runs").glob("verify_*.log"))
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in pats}


# ------------------------------------------------------------------------------------------------ the fake link
class FakeLink:
    """Section 3 of the contract plus take mode. The test drives the "board" with press(); the take mode answers
    TAKE_CTRL like duet_live 0.5.0 and sends the take's notes as LIVE_NOTE events."""
    kind = "sim"

    def __init__(self, cap=CAP_S1, spk_fs=None, port="fake-sim", kind="sim", settings=True):
        self.port = port
        self.kind = kind
        self.volume = 30
        if not settings:
            self.take_settings = None
        self.cap = set(cap)
        self.spk_fs = spk_fs
        self.error = None
        self.logs = collections.deque()
        self.take_states, self.live_notes = collections.deque(), collections.deque()
        self.live_states, self.mic_hops = collections.deque(), collections.deque()
        self.ev = collections.deque()
        self.calls = []
        self.beats = 0
        self.screen, self.breathe, self.colour = None, None, None
        self.gain = None
        self.state, self.notes, self.seq = 0, 0, 0
        self.lock = threading.Lock()
        self.closed = False

    def _call(self, name, *a):
        if self.error:
            raise webapp.LinkError(f"link is down: {self.error}")
        with self.lock:
            self.calls.append((name,) + a)

    def hello(self, timeout=1.0):
        return {"fw": "duet_live", "ver": "0.7.0-s1", "proto": "2", "live": "1", "take": "2", "cap": set(self.cap),
                "spk_fs": self.spk_fs, "_rtt_us": 10.0}

    def stats(self):
        return {"kind": self.kind, "port": self.port, "error": self.error}

    def close(self):
        self.closed = True

    # section 3
    def host_beat(self):
        self._call("host_beat")
        self.beats += 1
        return True

    def oled_text(self, lines, breathe=False, ttl_s=5.0):
        self._call("oled_text", tuple(lines), breathe, ttl_s)
        self.screen, self.breathe = [str(x)[:21] for x in lines], breathe
        return self.board_state()

    def rgb(self, r, g, b, mode="steady", ttl_s=5.0):
        self._call("rgb", r, g, b, mode, ttl_s)
        self.colour = (r, g, b, mode)
        return self.board_state()

    def board_state(self, timeout=1.0):
        self._call("board_state")
        return {"host_present": self.beats > 0, "screen_source": "host" if self.screen else "own",
                "screen_lines": self.screen or [], "rgb_mode": self.colour[3] if self.colour else "off",
                "rgb_target": list(self.colour[:3]) if self.colour else [0, 0, 0], "take_state": self.state,
                "seq": 1, "rtt_us": 5.0}

    def spk_ctrl(self, cmd, gain=None):
        if "spk" not in self.cap:
            raise webapp.LinkError("no spk")
        self._call("spk_ctrl", cmd, gain)
        if cmd == "gain":
            self.gain = gain

    def spk_write(self, samples):
        self._call("spk_write", len(samples))

    def events(self):
        out = []
        while self.ev:
            out.append(self.ev.popleft())
        return out

    # the panel's existing calls
    def configure(self, plugin, tonic, M, K=0, pos=(), timeout=1.0):
        self._call("configure", plugin)
        return {"status": 0}

    def live_ctrl(self, **kw):
        self._call("live_ctrl")
        return {"listen": False, "sing": False, "mic_up": False, "spk_up": False, "error": False, "hops": 0,
                "reply": True}

    def live_clear(self):
        self.live_notes.clear()
        self.live_states.clear()
        self.mic_hops.clear()

    def take_settings(self, volume=None, transpose=None, tempo=None, timeout=1.0):
        self._call("take_settings", volume, transpose, tempo)
        if volume is not None:
            self.volume = max(0, min(100, int(volume)))
        return self._ts(True)

    def _ts(self, reply, button=False, result=1):
        return {"state": self.state, "state_name": proto.TS_NAMES[self.state], "result": result,
                "result_name": proto.TR_NAMES[result], "notes": self.notes, "raw_notes": self.notes, "pos_ms": 0,
                "dur_ms": 0, "volume": self.volume, "fake": True, "melody": True, "harmony": True, "button": button,
                "reply": reply, "transpose": 0, "tempo": 100, "seq": 0, "rx_time": time.monotonic()}

    def _sing_take(self):
        for i, (m, a, b) in enumerate(NOTES):
            for kind, t in ((proto.LN_HEARD_ON, a), (proto.LN_HEARD_OFF, b)):
                self.seq = (self.seq + 1) & 0xFF
                self.live_notes.append({"seq": self.seq, "kind": kind, "kind_name": "x", "midi": m, "vel": 90,
                                        "flags": 0, "fake": True, "from_host": False, "take": True, "t_ms": t,
                                        "rx_time": time.monotonic()})
        self.notes = len(NOTES)

    def take_ctrl(self, cmd, timeout=1.0, **kw):
        self._call("take_ctrl", cmd, kw.get("transpose", 0), kw.get("tempo", 100))
        if cmd == proto.TK_CMD_START:
            self.state, self.notes = 1, 0
        elif cmd == proto.TK_CMD_STOP_PLAY and self.state == 1:
            self._sing_take()
            self.state = 2
        elif cmd == proto.TK_CMD_STOP and self.state == 1:
            self._sing_take()
            self.state = 0
        elif cmd == proto.TK_CMD_PLAY:
            self.state = 2 if self.notes else 0
        elif cmd == proto.TK_CMD_STOP_PLAYBACK and self.state == 2:
            self.state = 0
        return self._ts(True)

    # the test's hand on the board
    def press(self, gesture, immediate=False, host_present=True, abortive=False):
        """The board's own button: single acts by itself (like the firmware), the others are only reported.
        abortive: a stop of a recording under 700 ms with no note: the board keeps the previous take (result kept)."""
        if gesture == "single" and abortive and self.state == 1:
            self.state = 0
            self.notes = self.kept_notes
            self.take_states.append(self._ts(False, button=True, result=proto.TR_KEPT))
            self.ev.append({"kind": "button", "event": "button", "gesture": "single", "immediate": True,
                            "host_present": host_present, "acted": True, "kept": True, "t_ms": 1234})
            return
        if gesture == "single":
            self.kept_notes = self.notes
            if self.state == 0:
                self.state, self.notes = 1, 0
            elif self.state == 1:
                self._sing_take()
                self.state = 2
            else:
                self.state = 0
            self.take_states.append(self._ts(False, button=True))
        self.ev.append({"kind": "button", "event": "button", "gesture": gesture, "immediate": immediate,
                        "host_present": host_present, "acted": gesture == "single", "t_ms": 1234})

    def take_cmds(self):
        with self.lock:
            return [c[1] for c in self.calls if c[0] == "take_ctrl" and c[1] != proto.TK_CMD_QUERY]


class Factory:
    """Stands in for webapp.Link: Link.open(target) hands out the next fake link; 'auto' can be made to fail."""

    def __init__(self):
        self.next = None
        self.opened = []
        self.fail = None

    def open(self, target):
        self.opened.append(target)
        if self.fail:
            raise webapp.LinkError(self.fail)
        lk, self.next = self.next or FakeLink(), None
        return lk


class FakeEngine:
    """The audio engine stand-in: BoardPlayer records calls; render writes a bundle-shaped recorded song."""

    class Player:
        made = []

        def __init__(self, get_link, bundle, clock=time.monotonic):
            self.get_link, self.bundle, self.calls, self.pos, self.on = get_link, bundle, [], 0.0, False
            FakeEngine.Player.made.append(self)

        def load(self, sid):
            self.sid = sid
            self.calls.append(("load", sid))

        def set_recipe(self, r):
            old = getattr(self, "recipe", None)
            if old and old["timebase"] != r["timebase"]:     # maps the position like A's BoardPlayer
                song = self.bundle.song(self.sid)
                ratio = {tb["id"]: tb.get("tempo_ratio", 1.0) for tb in song["timebases"]}
                self.pos = self.pos * ratio[old["timebase"]] / ratio[r["timebase"]]
            self.recipe = dict(r)
            self.calls.append(("recipe", r["accompaniment"]))

        def play(self):
            self.on = True
            self.calls.append(("play",))

        def pause(self):
            self.on = False
            self.calls.append(("pause",))

        def seek(self, s):
            self.pos = s
            self.calls.append(("seek", round(s, 2)))

        def status(self):
            return {"playing": self.on, "position_s": self.pos, "duration_s": 2.0, "level_ms": 200.0, "underruns": 0,
                    "muted": False, "error": None}

        def close(self):
            self.calls.append(("close",))

    @staticmethod
    def render(notes, tonic=None, bpm=None, out_dir=None):
        out_dir = Path(out_dir)
        sr, n = 16000, 32000
        for rel in ("vocals/orig.flac", "accompaniment/piano_cello.flac"):
            (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_dir / rel), np.zeros(n, dtype=np.float32), sr)
        FakeEngine.rendered = notes
        return {"id": "rec_x", "title": "recorded", "sr": sr, "key": "C major", "bpm": 96,
                "analysis": {"chords": [{"label": "C"}, {"label": "G"}]},
                "timebases": [{"id": "orig", "tempo_ratio": 1.0, "frames": n, "duration_s": n / sr,
                               "vocals": [{"id": "orig", "kind": "synth", "file": "vocals/orig.flac"}],
                               "accompaniments": [{"id": "piano_cello", "file": "accompaniment/piano_cello.flac"}]}]}


def stub_loader():
    return verify_engine.Engine(None, None, "no engine (test stub)")


def fake_loader():
    return verify_engine.Engine(FakeEngine.Player, FakeEngine.render, "fake engine (test)")


# ------------------------------------------------------------------------------------------------ helpers
class Http:
    def __init__(self, port):
        self.port = port

    def req(self, method, path, body=None, timeout=30):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            hdr = {}
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
                hdr = {"Content-Type": "application/json"}
            c.request(method, path, body=body, headers=hdr)
            r = c.getresponse()
            return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
        finally:
            c.close()

    def json(self, method, path, body=None, timeout=30):
        st, h, data = self.req(method, path, body, timeout)
        assert h["content-type"].startswith("application/json"), (path, h, data[:200])
        return st, json.loads(data)


class Clock:
    def __init__(self):
        self.t = dt.datetime(2026, 11, 28, 22, 15, tzinfo=TZ)

    def __call__(self):
        return self.t


def wait_until(pred, timeout=5.0, step=0.02):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = pred()
        if v:
            return v
        time.sleep(step)
    return pred()


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real_before = real_state()
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.old_runs = runlog.RUNS
        runlog.RUNS = tmp / "oldruns"
        cls.songs = tmp / "songs"
        make_bundle(cls.songs / "bundle" / STAMP)
        cls.old_link = webapp.Link
        cls.factory = Factory()
        webapp.Link = cls.factory

    @classmethod
    def tearDownClass(cls):
        webapp.Link = cls.old_link
        runlog.RUNS = cls.old_runs
        cls.tmp.cleanup()
        assert real_state() == cls.real_before, "the real runs/verify_* files changed"

    def setUp(self):
        tmp = Path(self.tmp.name)
        self.runs = Path(tempfile.mkdtemp(dir=tmp))
        app = webapp.App(store=ClipStore(tmp / "clips"))
        app.verify_runs = self.runs
        app.product_runs = self.runs
        app.product_songs = self.songs
        app.product_clock = Clock()
        self.weather_ok = False
        app.product_weather_fetch = self._weather
        app.product_idle_reader = lambda: 1.0
        # the stub (engine "not_available") unless a test class names another: A's real engine is tested by A
        app.verify_engine_loader = getattr(self, "loader", None) or stub_loader
        self.app = app
        self.prev = webapp.Handler.app
        self.srv = webapp.serve(0, app)
        self.th = threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.th.start()
        self.h = Http(self.srv.server_address[1])

    def _weather(self, lat, lon, timeout):
        if not self.weather_ok:
            raise OSError("offline (test)")
        return RAW

    def tearDown(self):
        try:
            self.h.json("POST", "/api/verify/connect", {"target": "none"})
        except Exception:                          # noqa: BLE001
            pass
        self.srv.shutdown()
        self.srv.server_close()
        self.th.join(timeout=5)
        webapp.Handler.app = self.prev

    def state(self, since=-1, wait=0):
        st, s = self.h.json("GET", f"/api/verify/state?since={since}&wait={wait}")
        self.assertEqual(st, 200, s)
        return s

    def connect(self, lk=None, target="sim-live"):
        self.lk = lk or FakeLink()
        self.factory.next = self.lk
        st, r = self.h.json("POST", "/api/verify/connect", {"target": target})
        self.assertEqual(st, 200, r)
        self.assertTrue(r["ok"], r)
        return r

    def post(self, path, body):
        return self.h.json("POST", path, body)


# ------------------------------------------------------------------------------------------------ tests
class TestVerifyApi(Base):
    def test_state_before_connect(self):
        opened = len(self.factory.opened)
        s = self.state()
        self.assertFalse(s["board"]["connected"])
        self.assertEqual(s["board"]["reason"], "not connected yet")
        self.assertEqual(s["source"], "test_song")
        self.assertEqual(s["audio"]["engine"], "not_available")
        self.assertEqual(s["outputs_available"], ["mac"])
        self.assertEqual([x["id"] for x in s["steps"]["m2"]], ["none", "piano_cello", "orig", "ambient_musicgen"])
        self.assertTrue(s["media"]["vocal_url"].startswith(f"/product/audio/{STAMP}/"))
        self.assertFalse(s["session"]["session"])
        self.assertEqual(len(self.factory.opened), opened)       # reading the state opens nothing
        st, ps = self.h.json("GET", "/api/state")
        self.assertIn("verify", ps)

    def test_connect_starts_session_beats_and_pushes(self):
        r = self.connect()
        self.assertTrue(r["board"]["connected"])
        self.assertTrue(r["board"]["simulator"])
        self.assertEqual(r["board"]["cap"], ["btn", "oled", "rgb"])
        self.assertIn("usb_serial", r["found"])
        self.assertTrue(wait_until(lambda: self.lk.beats >= 2, 3.5))
        self.assertTrue(wait_until(lambda: self.lk.screen == ["M1 ready", "press once: record", "", ""]))
        self.assertEqual(self.lk.colour, (255, 64, 0, "steady"))
        ps = self.h.json("GET", "/api/state")[1]
        self.assertTrue(ps["verify"]["session"])
        s = self.state()
        self.assertTrue(s["board"]["readback"]["host_present"])
        self.assertIn("connected to the simulator", s["log"][0]["what_en"])

    def test_board_gestures_reach_the_page_and_the_screen(self):
        self.connect()
        rev = self.state()["rev"]
        t0 = time.monotonic()
        self.lk.press("double")
        s = self.state(rev, 5)                     # the long poll wakes on the change
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertEqual((s["module"], s["recipe"]["accompaniment"], s["playing"]), (2, "orig", True))
        self.assertEqual(s["log"][0]["cause"], "board")
        self.assertNotIn("simulated", s["log"][0])
        self.assertEqual(s["board"]["last_gesture"]["gesture"], "double")
        self.assertTrue(wait_until(lambda: self.lk.screen and self.lk.screen[0] == "M2 backing"))
        self.assertEqual(self.lk.colour[:3], (0, 40, 255))
        self.lk.press("triple")
        self.assertTrue(wait_until(lambda: self.state()["module"] == 3))
        self.assertEqual(self.state()["recipe"]["vocal"], "voice_a")
        self.lk.press("long")
        self.assertTrue(wait_until(lambda: self.state()["module"] == "cat"))
        self.assertTrue(wait_until(lambda: self.lk.breathe is True))
        self.assertTrue(wait_until(lambda: self.lk.screen[2] == "weather offline"))
        self.assertEqual(self.lk.screen[:2], ["CAT", "22:15 Sat"])
        self.lk.press("many")
        self.assertTrue(wait_until(lambda: "no action" in self.state()["log"][0]["what_en"]))
        self.assertEqual(self.lk.take_cmds(), [])  # none of these moves the take

    def test_single_board_vs_page(self):
        self.connect()
        self.lk.press("single")                    # the board starts recording by itself
        self.assertTrue(wait_until(lambda: self.state()["m1"]["state"] == "recording"))
        self.assertEqual(self.lk.take_cmds(), [], "a board single that acted must not be toggled again")
        s = self.state()
        self.assertTrue(any("the board is recording" in e["what_en"] and e["cause"] == "board" for e in s["log"]))
        self.lk.press("single", immediate=True)    # stop: the board plays it back
        self.assertTrue(wait_until(lambda: self.state()["m1"]["state"] == "playing"))
        self.lk.press("single", immediate=True)
        self.assertTrue(wait_until(lambda: self.state()["m1"]["state"] == "idle"))
        s = self.state()
        self.assertEqual(s["m1"]["notes"], ["C4", "E4", "G4", "C5"])
        self.assertEqual(len(s["m1"]["harmony"]), 4)
        self.assertFalse(s["m1"]["can_send"])      # no audio engine here
        self.assertIn("audio engine", s["m1"]["can_send_why"])
        self.assertEqual(self.lk.take_cmds(), [])
        # the page's single: the server asks the board
        st, r = self.post("/api/verify/gesture", {"gesture": "single", "simulated": True})
        self.assertEqual(st, 200, r)
        self.assertEqual(self.lk.take_cmds(), [proto.TK_CMD_START])
        self.assertTrue(r["simulated"])
        s = self.state()
        self.assertEqual(s["m1"]["state"], "recording")
        self.assertTrue(any(e.get("simulated") and e["cause"] == "page" for e in s["log"]))
        self.assertTrue(any("the board is recording" in e["what_en"] and e["cause"] == "page" for e in s["log"]))
        self.post("/api/verify/gesture", {"gesture": "single"})
        self.assertEqual(self.lk.take_cmds(), [proto.TK_CMD_START, proto.TK_CMD_STOP_PLAY])
        st, r = self.post("/api/verify/intent", {"m1": {"transpose": 2, "tempo": 80, "replay": True}})
        self.assertEqual(st, 200, r)
        with self.lk.lock:
            last = [c for c in self.lk.calls if c[0] == "take_ctrl"][-1]
        self.assertEqual(last[1:], (proto.TK_CMD_PLAY, 2, 80))

    def test_page_single_without_board(self):
        st, r = self.post("/api/verify/gesture", {"gesture": "single", "simulated": True})
        self.assertEqual(st, 200)
        self.assertIn("needs the board", self.state()["log"][0]["what_en"])
        st, r = self.post("/api/verify/gesture", {"gesture": "twice"})
        self.assertEqual(st, 400)

    def test_long_poll(self):
        s = self.state()
        rev = s["rev"]
        t0 = time.monotonic()
        s2 = self.state(rev, 0.6)                  # nothing changes: answers when the wait ends
        self.assertGreaterEqual(time.monotonic() - t0, 0.5)
        self.assertEqual(s2["rev"], rev)
        t0 = time.monotonic()
        self.state(rev - 1, 10)                    # newer already: at once
        self.assertLess(time.monotonic() - t0, 0.5)
        # a long poll does not block other requests (ThreadingHTTPServer, no link lock)
        got = {}
        th = threading.Thread(target=lambda: got.update(s=self.state(rev, 10)))
        th.start()
        time.sleep(0.2)
        t0 = time.monotonic()
        self.post("/api/verify/intent", {"play": True})
        th.join(5)
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertTrue(got["s"]["playing"])
        self.assertEqual(got["s"]["log"][0]["cause"], "page")
        self.assertEqual(self.state()["rev"], rev + 1)
        # a client that goes away ends its long poll
        c = socket.create_connection(("127.0.0.1", self.h.port))
        c.sendall(f"GET /api/verify/state?since={rev + 1}&wait=20 HTTP/1.1\r\nHost: x\r\n\r\n".encode())
        time.sleep(0.2)
        c.close()
        n0 = threading.active_count()
        self.assertTrue(wait_until(lambda: threading.active_count() < n0, 3.0), "the long poll did not end")
        t0 = time.monotonic()
        self.state(rev + 1000, 10)                 # since > rev (the server restarted): at once
        self.assertLess(time.monotonic() - t0, 0.5)
        st, _ = self.h.json("GET", "/api/verify/state?wait=abc")
        self.assertEqual(st, 400)

    def test_dead_link_ends_cleanly(self):
        self.connect()
        self.assertTrue(wait_until(lambda: self.lk.beats >= 1))
        self.lk.error = "OSError: device not configured (unplugged)"
        self.assertTrue(wait_until(lambda: not self.state()["board"]["connected"], 3.0))
        s = self.state()
        self.assertIn("unplugged", s["board"]["reason"])
        self.assertFalse(s["session"]["session"])
        self.assertEqual(s["log"][0]["cause"], "board")

    def test_dev_panel_connect_elsewhere_ends_session(self):
        self.connect()
        self.assertTrue(wait_until(lambda: self.lk.beats >= 1))
        st, r = self.h.json("POST", "/api/link", {"target": "none"})    # /dev's disconnect
        self.assertEqual(st, 200)
        self.assertTrue(wait_until(lambda: not self.state()["board"]["connected"], 3.0))
        self.assertIn("/dev", self.state()["board"]["reason"])

    def test_dev_take_buttons_still_work_during_a_session(self):
        self.connect()
        st, r = self.h.json("POST", "/api/take/start", {"fake": True})
        self.assertEqual(st, 200, r)
        self.assertTrue(wait_until(lambda: self.state()["m1"]["state"] == "recording"))
        st, r = self.h.json("POST", "/api/take/stop", {"play": False})
        self.assertEqual(st, 200, r)
        self.assertTrue(wait_until(lambda: self.state()["m1"]["state"] == "idle"))
        st, cur = self.h.json("GET", "/api/take/current")
        self.assertEqual(len(cur["notes"]), 4)       # /dev still sees the whole take
        self.assertEqual(self.state()["m1"]["notes"], ["C4", "E4", "G4", "C5"])

    def test_auto_that_finds_nothing_says_so(self):
        self.factory.fail = "no board found (looking for USB id 303A:1001). USB serial ports now: none"
        try:
            st, r = self.post("/api/verify/connect", {"target": "auto"})
        finally:
            self.factory.fail = None
        self.assertEqual(st, 200)
        self.assertFalse(r["ok"])
        self.assertIn("no board found", r["error"])
        self.assertIn("simulator_built", r["found"])
        self.assertIn("could not connect", self.state()["board"]["reason"])
        st, r = self.post("/api/verify/connect", {"target": "/dev/cu.x"})
        self.assertEqual(st, 400)

    def test_intents_over_http(self):
        st, r = self.post("/api/verify/intent", {"recipe": {"timebase": "night", "accompaniment": "piano_cello"}})
        self.assertEqual(st, 200, r)
        self.assertEqual(r["state"]["recipe"]["timebase"], "night")
        rev = r["rev"]
        st, r = self.post("/api/verify/intent", {"recipe": {"accompaniment": "nodrums"}})
        self.assertEqual(st, 400)
        self.assertEqual(self.state()["rev"], rev)
        # refused (well-formed, cannot be done now): 200 ok false with the reason in both languages, nothing changed
        for body in ({"output": "board"}, {"spk_gain": 20}, {"m1": {"replay": True}}, {"send_to_m2": True}):
            st, r = self.post("/api/verify/intent", body)
            self.assertEqual((st, r["ok"]), (200, False), (body, r))
            self.assertTrue(r["reason_zh"] and r["reason_en"], r)
        self.assertIn("not available", self.post("/api/verify/intent", {"output": "board"})[1]["reason_en"])
        st, r = self.post("/api/verify/gesture", {"gesture": "single"})
        self.assertEqual((st, r["ok"]), (200, False))
        self.assertIn("needs the board", r["reason_en"])
        st, r = self.post("/api/verify/now", {"position_s": 0.5, "playing": True})
        self.assertEqual(st, 200)
        self.assertAlmostEqual(self.state()["position_s"], 0.5, places=2)
        st, r = self.post("/api/verify/now", {"position_s": "x"})
        self.assertEqual(st, 400)

    def test_cat_trials(self):
        st, r = self.post("/api/verify/intent", {"cat": {"note": True}})
        self.assertEqual(st, 200, r)
        self.assertEqual(r["effects"][0]["count"], 1)
        self.assertTrue((self.runs / "product_day_20261128.json").exists(), list(self.runs.iterdir()))
        st, r = self.post("/api/verify/intent", {"cat": {"slow_start": True}})
        self.assertEqual(r["effects"][0]["mode"], "start")
        self.assertEqual(r["state"]["cat"]["trial"]["what"], "slow_start")
        st, r = self.post("/api/verify/intent", {"cat": {"stop": True}})
        self.assertEqual(r["effects"][0]["mode"], "idle")
        s = self.state()
        self.assertEqual(s["module"], "cat")
        self.assertEqual(s["cat"]["time_text"], "22:15 Sat")

    def test_notes(self):
        st, r = self.post("/api/verify/notes", {"card": "m2", "checks": {"no_click": True, "major_ok": "no"},
                                                "labels": {"no_click": "no click when switching"},
                                                "text": "backing is late"})
        self.assertEqual(st, 200, r)
        p = self.runs / "verify_notes.json"
        before = p.read_bytes()
        for bad in ({"card": "m9"}, {"card": "m1", "checks": []}, {"card": "m1", "checks": {"a b": True}},
                    {"card": "m1", "text": 5}, {"card": "m1"}, {"card": "m1", "checks": {"x": {"y": 1}}}):
            st, r = self.post("/api/verify/notes", bad)
            self.assertEqual(st, 400, bad)
        st, _, _ = self.h.req("POST", "/api/verify/notes", b"{not json")
        self.assertEqual(st, 400)
        self.assertEqual(p.read_bytes(), before, "a bad request changed the notes file")
        self.post("/api/verify/notes", {"card": "m2", "checks": {"level_equal": True}})
        st, d = self.h.json("GET", "/api/verify/notes")
        self.assertEqual(d["cards"]["m2"]["checks"], {"no_click": True, "major_ok": "no", "level_equal": True})
        self.assertEqual(d["cards"]["m2"]["text"], "backing is late")
        st, h, txt = self.h.req("GET", "/api/verify/notes?format=text")
        self.assertTrue(h["content-type"].startswith("text/plain"))
        txt = txt.decode()
        self.assertIn("[m2]", txt)
        self.assertIn("  - [ticked] no click when switching", txt)
        self.assertIn("  - [no] major_ok", txt)
        self.assertIn("note: backing is late", txt)
        self.assertIn("bundle: revision 1", txt)
        self.assertIn("firmware: no board connected now", txt)
        for card in ("[m1]", "[m3]", "[cat]", "[top]"):               # untouched cards are listed too
            self.assertIn(card, txt)
        self.post("/api/verify/notes", {"card": "m2", "checks": {"no_click": False}})
        txt = self.h.req("GET", "/api/verify/notes?format=text")[2].decode()
        self.assertIn("  - [not ticked] no click when switching", txt)
        # an unreadable file is copied aside, never overwritten
        p.write_text("{broken")
        st, r = self.post("/api/verify/notes", {"card": "top", "text": "x"})
        self.assertEqual(st, 200, r)
        asides = list(self.runs.glob("verify_notes.unreadable-*.json"))
        self.assertEqual(len(asides), 1)
        self.assertEqual(asides[0].read_text(), "{broken")
        self.assertEqual(json.loads(p.read_text())["cards"]["top"]["text"], "x")

    def test_clientlog_and_static(self):
        st, r = self.post("/api/verify/clientlog", {"msg": "hello"})
        self.assertEqual((st, r["ok"]), (200, True))
        self.assertIn("hello", (self.runs / "verify_client.log").read_text())
        st, _, _ = self.h.req("GET", "/verify/static/..%2Fverify.html")
        self.assertEqual(st, 404)
        st, _, _ = self.h.req("GET", "/verify/audio/recorded/../x.flac")
        self.assertEqual(st, 404)
        st, _, _ = self.h.req("GET", "/api/verify/nope")
        self.assertEqual(st, 404)


class TestWithEngine(Base):
    loader = staticmethod(fake_loader)

    def test_spk_gain_starts_at_zero_and_board_output(self):
        FakeEngine.Player.made.clear()
        r = self.connect(FakeLink(cap={"btn", "oled", "rgb", "spk"}, spk_fs=16000))
        self.assertEqual(self.lk.gain, 0)
        self.assertEqual(r["board"]["spk_gain"], 0)
        s = self.state()
        self.assertEqual(s["audio"]["engine"], "ready")
        self.assertEqual(s["outputs_available"], ["board", "mac"])
        st, r = self.post("/api/verify/intent", {"spk_gain": 35})
        self.assertEqual(st, 200, r)
        self.assertEqual(self.lk.gain, 35)
        self.post("/api/verify/intent", {"seek_s": 0.6})
        st, r = self.post("/api/verify/intent", {"output": "board"})
        self.assertEqual(st, 200, r)
        pl = FakeEngine.Player.made[-1]
        with pl.get_link() as link:                  # the one accessor: holds the panel's link lock
            self.assertIs(link, self.lk)
            self.assertTrue(self.app.link_lock._is_owned())
        self.lk.press("double")
        self.assertTrue(wait_until(lambda: ("play",) in pl.calls))
        self.assertIn(("load", "test_song"), pl.calls)
        self.assertIn(("seek", 0.6), pl.calls)
        self.assertEqual(self.state()["player"]["level_ms"], 200.0)
        # a timebase change while the board plays: the player maps the position itself, the server sends no seek
        n = len(pl.calls)
        st, r = self.post("/api/verify/intent", {"recipe": {"timebase": "night", "accompaniment": "piano_cello"}})
        self.assertEqual(st, 200, r)
        time.sleep(0.3)
        new = pl.calls[n:]
        self.assertIn(("recipe", "piano_cello"), new)
        self.assertFalse([c for c in new if c[0] == "seek"], new)
        self.assertAlmostEqual(self.state()["position_s"], pl.pos, places=2)
        self.post("/api/verify/connect", {"target": "none"})
        with self.assertRaises(LookupError):
            with pl.get_link():
                pass
        # reconnect: the gain is 0 again (safety), the owner's output choice stays, and the state says why it is silent
        self.connect(FakeLink(cap={"btn", "oled", "rgb", "spk"}, spk_fs=16000))
        self.assertEqual(self.lk.gain, 0)
        s = self.state()
        self.assertEqual((s["output"], s["output_wanted"]), ("board", "board"))
        self.post("/api/verify/intent", {"play": True})
        h = self.state()["hint"]
        self.assertEqual(h["why"], "gain_zero")
        self.assertTrue(h["zh"] and h["en"])
        self.post("/api/verify/intent", {"spk_gain": 30})
        self.assertIsNone(self.state()["hint"])
        # a firmware without spk: Mac output, but the wish is remembered
        self.connect(FakeLink())
        s = self.state()
        self.assertEqual((s["output"], s["output_wanted"]), ("mac", "board"))

    def test_send_to_m2_makes_the_recorded_source(self):
        self.connect()
        self.lk.press("single")
        self.lk.press("single", immediate=True)
        self.lk.press("single", immediate=True)
        self.assertTrue(wait_until(lambda: self.state()["m1"]["can_send"]))
        st, r = self.post("/api/verify/intent", {"send_to_m2": True})
        self.assertEqual(st, 200, r)
        self.assertTrue(wait_until(lambda: self.state()["source"] == "recorded"))
        s = self.state()
        self.assertEqual(FakeEngine.rendered[0], {"midi": 60, "on_ms": 100, "off_ms": 500})
        self.assertEqual((s["recorded"]["exists"], s["recorded"]["key"], s["recorded"]["chords"]),
                         (True, "C major", ["C", "G"]))
        self.assertEqual((s["module"], s["playing"], s["recipe"]["accompaniment"]), (2, True, "piano_cello"))
        self.assertIn({"id": "recorded", "title": "the melody I just recorded", "title_zh": "刚录的旋律",
                       "title_en": "the melody I just recorded", "kind": "recorded"}, s["sources"])
        self.assertTrue(s["media"]["vocal_url"].startswith("/verify/audio/recorded/"))
        st, h, data = self.h.req("GET", s["media"]["accompaniment_url"])
        self.assertEqual(st, 200)
        self.assertTrue(h["content-type"].startswith("audio/flac"))
        st, song = self.h.json("GET", "/api/verify/song?id=recorded")
        self.assertEqual(song["kind"], "recorded")
        self.assertTrue(song["timebases"][0]["vocals"][0]["url"].startswith("/verify/audio/recorded/"))
        st, song = self.h.json("GET", "/api/verify/song?id=test_song")
        self.assertTrue(song["timebases"][0]["vocals"][0]["url"].startswith(f"/product/audio/{STAMP}/"))
        self.lk.press("triple")
        self.assertTrue(wait_until(lambda: self.lk.screen and self.lk.screen[0] == "M3 needs a song"))
        self.assertIn("nothing changed", self.state()["log"][0]["what_en"])


def make_library_song(folder, done=True, sr=8000, n=8000):
    """A one-song folder like A's POP909 renders: two synth melody vocals, piano_cello + pop909_piano, orig + night."""
    folder = Path(folder)
    n2 = int(n / 0.88)
    tbs = []
    for tb, frames, ratio in (("orig", n, 1.0), ("night", n2, 0.88)):
        files = {}
        for key, iid in (("vocals", "orig"), ("vocals", "melody_piano"), ("accompaniments", "piano_cello"),
                         ("accompaniments", "pop909_piano")):
            rel = f"{tb}/{key}_{iid}.flac"
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(folder / rel), np.zeros(frames, dtype=np.float32), sr)
            files[(key, iid)] = rel
        tbs.append({"id": tb, "label_zh": "原速" if tb == "orig" else "深夜慢版", "label_en": tb, "tempo_ratio": ratio,
                    "frames": frames, "duration_s": frames / sr,
                    "vocals": [{"id": "orig", "kind": "synth", "label_zh": "长笛", "label_en": "flute",
                                "file": files[("vocals", "orig")]},
                               {"id": "melody_piano", "kind": "synth", "label_zh": "钢琴", "label_en": "piano",
                                "file": files[("vocals", "melody_piano")]}],
                    "accompaniments": [{"id": "piano_cello", "label_zh": "钢琴 + 大提琴", "label_en": "piano and cello",
                                        "file": files[("accompaniments", "piano_cello")]},
                                       {"id": "pop909_piano", "label_zh": "POP909 原编钢琴",
                                        "label_en": "POP909 piano arrangement",
                                        "file": files[("accompaniments", "pop909_piano")]}]})
    song = {"id": "pop909_501", "title": "明月天涯", "title_ascii": "Ming Yue Tian Ya", "artist": "POP909 #501",
            "origin": "pop909", "notes_zh": ["乐器版，没有人声"], "notes_en": ["instrumental, no singing"],
            "analysis": {"melody": [{"midi": 64, "t0": 0.0, "t1": 0.5}, {"midi": 67, "t0": 0.5, "t1": 1.0}]},
            "timebases": tbs}
    (folder / "bundle.json").write_text(json.dumps({"schema": 1, "revision": 1, "sr": sr, "songs": [song]}))
    if done:
        (folder / "DONE").write_text("{}")
    return song


class TestRound2(Base):
    def test_library_source(self):
        lib = self.songs / "library"
        make_library_song(lib / "pop909_501")
        make_library_song(lib / "pop909_502", done=False)          # still being written: ignored
        time.sleep(1.1)                                             # the source list is re-read once a second
        s = self.state()
        ids = [x["id"] for x in s["sources"]]
        self.assertIn("pop909_501", ids)
        self.assertNotIn("pop909_502", ids)
        src = next(x for x in s["sources"] if x["id"] == "pop909_501")
        self.assertEqual((src["kind"], src["title"], src["artist"], src["origin"]),
                         ("library", "明月天涯", "POP909 #501", "pop909"))
        st, r = self.post("/api/verify/intent", {"source": "pop909_501"})
        self.assertEqual((st, r["ok"]), (200, True), r)
        s = r["state"]
        self.assertEqual([x["id"] for x in s["steps"]["m2"]], ["none", "piano_cello", "pop909_piano"])
        self.assertEqual([x["id"] for x in s["steps"]["m3"]], ["orig:orig", "orig:melody_piano",
                                                               "night:melody_piano"])
        self.assertEqual(s["source_info"]["notes_en"], ["instrumental, no singing"])
        self.assertEqual(len(s["source_info"]["melody"]), 2)
        self.assertTrue(s["media"]["vocal_url"].startswith("/verify/audio/library/pop909_501/"))
        st, h, data = self.h.req("GET", s["media"]["accompaniment_url"])
        self.assertEqual(st, 200)
        self.assertTrue(h["content-type"].startswith("audio/flac"))
        st, _, _ = self.h.req("GET", "/verify/audio/library/pop909_502/orig/vocals_orig.flac")
        self.assertEqual(st, 404)                                   # no DONE: not served either
        st, _, _ = self.h.req("GET", "/verify/audio/library/pop909_501/..%2F..%2Fbundle.json")
        self.assertEqual(st, 404)
        st, song = self.h.json("GET", "/api/verify/song?id=pop909_501")
        self.assertEqual((song["kind"], song["artist"], song["sr"]), ("library", "POP909 #501", 8000))
        self.assertTrue(song["timebases"][1]["vocals"][0]["url"].startswith("/verify/audio/library/pop909_501/night/"))
        self.connect()
        self.lk.press("triple")
        self.assertTrue(wait_until(lambda: self.lk.screen and self.lk.screen[2] == "melody: piano"))
        self.lk.press("triple")
        self.assertTrue(wait_until(lambda: self.lk.screen and self.lk.screen[2] == "melody: piano night"))
        self.lk.press("double")
        self.assertTrue(wait_until(lambda: self.state()["recipe"]["accompaniment"] == "pop909_piano"))
        # a new folder appears without a restart
        (lib / "pop909_502" / "DONE").write_text("{}")
        self.assertTrue(wait_until(lambda: "pop909_502" in [x["id"] for x in self.state()["sources"]], 3.0))

    def test_m1_volume(self):
        self.connect()
        self.assertTrue(wait_until(lambda: self.state()["m1"]["volume_board"] == 20))     # sent once on connect
        with self.lk.lock:
            self.assertIn(("take_settings", 20, None, None), self.lk.calls)
        st, r = self.post("/api/verify/intent", {"m1": {"volume": 45}})
        self.assertEqual((st, r["ok"]), (200, True), r)
        self.assertEqual((r["state"]["m1"]["volume"], self.lk.volume), (45, 45))
        self.assertTrue(wait_until(lambda: self.state()["m1"]["volume_board"] == 45))
        st, r = self.post("/api/verify/intent", {"m1": {"volume": 101}})
        self.assertEqual(st, 400)
        self.connect()                                              # a new connect sends the owner's level again
        self.assertTrue(wait_until(lambda: self.lk.volume == 45))
        st, r = self.post("/api/verify/gesture", {"gesture": "single"})
        with self.lk.lock:
            start = [c for c in self.lk.calls if c[0] == "take_ctrl" and c[1] == proto.TK_CMD_START]
        self.assertTrue(start)
        # an old firmware without take_settings: the value is kept, nothing breaks
        self.connect(FakeLink(settings=False))
        st, r = self.post("/api/verify/intent", {"m1": {"volume": 10}})
        self.assertEqual(st, 200)
        self.assertEqual(self.state()["m1"]["volume"], 10)
        self.assertFalse(r["ok"])                                   # said: the board could not take it
        self.assertIn("take_settings", r["reason_en"])

    def test_kept_take_and_labels_on_a_real_board(self):
        self.connect(FakeLink(kind="board", port="/dev/cu.fake"))
        self.lk.press("single")
        self.assertTrue(wait_until(lambda: self.state()["m1"]["state"] == "recording"))
        s = self.state()
        self.assertTrue(any("the board's built-in test melody" in e["what_en"] for e in s["log"]), s["log"][:3])
        self.assertFalse(any("simulator" in e["what_en"] for e in s["log"][:2]))
        self.lk.press("single", immediate=True)
        self.assertTrue(wait_until(lambda: self.state()["m1"]["state"] == "playing"))
        self.lk.press("single", immediate=True)
        self.assertTrue(wait_until(lambda: self.state()["m1"]["state"] == "idle"))
        before = self.state()["m1"]["notes"]
        self.assertEqual(len(before), 4)
        self.lk.press("single")                                     # start ...
        self.assertTrue(wait_until(lambda: self.state()["m1"]["state"] == "recording"))
        self.lk.press("single", abortive=True)                      # ... and stop at once: kept
        self.assertTrue(wait_until(lambda: self.state()["m1"]["state"] == "idle"))
        s = self.state()
        self.assertEqual(s["m1"]["notes"], before)
        self.assertTrue(s["m1"]["kept"])
        self.assertIn("previous take is kept", s["log"][0]["what_en"])
        st, cur = self.h.json("GET", "/api/take/current")
        self.assertEqual(len(cur["notes"]), 4)                      # /dev keeps it too

    def test_connect_says_who_asked(self):
        lk = FakeLink()
        self.factory.next = lk
        st, _, _ = self.h.req("POST", "/api/verify/connect", json.dumps({"target": "sim-live"}).encode())
        self.assertEqual(st, 200)
        line = next(e for e in self.state()["log"] if "connected to" in e["what_en"])
        self.assertIn("request from", line["what_en"])
        c = http.client.HTTPConnection("127.0.0.1", self.h.port, timeout=30)
        self.factory.next = FakeLink()
        c.request("POST", "/api/verify/connect", body=json.dumps({"target": "sim-live"}),
                  headers={"Referer": "http://127.0.0.1:8765/verify?lang=en", "Content-Type": "application/json"})
        c.getresponse().read()
        c.close()
        line = next(e for e in self.state()["log"] if "connected to" in e["what_en"])
        self.assertIn("(request from page /verify)", line["what_en"])

    def test_hint_for_mac_output(self):
        self.post("/api/verify/intent", {"play": True})
        self.assertEqual(self.state()["hint"]["why"], "mac_not_armed")
        self.post("/api/verify/now", {"position_s": 0.2, "playing": True, "armed": True})
        self.assertIsNone(self.state()["hint"])
        self.post("/api/verify/now", {"position_s": 0.3, "playing": True, "armed": False})
        self.assertEqual(self.state()["hint"]["why"], "mac_not_armed")
        self.post("/api/verify/intent", {"play": False})
        self.assertIsNone(self.state()["hint"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
