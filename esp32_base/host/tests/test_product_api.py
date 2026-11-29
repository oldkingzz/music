"""Tests of the product HTTP API through the REAL panel server (webapp.serve -> ThreadingHTTPServer) in-process on
an ephemeral port of 127.0.0.1. Plain unittest.

    cd host && $PY tests/test_product_api.py            (prints OK)

Nothing real is used: the songs folder is a temporary one holding a small synthetic bundle (test_product_bundle.
make_bundle), the state folder is temporary, the clock is a fake one the tests move, the weather fetcher and the idle
reader are stand-ins (no network, no ioreg). No link target: nothing connects, no serial port is opened. The real
runs/product_* files and songs/_cache are checked to be untouched. One test reads (never writes) the real
songs/bundle_local through a second server. Uses http.client, not urllib: this Mac's shell exports HTTP_PROXY.
"""
import datetime as dt
import http.client
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
ROOT = HOST.parent
sys.path.insert(0, str(HOST))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import soundfile as sf  # noqa: E402

from duet_host import product_audio, product_bundle, runlog, webapp  # noqa: E402
from duet_host.clips import ClipStore  # noqa: E402
from test_product_bundle import N, SR, make_bundle  # noqa: E402
from test_product_context import RAW  # noqa: E402

TZ = dt.timezone(dt.timedelta(hours=-5))
STAMP = "20261128_180000_r1"
STATUSES = {"live", "precomputed", "simulated", "not_connected"}


def real_state():
    pats = list((ROOT / "runs").glob("product_*.json")) + list((ROOT / "runs").glob("product_*.log"))
    cache = ROOT / "songs" / "_cache"
    out = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in pats}
    out["cache"] = sorted(p.name for p in cache.iterdir()) if cache.is_dir() else []
    return out


class Http:
    def __init__(self, port):
        self.port = port

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
                headers = {"Content-Type": "application/json", **(headers or {})}
            c.request(method, path, body=body, headers=headers or {})
            r = c.getresponse()
            return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
        finally:
            c.close()

    def json(self, method, path, body=None):
        st, h, data = self.req(method, path, body)
        self.assert_json(h)
        return st, json.loads(data)

    @staticmethod
    def assert_json(h):
        assert h["content-type"].startswith("application/json"), h


class Clock:
    def __init__(self):
        self.t = dt.datetime(2026, 11, 28, 13, 0, tzinfo=TZ)

    def __call__(self):
        return self.t


def start(app):
    """webapp.serve sets the class attribute Handler.app: a second server in a test must give it back (stop())."""
    start.previous = webapp.Handler.app
    srv = webapp.serve(0, app)
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()
    return srv, th, Http(srv.server_address[1])


def stop(srv, th):
    srv.shutdown()
    srv.server_close()
    th.join(timeout=5)
    if getattr(start, "previous", None) is not None:
        webapp.Handler.app = start.previous
        start.previous = None


class TestProductApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real_before = real_state()
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.old_runs = runlog.RUNS
        runlog.RUNS = tmp / "oldruns"
        cls.songs = tmp / "songs"
        cls.runs = tmp / "runs"
        cls.runs.mkdir()
        (cls.runs / "product_config.json").write_text(json.dumps({"threshold": 3}))
        cls.bundle = make_bundle(cls.songs / "bundle" / STAMP)
        cls.clock = Clock()
        cls.weather_ok = True
        cls.weather_calls = []
        cls.idle = 1.0

        def fetch(lat, lon, timeout):
            cls.weather_calls.append((lat, lon, timeout))
            if not cls.weather_ok:
                raise OSError("offline (test)")
            return RAW

        def idle():
            if cls.idle is None:
                raise RuntimeError("no HID (test)")
            return cls.idle

        app = webapp.App(store=ClipStore(tmp / "clips"))
        app.product_runs = cls.runs
        app.product_songs = cls.songs
        app.product_clock = cls.clock
        app.product_weather_fetch = fetch
        app.product_idle_reader = idle
        cls.app = app
        cls.srv, cls.th, cls.http = start(app)

    @classmethod
    def tearDownClass(cls):
        try:
            stop(cls.srv, cls.th)
        finally:
            cls.app.disconnect(quiet=True)
            runlog.RUNS = cls.old_runs
            cls.tmp.cleanup()
        assert real_state() == cls.real_before, "real runs/product_* or songs/_cache changed"
        assert cls.app.link is None

    def setUp(self):
        self.app.product_weather = None           # fresh weather cache per test
        self.app.product_momentum = None
        type(self).weather_ok = True
        type(self).idle = 1.0
        self.clock.t = dt.datetime(2026, 11, 28, 13, 0, tzinfo=TZ)

    # -------------------------------------------------------------- pages and files
    def test_pages_static(self):
        st, h, data = self.http.req("GET", "/product")
        if (HOST / "duet_host" / "web" / "product.html").is_file():
            self.assertEqual(st, 200)
            self.assertTrue(h["content-type"].startswith("text/html"))
        else:
            self.assertEqual(st, 404)
        static = HOST / "duet_host" / "web" / "product"
        for f in sorted(static.glob("*")) if static.is_dir() else []:
            if f.is_file() and not f.name.startswith("."):
                st, h, data = self.http.req("GET", "/product/static/" + f.name)
                self.assertEqual((st, data), (200, f.read_bytes()), f.name)
        for bad in ("/product/static/../product.html", "/product/static/..%2Fproduct.html", "/product/static/",
                    "/product/static/%2e%2e%2fwebapp.py", "/product/static/.hidden", "/product/static/a/b.js",
                    "/product/elsewhere", "/api/product/nope"):
            st, h, data = self.http.req("GET", bad)
            self.assertEqual(st, 404, bad)
            self.assertIn("error", json.loads(data))
        st, h, data = self.http.req("GET", "/")
        self.assertEqual(st, 200)                         # the old page still answers

    def test_audio_ranges_and_safety(self):
        rel = "audio/test_song/orig/vocal_orig.flac"
        raw = (self.songs / "bundle" / STAMP / rel).read_bytes()
        url = f"/product/audio/{STAMP}/{rel}"
        st, h, data = self.http.req("GET", url)
        self.assertEqual((st, data), (200, raw))
        self.assertEqual(h["accept-ranges"], "bytes")
        self.assertIn("max-age=31536000", h["cache-control"])
        self.assertEqual(h["content-type"], "audio/flac")
        st, h, data = self.http.req("GET", url, headers={"Range": "bytes=0-99"})
        self.assertEqual((st, data, h["content-range"]), (206, raw[:100], f"bytes 0-99/{len(raw)}"))
        st, h, data = self.http.req("GET", url, headers={"Range": "bytes=100-"})
        self.assertEqual((st, data), (206, raw[100:]))
        st, h, data = self.http.req("GET", url, headers={"Range": "bytes=-50"})
        self.assertEqual((st, data), (206, raw[-50:]))
        st, h, data = self.http.req("GET", url, headers={"Range": f"bytes={len(raw)}-"})
        self.assertEqual((st, h["content-range"]), (416, f"bytes */{len(raw)}"))
        st, h, data = self.http.req("HEAD", url, headers={"Range": "bytes=0-9"})
        self.assertEqual((st, data, h["content-length"]), (206, b"", "10"))
        (self.songs / "secret.flac").write_bytes(b"secret")
        os.symlink(self.songs / "secret.flac", self.songs / "bundle" / STAMP / "audio" / "ln.flac")
        for bad in (f"/product/audio/{STAMP}/../../secret.flac", f"/product/audio/{STAMP}/%2e%2e/%2e%2e/secret.flac",
                    f"/product/audio/{STAMP}/audio/ln.flac", f"/product/audio/{STAMP}/bundle.json",
                    f"/product/audio/{STAMP}//etc/hosts", "/product/audio/../secret.flac",
                    "/product/audio/local_r1/audio/test_song/orig/vocal_orig.flac",     # no local bundle here
                    f"/product/audio/{STAMP}/audio/test_song/orig/nope.flac", "/product/audio/x"):
            st, h, data = self.http.req("GET", bad)
            self.assertEqual(st, 404, bad)
            self.assertNotIn(b"secret", data)

    # -------------------------------------------------------------- info / analysis
    def test_info(self):
        st, d = self.http.json("GET", "/api/product/info")
        self.assertEqual(st, 200)
        for k in ("version", "bundle", "config", "device", "sync_hint"):
            self.assertIn(k, d)
        b = d["bundle"]
        for k in ("source", "revision", "created", "stamp", "songs", "refs", "models", "notes_zh", "notes_en"):
            self.assertIn(k, b)
        self.assertEqual((b["source"], b["revision"], b["stamp"]), ("colab", 1, STAMP))
        s = b["songs"][0]
        self.assertNotIn("analysis", s)
        for tb in s["timebases"]:
            for key in ("vocals", "accompaniments", "layers"):
                for it in tb.get(key, []):
                    self.assertNotIn("file", it)
                    st, h, _ = self.http.req("HEAD", it["url"])
                    self.assertEqual(st, 200, it["url"])
        self.assertEqual(d["config"]["threshold"], 3)
        self.assertEqual(d["sync_hint"]["using"], "colab")
        self.assertEqual(len(d["device"]["oled"]), 4)

    def test_analysis(self):
        st, a = self.http.json("GET", "/api/product/analysis?song=test_song")
        self.assertEqual((st, a), (200, self.bundle["songs"][0]["analysis"]))
        st, a = self.http.json("GET", "/api/product/analysis?song=nope")
        self.assertEqual(st, 404)

    # -------------------------------------------------------------- mix
    def test_mix(self):
        q = "/api/product/mix?song=test_song&tb=orig&vocal=voice_a&acc=piano_cello&rain=1"
        st, h, data = self.http.req("GET", q)
        self.assertEqual(st, 200, data[:200])
        self.assertEqual(h["content-type"], "audio/wav")
        self.assertEqual(h["accept-ranges"], "bytes")
        y, sr = sf.read(io.BytesIO(data))
        self.assertEqual((y.shape, sr), ((N, 2), SR))
        self.assertLessEqual(abs(y).max(), 10 ** (-1 / 20) + 1e-3)
        self.assertGreater(abs(y[-100:]).max(), 0.0)          # the shorter rain layer is tiled to the end
        st, h, part = self.http.req("GET", q, headers={"Range": "bytes=10-19"})
        self.assertEqual((st, part), (206, data[10:20]))
        cached = list((self.songs / "_cache").glob("mix_*.wav"))
        self.assertEqual(len(cached), 1)
        st, h, again = self.http.req("GET", q)
        self.assertEqual(again, data)
        st, h, data = self.http.req("GET", "/api/product/mix?song=test_song&tb=night&vocal=none&acc=piano_cello")
        self.assertEqual(st, 200)
        self.assertEqual(sf.info(io.BytesIO(data)).frames, int(N / 0.88))
        for bad, code in (("tb=orig&vocal=orig&acc=ambient_musicgen", 400), ("tb=orig&vocal=zz&acc=orig", 404),
                          ("tb=zz&vocal=orig&acc=orig", 404), ("tb=night&vocal=orig&acc=piano_cello&rain=1", 404),
                          ("tb=orig&vocal=orig&acc=orig&rain=2", 400), ("tb=orig&vocal=orig", 400)):
            st, d = self.http.json("GET", "/api/product/mix?song=test_song&" + bad)
            self.assertEqual(st, code, (bad, d))
            self.assertIn("error", d)
        st, d = self.http.json("GET", "/api/product/mix?song=test_song&tb=orig&vocal=orig&acc=ambient_musicgen")
        self.assertIn("not aligned", d["error"])

    def test_mix_refuses_unaligned_frames(self):
        # a bundle that lies about frames (would not pass validation): the mixer checks the real files itself
        with tempfile.TemporaryDirectory() as d:
            b = make_bundle(Path(d) / "b")
            b["songs"][0]["timebases"][0]["frames"] = N + 5
            ld = product_bundle.Loaded(Path(d) / "b", "20261128_000000_r9", b, [], "colab")
            with self.assertRaises(product_audio.MixError):
                product_audio.mix(Path(d), ld, "test_song", "orig", "orig", "orig", False)
            self.assertFalse((Path(d) / "_cache").exists() and list((Path(d) / "_cache").glob("mix_*.wav")))

    # -------------------------------------------------------------- context, feedback, memory
    def test_context(self):
        st, c = self.http.json("GET", "/api/product/context")
        self.assertEqual(st, 200)
        for k in ("now_iso", "tz", "weekday", "time_band", "is_dark", "sunrise", "sunset", "location_label_zh",
                  "location_label_en", "weather", "suggestion"):
            self.assertIn(k, c)
        self.assertEqual((c["time_band"], c["is_dark"], c["weekday"]), ("day", False, "Saturday"))
        w = c["weather"]
        self.assertEqual((w["ok"], w["source"], w["code"], w["raining"]), (True, "open-meteo", 3, False))
        for k in ("fetched_at", "temp_c", "label_zh", "label_en", "snowing"):
            self.assertIn(k, w)
        s = c["suggestion"]
        for k in ("timebase", "vocal", "accompaniment", "rain", "reasons_zh", "reasons_en", "learned"):
            self.assertIn(k, s)
        self.assertEqual(self.weather_calls[-1], (39.95, -75.17, 3.0))
        self.clock.t = dt.datetime(2026, 11, 28, 18, 0, tzinfo=TZ)
        st, c = self.http.json("GET", "/api/product/context")
        self.assertEqual((c["time_band"], c["is_dark"]), ("night", True))
        self.assertEqual(c["suggestion"]["timebase"], "night")
        # offline: truthful failure, nothing guessed
        self.app.product_weather = None
        type(self).weather_ok = False
        st, c = self.http.json("GET", "/api/product/context")
        self.assertEqual(st, 200)
        self.assertEqual(c["weather"]["ok"], False)
        self.assertIn("offline", c["weather"]["reason"])
        self.assertIsNone(c["is_dark"])
        self.assertIsNone(c["sunset"])

    def test_feedback_memory_echo(self):
        r = {"timebase": "orig", "vocal": "voice_a", "accompaniment": "piano_cello", "rain": False}
        st, d = self.http.json("POST", "/api/product/feedback", {"song": "test_song", "recipe": r, "verdict": "meh"})
        self.assertEqual(st, 400)
        st, d = self.http.json("POST", "/api/product/feedback",
                               {"song": "test_song", "recipe": dict(r, accompaniment="no_such_backing"), "verdict": "good"})
        self.assertEqual(st, 400)                                     # (R: the unaligned backing is accepted now)
        st, d = self.http.json("POST", "/api/product/feedback",
                               {"song": "test_song", "recipe": dict(r, timebase="night"), "verdict": "good"})
        self.assertEqual(st, 400)                                     # voice_a does not exist in night
        st, m = self.http.json("GET", "/api/product/memory")
        n0 = m["count"]
        st, d = self.http.json("POST", "/api/product/feedback", {"song": "test_song", "recipe": r, "verdict": "good"})
        self.assertEqual(st, 200, d)
        self.assertEqual((d["ok"], d["memory_count"]), (True, n0 + 1))
        self.assertTrue(d["suggestion"]["learned"])                  # a good on a non-rule recipe changed the choice
        self.assertEqual(d["suggestion"]["accompaniment"], "piano_cello")
        st, m = self.http.json("GET", "/api/product/memory")
        self.assertIsNone(m["echo"])                                  # same calendar day: no echo
        self.assertEqual(m["entries"][-1]["recipe"], r)
        self.clock.t = dt.datetime(2026, 11, 29, 13, 30, tzinfo=TZ)
        st, m = self.http.json("GET", "/api/product/memory")
        self.assertEqual(m["echo"]["date"], "2026-11-28")
        self.assertEqual(m["echo"]["recipe"], r)
        for k in ("why_zh", "why_en"):
            self.assertTrue(m["echo"][k])
        st, dv = self.http.json("GET", "/api/product/device")
        self.assertEqual(dv["oled"][3], "echo 2026-11-28")
        sug = d["suggestion"]
        rec = {k: sug[k] for k in ("timebase", "vocal", "accompaniment", "rain")}
        st, d = self.http.json("POST", "/api/product/feedback", {"song": "test_song", "recipe": rec, "verdict": "change"})
        self.assertEqual(st, 200)
        self.assertNotEqual({k: d["suggestion"][k] for k in rec}, rec)
        self.assertEqual(d["memory_count"], n0 + 1)                  # "change" is not a memory

    # -------------------------------------------------------------- day ledger
    def test_day(self):
        self.clock.t = dt.datetime(2026, 11, 27, 9, 0, tzinfo=TZ)
        st, d = self.http.json("GET", "/api/product/day")
        self.assertEqual((d["date"], d["count"], d["threshold"], d["bloom_ready"], d["settled"]),
                         ("2026-11-27", 0, 3, False, False))
        st, e = self.http.json("POST", "/api/product/event", {"type": "nope"})
        self.assertEqual(st, 400)
        for i in range(4):
            st, e = self.http.json("POST", "/api/product/event", {"type": "done", "label": f"t{i}", "simulated": i == 1})
            self.assertEqual(st, 200)
            self.assertEqual((e["count"], e["note_index"], e["bloom_ready"], e["threshold"]), (i + 1, i, i + 1 >= 3, 3))
        st, dv = self.http.json("GET", "/api/product/device")
        self.assertEqual(dv["oled"][3], "+1 note 4/3")
        st, d = self.http.json("GET", "/api/product/day")
        self.assertEqual([x["simulated"] for x in d["events"]], [False, True, False, False])
        for x in d["events"]:
            for k in ("t", "label", "note_index", "simulated"):
                self.assertIn(k, x)
        st, s = self.http.json("POST", "/api/product/settle", {})
        self.assertEqual((s["note_indices"], s["bloom"], s["count"]), ([0, 1, 2, 3], True, 4))
        st, d = self.http.json("GET", "/api/product/day")
        self.assertTrue(d["settled"])
        self.assertTrue((self.runs / "product_day_20261127.json").is_file())

    def test_duet_done_sh(self):
        self.clock.t = dt.datetime(2026, 11, 26, 9, 0, tzinfo=TZ)
        env = dict(os.environ, DUET_PORT=str(self.http.port))
        r = subprocess.run(["sh", str(ROOT / "tools" / "duet_done.sh"), 'wrote "the" abstract\\'], env=env,
                           capture_output=True, text=True, timeout=20)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["count"], 1)
        st, d = self.http.json("GET", "/api/product/day")
        ev = d["events"][0]
        self.assertEqual((ev["label"], ev["simulated"], ev["source"]), ('wrote "the" abstract\\', False, "shell"))

    # -------------------------------------------------------------- momentum, button, activity, device
    def test_momentum_and_button(self):
        st, m = self.http.json("GET", "/api/product/momentum")
        self.assertEqual((m["mode"], m["plan"]), ("idle", None))
        st, m = self.http.json("POST", "/api/product/momentum", {"action": "dance"})
        self.assertEqual(st, 400)
        st, m = self.http.json("POST", "/api/product/momentum", {"action": "start", "demo": True})
        self.assertEqual((m["mode"], m["demo"], m["plan"]["ramp_s"], m["rate_now"]), ("start", True, 60.0, 0.84))
        for k in ("mode", "started_at", "elapsed_s", "plan", "demo"):
            self.assertIn(k, m)
        st, h, data = self.http.req("GET", m["plan"]["mix_url"])
        self.assertEqual(st, 200, data[:200])
        self.clock.t += dt.timedelta(seconds=30)
        st, m = self.http.json("GET", "/api/product/momentum")
        self.assertEqual((m["elapsed_s"], m["rate_now"]), (30.0, 0.92))
        st, dv = self.http.json("GET", "/api/product/device")
        self.assertEqual((dv["oled"][3], dv["rgb_mode"]), ("start 0.92x", "breathe"))
        st, m = self.http.json("POST", "/api/product/momentum", {"action": "low", "demo": False})
        self.assertEqual((m["mode"], m["plan"]["timebase"], m["plan"]["hold_s"], m["rate_now"]), ("low", "night", 180.0, 0.94))
        self.assertIn("tb=night", m["plan"]["mix_url"])
        st, m = self.http.json("POST", "/api/product/momentum", {"action": "stop"})
        self.assertEqual(m["mode"], "idle")
        st, b = self.http.json("POST", "/api/product/button", {"press": "short"})
        self.assertEqual((b["mode"], b["action"], b["simulated"]), ("start", "start", True))
        st, b = self.http.json("POST", "/api/product/button", {"press": "short"})
        self.assertEqual((b["mode"], b["action"]), ("idle", "stop"))
        st, b = self.http.json("POST", "/api/product/button", {"press": "long", "simulated": True})
        self.assertEqual(b["mode"], "low")
        st, b = self.http.json("POST", "/api/product/button", {"press": "twice"})
        self.assertEqual(st, 400)

    def test_activity(self):
        st, a = self.http.json("GET", "/api/product/activity")
        self.assertEqual((a["ok"], a["idle_s"], a["source"]), (True, 1.0, "ioreg HIDIdleTime"))
        self.clock.t += dt.timedelta(seconds=20)
        st, a = self.http.json("GET", "/api/product/activity")
        self.assertEqual(a["active_streak_s"], 21.0)
        type(self).idle = 9.0
        st, a = self.http.json("GET", "/api/product/activity")
        self.assertEqual(a["active_streak_s"], 0.0)
        type(self).idle = None
        st, a = self.http.json("GET", "/api/product/activity")
        self.assertEqual((st, a["ok"]), (200, False))
        self.assertIn("no HID", a["reason"])

    def test_device(self):
        st, d = self.http.json("GET", "/api/product/device")
        self.assertEqual(st, 200)
        self.assertEqual(len(d["oled"]), 4)
        for line in d["oled"]:
            self.assertTrue(line.isascii() and len(line) <= 21, line)
        self.assertEqual(d["oled"][0], "Test song")
        self.assertEqual(d["oled"][2], "13:00 overcast 9C")
        self.assertEqual(len(d["rgb"]), 3)
        f = d["firmware"]
        self.assertEqual((f["oled_text"], f["rgb"], f["spk_audio"]), (False, False, False))
        self.assertTrue(f["note_zh"] and f["note_en"])
        self.clock.t = dt.datetime(2026, 11, 28, 14, 0, tzinfo=TZ)
        st, d = self.http.json("GET", "/api/product/device")
        self.assertEqual(d["oled"][3], "chime")

    # -------------------------------------------------------------- R: page reports what it plays (POST /api/product/now)
    def test_now_report_drives_device(self):
        self.app.product_now = None
        self.clock.t = dt.datetime(2026, 11, 28, 13, 7, tzinfo=TZ)
        st, d = self.http.json("GET", "/api/product/device")
        self.assertEqual(d["source"], "suggestion")
        body = {"song": "test_song", "recipe": {"timebase": "night", "vocal": "orig", "accompaniment": "piano_cello",
                                                "rain": False}, "playing": True, "state": "playing"}
        st, r = self.http.json("POST", "/api/product/now", body)
        self.assertEqual((st, r["ok"]), (200, True))
        st, d = self.http.json("GET", "/api/product/device")
        self.assertEqual(d["source"], "page")
        self.assertEqual(d["oled"][1], "orig/piano_cello N")
        self.assertEqual(d["oled"][3], "playing")
        for line in d["oled"]:
            self.assertTrue(line.isascii() and len(line) <= 21, line)
        # a transient state (chime) shows for a few seconds, then the frame goes back to "playing"
        body2 = dict(body, state="chime", detail="13:00")
        self.http.json("POST", "/api/product/now", body2)
        st, d = self.http.json("GET", "/api/product/device")
        self.assertEqual(d["oled"][3], "chime 13:00")
        self.clock.t += dt.timedelta(seconds=30)
        st, d = self.http.json("GET", "/api/product/device")
        self.assertEqual(d["oled"][3], "playing")
        # the unaligned backing is a real choice the page can report
        body3 = {"song": "test_song", "recipe": {"timebase": "orig", "vocal": "voice_a",
                 "accompaniment": "ambient_musicgen", "rain": False}, "playing": True, "state": "playing"}
        self.assertEqual(self.http.json("POST", "/api/product/now", body3)[0], 200)
        # stale after 2 minutes: back to the suggestion, and it says so
        self.clock.t += dt.timedelta(seconds=150)
        st, d = self.http.json("GET", "/api/product/device")
        self.assertEqual(d["source"], "suggestion")
        # bad reports are refused
        for bad in ({"song": "nope", "recipe": body["recipe"], "state": "idle"},
                    {"song": "test_song", "recipe": dict(body["recipe"], vocal="voice_z"), "state": "idle"},
                    {"song": "test_song", "recipe": body["recipe"], "state": "dancing"}):
            st, h, data = self.http.req("POST", "/api/product/now", bad)
            self.assertIn(st, (400, 404), bad)
        st, p = self.http.json("GET", "/api/product/plugins")
        self.assertIn("POST /api/product/now", [a["route"] for a in p["api"]])
        self.app.product_now = None

    def test_now_transient_survives_the_next_plain_report(self):
        self.app.product_now = None
        self.app.product_now_transient = None
        self.clock.t = dt.datetime(2026, 11, 28, 13, 7, tzinfo=TZ)
        r = {"timebase": "orig", "vocal": "orig", "accompaniment": "orig", "rain": False}
        self.http.json("POST", "/api/product/now", {"song": "test_song", "recipe": r, "playing": True, "state": "chime",
                                                    "detail": "13:00"})
        self.clock.t += dt.timedelta(seconds=1)
        self.http.json("POST", "/api/product/now", {"song": "test_song", "recipe": r, "playing": True, "state": "playing"})
        st, d = self.http.json("GET", "/api/product/device")
        self.assertEqual(d["oled"][3], "chime 13:00")
        self.clock.t += dt.timedelta(seconds=20)
        st, d = self.http.json("GET", "/api/product/device")
        self.assertEqual(d["oled"][3], "playing")
        self.app.product_now = None
        self.app.product_now_transient = None

    def test_context_for_a_given_song(self):
        st, c = self.http.json("GET", "/api/product/context?song=test_song")
        self.assertEqual((st, c["song"]), (200, "test_song"))
        st, h, data = self.http.req("GET", "/api/product/context?song=nope")
        self.assertEqual(st, 404)

    def test_converted_voices_counted_once_across_timebases(self):
        from duet_host import product_web
        v = lambda i: {"id": i, "kind": "converted"}  # noqa: E731
        b = {"songs": [{"id": "s1", "timebases": [{"id": "orig", "vocals": [{"id": "orig"}, v("voice_a"), v("voice_b")]},
                                                  {"id": "night", "vocals": [{"id": "orig"}, v("voice_a"), v("voice_b")]}]},
                       {"id": "s2", "timebases": [{"id": "orig", "vocals": [{"id": "orig"}, v("voice_a")]}]}]}
        self.assertEqual(len(product_web.converted_voices(b)), 3)

    def test_feedback_accepts_the_unaligned_backing(self):
        body = {"song": "test_song", "recipe": {"timebase": "orig", "vocal": "orig", "accompaniment": "ambient_musicgen",
                                                "rain": False}, "verdict": "change"}
        st, r = self.http.json("POST", "/api/product/feedback", body)
        self.assertEqual(st, 200, r)

    def test_plugins(self):
        type(self).weather_ok = False
        st, p = self.http.json("GET", "/api/product/plugins")
        self.assertEqual([l["id"] for l in p["layers"]], ["triggers", "audio_ml", "output"])
        by = {}
        for l in p["layers"]:
            for x in l["plugins"]:
                for k in ("id", "name_zh", "name_en", "where", "status", "detail_zh", "detail_en", "io_zh", "io_en"):
                    self.assertIn(k, x)
                self.assertIn(x["status"], STATUSES)
                self.assertIn(x["where"], {"mac", "colab", "browser", "board"})
                by[x["id"]] = x
        self.assertEqual(by["weather"]["status"], "not_connected")
        self.assertEqual(by["seed_vc"]["status"], "precomputed")
        self.assertEqual(by["musicgen"]["status"], "precomputed")
        self.assertEqual(by["device_button"]["status"], "simulated")
        for b in ("board_oled", "board_rgb", "board_speaker"):
            self.assertEqual(by[b]["status"], "not_connected")
        self.assertTrue(all(set(a) == {"route", "zh", "en"} for a in p["api"]))

    # -------------------------------------------------------------- logs, limits, isolation
    def test_clientlog_and_limits(self):
        st, d = self.http.json("POST", "/api/product/clientlog", {"browser": "test", "missing": []})
        self.assertEqual((st, d["ok"]), (200, True))
        lines = (self.runs / "product_client.log").read_text().splitlines()
        self.assertIn('"browser": "test"', json.loads(lines[-1])["line"])
        st, h, data = self.http.req("POST", "/api/product/event", b"x" * (1024 * 1024 + 1))
        self.assertEqual(st, 413)
        st, h, data = self.http.req("POST", "/api/product/event", b"{not json")
        self.assertEqual(st, 400)
        st, h, data = self.http.req("POST", "/api/product/event", b"[1]")
        self.assertEqual(st, 400)

    def test_no_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            app = webapp.App(store=ClipStore(Path(d) / "clips"))
            app.product_runs = Path(d) / "runs"
            app.product_songs = Path(d) / "songs"
            app.product_clock = self.clock
            app.product_weather_fetch = lambda *a: RAW
            app.product_idle_reader = lambda: 1.0
            srv, th, h = start(app)
            try:
                st, i = h.json("GET", "/api/product/info")
                self.assertEqual((st, i["bundle"]["source"], i["bundle"]["songs"]), (200, "none", []))
                self.assertEqual(h.json("GET", "/api/product/analysis?song=x")[0], 404)
                self.assertEqual(h.json("GET", "/api/product/mix?song=x&acc=y")[0], 404)
                st, c = h.json("GET", "/api/product/context")
                self.assertEqual((st, c["suggestion"]), (200, None))
                st, e = h.json("POST", "/api/product/event", {"type": "done"})
                self.assertEqual((st, e["note_index"]), (200, None))
                self.assertEqual(h.json("GET", "/api/product/device")[0], 200)
            finally:
                stop(srv, th)

    def test_hook_isolation(self):
        saved = sys.modules.get("duet_host.product_web")
        import duet_host
        saved_attr = getattr(duet_host, "product_web", None)
        sys.modules["duet_host.product_web"] = None              # importing it now fails
        if saved_attr is not None:
            delattr(duet_host, "product_web")
        try:
            st, h, data = self.http.req("GET", "/api/product/info")
            self.assertEqual(st, 500)
            self.assertIn("product is unavailable", json.loads(data)["error"])
            st, h, data = self.http.req("POST", "/api/product/event", {"type": "done"})
            self.assertEqual(st, 500)
            self.assertEqual(self.http.req("GET", "/")[0], 200)
            self.assertEqual(self.http.req("GET", "/api/state")[0], 200)
        finally:
            sys.modules["duet_host.product_web"] = saved
            if saved_attr is not None:
                duet_host.product_web = saved_attr
        self.assertEqual(self.http.req("GET", "/api/product/day")[0], 200)

    def test_real_local_bundle_readonly(self):
        local = ROOT / "songs" / "bundle_local"
        if not local.is_dir():
            print("SKIPPED: songs/bundle_local not built")
            return
        with tempfile.TemporaryDirectory() as d:
            app = webapp.App(store=ClipStore(Path(d) / "clips"))
            app.product_runs = Path(d) / "runs"
            app.product_songs = ROOT / "songs"
            app.product_clock = self.clock
            app.product_weather_fetch = lambda *a: RAW
            app.product_idle_reader = lambda: 1.0
            srv, th, h = start(app)
            try:
                st, i = h.json("GET", "/api/product/info")
                self.assertEqual(st, 200)
                self.assertIn(i["bundle"]["source"], ("colab", "local-fallback"))
                url = i["bundle"]["songs"][0]["timebases"][0]["vocals"][0]["url"]
                st, hd, data = h.req("GET", url, headers={"Range": "bytes=0-3"})
                self.assertEqual((st, data), (206, b"fLaC"))
            finally:
                stop(srv, th)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=1, exit=True)
