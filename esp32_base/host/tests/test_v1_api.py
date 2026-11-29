"""Tests of the Duet 1.0 HTTP API through the REAL panel server (webapp.serve -> ThreadingHTTPServer) in-process on
an ephemeral port of 127.0.0.1. Plain unittest.

    cd host && $PY tests/test_v1_api.py            (prints OK)

No link target: the App is built exactly as webapp.main builds it (webapp.serve(port, App(store))) and nothing
connects, so no serial port is opened (checked: app.link stays None). Clips, job records, the v1 preferences and
the v1 logs all go to a temporary directory; the real runs/v1_preferences.json, v1_server.log and v1_client.log are
not touched (checked). Uploads are made in memory (a 6 s WAV) and from the analyze agent's MP3 fixture
runs/v1_tmp/analyze_rt.mp3 (if it is missing an MP3 is made in memory with ffmpeg; without ffmpeg that part is
SKIPPED with a message). Uses http.client, not urllib: this Mac's shell exports HTTP_PROXY.

The page-shape test compares real replies with the fixture shapes of tests/v1_ui_test.js field for field, and also
greps v1_ui.js / v1_scene.js for the fields they read off info / skeleton / harmony / render / frame / resp objects.
"""
import http.client
import io
import json
import math
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
ROOT = HOST.parent
sys.path.insert(0, str(HOST))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from duet_host import runlog, v1_demos, v1_engine, v1_state, webapp  # noqa: E402
from duet_host.clips import ClipStore  # noqa: E402

WEBV1 = HOST / "duet_host" / "web" / "v1"
MP3 = ROOT / "runs" / "v1_tmp" / "analyze_rt.mp3"
REAL_FILES = [ROOT / "runs" / n for n in ("v1_preferences.json", "v1_server.log", "v1_client.log")]
STEMS = v1_engine.STEMS


class Http:
    def __init__(self, port):
        self.port = port

    def req(self, method, path, body=None, headers=None, timeout=120):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
                headers = {"Content-Type": "application/json", **(headers or {})}
            c.request(method, path, body=body, headers=headers or {})
            r = c.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        finally:
            c.close()

    def json(self, method, path, body=None, headers=None):
        st, h, data = self.req(method, path, body, headers)
        return st, json.loads(data)


def _stat(p):
    return (p.stat().st_size, p.stat().st_mtime_ns) if p.exists() else None


class TestV1Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real_before = {p: _stat(p) for p in REAL_FILES}
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.old_runs = runlog.RUNS
        runlog.RUNS = tmp / "runs"
        app = webapp.App(store=ClipStore(tmp / "clips"))
        app.v1_prefs_path = tmp / "v1_preferences.json"
        app.v1_log_dir = tmp / "logs"
        cls.app = app
        cls.logs = tmp / "logs"
        cls.srv = webapp.serve(0, app)
        cls.th = threading.Thread(target=cls.srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        cls.th.start()
        cls.http = Http(cls.srv.server_address[1])
        t0 = time.perf_counter()
        st, cls.info = cls.http.json("GET", "/api/v1/info")          # starts the warm-up
        assert st == 200, cls.info
        cls.t_info = time.perf_counter() - t0
        th = app.v1_warm_thread
        th.join(timeout=180)                                           # tests patch the engine: wait for it
        cls.warm = cls.http.json("GET", "/api/v1/status")[1]
        t0 = time.perf_counter()
        st, cls.pop = cls.http.json("POST", "/api/v1/open", {"demo": "pop"})
        assert st == 200, cls.pop
        cls.t_open = time.perf_counter() - t0

    @classmethod
    def tearDownClass(cls):
        try:
            cls.srv.shutdown()
            cls.srv.server_close()
            cls.th.join(timeout=5)
        finally:
            cls.app.disconnect(quiet=True)
            th = getattr(cls.app, "v1_warm_thread", None)
            if th is not None:
                th.join(timeout=120)
            runlog.RUNS = cls.old_runs
            cls.tmp.cleanup()

    def render(self, **kw):
        body = {"session": self.pop["session"], "settings": v1_state.default_settings()}
        body.update(kw)
        st, r = self.http.json("POST", "/api/v1/render", body)
        self.assertEqual(st, 200, r)
        return r

    # -------------------------------------------------------------- pages
    def test_pages_and_static(self):
        for p in ("/v1", "/v1/"):
            st, h, data = self.http.req("GET", p)
            self.assertEqual(st, 200)
            self.assertTrue(h["Content-Type"].startswith("text/html"))
            self.assertIn(b"/v1/static/v1_ui.js", data)
        for f in sorted(WEBV1.glob("*.js")):
            st, h, data = self.http.req("GET", "/v1/static/" + f.name)
            self.assertEqual(st, 200, f.name)
            self.assertTrue(h["Content-Type"].startswith("application/javascript"), h["Content-Type"])
            self.assertEqual(data, f.read_bytes())
        for bad in ("/v1/static/../v1.html", "/v1/static/..%2Fv1.html", "/v1/static/%2e%2e%2fwebapp.py",
                    "/v1/static/../../webapp.py", "/v1/static/.hidden", "/v1/static/", "/v1/static/nope.js",
                    "/v1/static/v1%2Fv1_ui.js", "/v1/elsewhere"):
            st, h, data = self.http.req("GET", bad)
            self.assertEqual(st, 404, bad)
            self.assertIn("error", json.loads(data))
        html = (HOST / "duet_host" / "web" / "v1.html").read_text(encoding="utf-8")
        for src in re.findall(r'(?:src|href)="(/v1/static/[^"]+)"', html):
            self.assertEqual(self.http.req("GET", src)[0], 200, src)

    def test_old_endpoints_still_answer(self):
        st, h, data = self.http.req("GET", "/")
        self.assertEqual(st, 200)
        self.assertIn(b"<html", data.lower())
        st, h, data = self.http.req("GET", "/dev")
        self.assertEqual(st, 200)
        st, state = self.http.json("GET", "/api/state")
        self.assertEqual(st, 200)
        self.assertIn("live", state)
        st, j = self.http.json("GET", "/api/nope")
        self.assertEqual(st, 404)
        self.assertIsNone(self.app.link)                       # nothing was connected

    # -------------------------------------------------------------- info, open, render, stems
    def test_info(self):
        i = self.info
        self.assertEqual(i["version"], "1.0.0")
        self.assertEqual([d["id"] for d in i["demos"]], ["bach", "pop", "jazz"])
        self.assertEqual([p["id"] for p in i["prisms"]], ["morning", "focus", "rainy", "night"])
        self.assertEqual(i["prisms"], v1_state.prism_list())
        self.assertEqual(i["default_settings"], v1_state.default_settings())
        self.assertEqual(i["stems"], STEMS)
        self.assertEqual(i["device"]["servo"], {"protocol": True, "firmware": False})
        self.assertEqual(i["device"]["oled"], {"protocol": False, "firmware": False})
        self.assertTrue(i["device"]["note_zh"] and i["device"]["note_en"])

    def test_warm_up_runs_in_background(self):
        st = self.warm
        self.assertEqual(st["warm"], "warm", st)
        self.assertLess(self.t_info, 2.0)                  # /info answers at once, the warm-up runs behind it
        self.assertLess(self.t_open, 0.5)                  # pop was analysed by the warm-up: no second analysis
        print(f"warm-up: {st['warm_seconds']} s in the background; /info {self.t_info:.2f} s; "
              f"/open pop after warm-up {self.t_open:.3f} s", flush=True)
        t0 = time.perf_counter()
        st, j = self.http.json("POST", "/api/v1/open", {"demo": "bach"})
        print(f"/open bach after warm-up (cached if an earlier test opened it) {time.perf_counter() - t0:.2f} s", flush=True)

    def test_broken_v1_module_does_not_break_the_panel(self):
        import duet_host
        saved_mod, saved_attr = sys.modules.get("duet_host.v1_web"), getattr(duet_host, "v1_web", None)
        sys.modules["duet_host.v1_web"] = None             # makes "from . import v1_web" raise ImportError
        if hasattr(duet_host, "v1_web"):
            delattr(duet_host, "v1_web")
        try:
            st, j = self.http.json("GET", "/api/v1/info")
            self.assertEqual(st, 500)
            self.assertIn("v1 is unavailable", j["error"])
            st, j = self.http.json("POST", "/api/v1/render", {"session": "x"})
            self.assertEqual(st, 500)
            self.assertEqual(self.http.req("GET", "/")[0], 200)
            self.assertEqual(self.http.json("GET", "/api/state")[0], 200)
        finally:
            sys.modules["duet_host.v1_web"] = saved_mod
            if saved_attr is not None:
                duet_host.v1_web = saved_attr
        self.assertEqual(self.http.json("GET", "/api/v1/info")[0], 200)

    def test_open_render_stems(self):
        p = self.pop
        self.assertEqual(set(p), {"session", "skeleton", "harmony", "pickup_beats", "timing"})
        t0 = time.perf_counter()
        r = self.render()
        dt = time.perf_counter() - t0
        n = int(round(r["duration"] * r["sr"]))
        self.assertEqual(len(r["frames"]), math.ceil(n * 20 / r["sr"]))
        for s in STEMS:
            st, h, data = self.http.req("GET", f"/api/v1/stem?render={r['render_id']}&stem={s}")
            self.assertEqual(st, 200)
            self.assertEqual(h["Content-Type"], "audio/wav")
            y, sr = sf.read(io.BytesIO(data), dtype="float32")
            self.assertEqual(sr, 22050)
            self.assertEqual(len(y), n, s)
            self.assertTrue(np.isfinite(y).all())
        st, h, data = self.http.req("HEAD", f"/api/v1/stem?render={r['render_id']}&stem=melody")
        self.assertEqual(st, 200)
        self.assertEqual(data, b"")
        print(f"HTTP render (pop, defaults): {dt:.2f} s", flush=True)
        # same request -> same render id (cached)
        self.assertEqual(self.render()["render_id"], r["render_id"])
        # loop render and cycle
        lp = self.render(loop={"bar0": 0, "bar1": 2}, cycle=1)
        self.assertEqual(lp["loop"]["bar0"], 0)
        self.assertEqual(lp["cycle"], 1)
        self.assertEqual(lp["beat_times"][0], 0.0)
        st, j = self.http.json("POST", "/api/v1/render", {"session": p["session"], "loop": {"bar0": 5, "bar1": 2}})
        self.assertEqual(st, 400, j)

    def test_ab(self):
        st, ab = self.http.json("POST", "/api/v1/ab", {"session": self.pop["session"],
                                                       "settings": v1_state.prism_settings("morning")})
        self.assertEqual(st, 200, ab)
        self.assertEqual(set(ab), {"cdr061", "v1"})
        self.assertEqual(ab["cdr061"]["settings"]["voice"], "cdr061")
        self.assertEqual(ab["v1"]["settings"]["voice"], "v1")
        self.assertEqual(ab["cdr061"]["duration"], ab["v1"]["duration"])

    def test_open_notes_and_demos(self):
        notes = [{"on": 0.5 * i, "off": 0.5 * i + 0.45, "midi": m} for i, m in enumerate([60, 62, 64, 65, 67, 65, 64,
                                                                                          62, 60, 64, 67, 72])]
        st, j = self.http.json("POST", "/api/v1/open", {"notes": notes, "bpm": 120, "name": "tune"})
        self.assertEqual(st, 200, j)
        self.assertFalse(j["skeleton"]["has_audio"])
        r = self.http.json("POST", "/api/v1/render", {"session": j["session"]})[1]
        self.assertGreater(len(r["frames"]), 10)
        for d in ("bach", "jazz"):
            st, j = self.http.json("POST", "/api/v1/open", {"demo": d})
            self.assertEqual(st, 200)
            self.assertEqual(j["skeleton"]["source"]["name"], d)
        st, j = self.http.json("POST", "/api/v1/open", {"session": self.pop["session"]})
        self.assertEqual((st, j["session"]), (200, self.pop["session"]))

    def test_midi_upload(self):
        """A Standard MIDI File (melody + chord track + drum channel, made in memory with mido) opens as notes."""
        import mido
        mf = mido.MidiFile(ticks_per_beat=480)
        meta, mel, chd = mido.MidiTrack(), mido.MidiTrack(), mido.MidiTrack()
        mf.tracks += [meta, mel, chd]
        meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(90)))
        tune = [67, 69, 71, 72, 74, 72, 71, 69, 67, 71, 74, 79, 78, 74, 66, 67]
        for m in tune:                                     # quarter notes, G major line
            mel.append(mido.Message("note_on", channel=0, note=m, velocity=90, time=0))
            mel.append(mido.Message("note_off", channel=0, note=m, velocity=0, time=480))
        for bar, ch in enumerate([[55, 59, 62], [48, 52, 55], [50, 54, 57], [55, 59, 62]]):
            for i, m in enumerate(ch):
                chd.append(mido.Message("note_on", channel=1, note=m, velocity=60, time=0))
            for i, m in enumerate(ch):
                chd.append(mido.Message("note_off", channel=1, note=m, velocity=0, time=1920 if i == 0 else 0))
            chd.append(mido.Message("note_on", channel=9, note=36, velocity=100, time=0))     # drums: ignored
            chd.append(mido.Message("note_off", channel=9, note=36, velocity=0, time=0))
        bio = io.BytesIO()
        mf.save(file=bio)
        st, j = self.http.json("POST", "/api/v1/upload?name=tune.mid", bio.getvalue(),
                               {"Content-Type": "application/octet-stream"})
        self.assertEqual(st, 200, j)
        sk = j["skeleton"]
        self.assertEqual(set(j), {"session", "skeleton", "harmony", "pickup_beats", "timing"})
        self.assertEqual(sk["source"]["kind"], "notes")
        self.assertIn("MIDI", sk["source"]["note"])
        self.assertFalse(sk["has_audio"])
        self.assertEqual([n["midi"] for n in sk["melody"]], tune)        # skyline = the melody, not the chords
        self.assertAlmostEqual(sk["bpm"], 90.0, delta=0.5)
        self.assertEqual(sk["tonic"], 7)
        st, r = self.http.json("POST", "/api/v1/render", {"session": j["session"]})
        self.assertEqual(st, 200, r)
        self.assertGreater(r["duration"], 10.0)
        st, j = self.http.json("POST", "/api/v1/upload?name=bad.mid", b"MThd garbage",
                               {"Content-Type": "application/octet-stream"})
        self.assertEqual(st, 400, j)

    def test_uploads(self):
        y, sr = v1_demos.demo_audio("pop")
        buf = io.BytesIO()
        sf.write(buf, y[:6 * sr], sr, format="WAV", subtype="PCM_16")
        st, j = self.http.json("POST", "/api/v1/upload?name=clip.wav", buf.getvalue(),
                               {"Content-Type": "application/octet-stream"})
        self.assertEqual(st, 200, j)
        self.assertTrue(j["skeleton"]["has_audio"])
        self.assertEqual(j["skeleton"]["source"]["name"], "clip.wav")
        r = self.http.json("POST", "/api/v1/render", {"session": j["session"]})[1]
        st, h, data = self.http.req("GET", f"/api/v1/stem?render={r['render_id']}&stem=source")
        ys, _ = sf.read(io.BytesIO(data), dtype="float32")
        self.assertGreater(float(np.sqrt(np.mean(ys ** 2))), 1e-3)
        mp3 = MP3.read_bytes() if MP3.exists() else None
        if mp3 is None and shutil.which("ffmpeg"):
            p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "f32le", "-ar", "22050", "-ac", "1",
                                "-i", "pipe:0", "-f", "mp3", "pipe:1"], input=y[:6 * sr].tobytes(),
                               capture_output=True, timeout=60)
            mp3 = p.stdout if p.returncode == 0 else None
        if mp3 is None:
            print("SKIPPED: MP3 upload (no fixture runs/v1_tmp/analyze_rt.mp3 and no ffmpeg)", flush=True)
        else:
            st, j = self.http.json("POST", "/api/v1/upload?name=song.mp3", mp3)
            self.assertEqual(st, 200, j)
            self.assertTrue(j["skeleton"]["has_audio"])
            self.assertGreater(j["skeleton"]["duration"], 1.0)
        st, j = self.http.json("POST", "/api/v1/upload?name=x.wav", b"")
        self.assertEqual(st, 400)
        st, j = self.http.json("POST", "/api/v1/upload?name=x.wav", b"this is not audio at all" * 50)
        self.assertEqual(st, 400, j)

    def test_upload_too_large(self):
        big = b"\0" * (40 * 1024 * 1024 + 1)
        st, j = self.http.json("POST", "/api/v1/upload?name=big.wav", big)
        self.assertEqual(st, 413)
        self.assertIn("error", j)

    # -------------------------------------------------------------- errors
    def test_error_codes(self):
        cases = [
            ("POST", "/api/v1/render", {"session": "nope"}, 404),
            ("GET", "/api/v1/stem?render=nope&stem=melody", None, 404),
            ("GET", "/api/v1/stem?render=x", None, 400),
            ("POST", "/api/v1/open", {"demo": "nope"}, 404),
            ("POST", "/api/v1/open", {}, 400),
            ("POST", "/api/v1/open", {"notes": [{"on": 1}]}, 400),
            ("POST", "/api/v1/keys/note", {"keys": "nope", "midi": 60, "t": 0}, 404),
            ("POST", "/api/v1/keys/start", {"voice": "nope"}, 400),
            ("POST", "/api/v1/feedback", {"verdict": "meh"}, 400),
            ("POST", "/api/v1/render", {"session": self.pop["session"], "settings": [1]}, 400),
            ("GET", "/api/v1/nope", None, 404),
            ("POST", "/api/v1/nope", {}, 404),
        ]
        for m, p, b, code in cases:
            st, j = self.http.json(m, p, b)
            self.assertEqual(st, code, (m, p, j))
            self.assertIsInstance(j.get("error"), str)
        for raw in (b"{not json", b"[1, 2]", b"\xff\xfe"):
            st, h, data = self.http.req("POST", "/api/v1/render", raw, {"Content-Type": "application/json"})
            self.assertEqual(st, 400, raw)
            self.assertIn("error", json.loads(data))

    def test_500_is_json_and_logged(self):
        eng = self.app.v1_engine
        orig = eng.render

        def boom(*a, **k):
            raise ZeroDivisionError("planted failure")
        eng.render = boom
        try:
            st, j = self.http.json("POST", "/api/v1/render", {"session": self.pop["session"]})
        finally:
            eng.render = orig
        self.assertEqual(st, 500)
        self.assertIn("planted failure", j["error"])
        log = (self.logs / "v1_server.log").read_text(encoding="utf-8")
        self.assertIn("500 POST /api/v1/render: ZeroDivisionError: planted failure", log)
        self.assertIn("Traceback", log)

    # -------------------------------------------------------------- keys, context, feedback, clientlog
    def test_keys(self):
        st, j = self.http.json("POST", "/api/v1/keys/start", {"tonic": 7, "voice": "v1"})
        self.assertEqual(st, 200)
        k = j["keys"]
        for i, m in enumerate([67, 71, 74, 72]):
            st, r = self.http.json("POST", "/api/v1/keys/note", {"keys": k, "midi": m, "t": 1.7e9 + 0.4 * i})
            self.assertEqual(st, 200, r)
            self.assertTrue(1 <= len(r["harmony"]) <= 3)
            self.assertEqual(set(r["chord"]), {"z", "roman", "name"})
            self.assertLess(r["latency_ms"], 10)

    def test_context_and_feedback(self):
        st, j = self.http.json("GET", "/api/v1/context")
        self.assertEqual(st, 200)
        self.assertEqual(set(j), {"context", "settings"})
        st, j = self.http.json("POST", "/api/v1/context", {"context": {"time_of_day": "evening", "preset": "rainy"}})
        self.assertEqual(st, 200)
        self.assertEqual(j["settings"], v1_state.prism_settings("rainy"))
        self.assertEqual(j["context"]["preset"], "rainy")
        ctx = {"time_of_day": "night", "preset": None, "energy": 0.2, "cognitive_load": 0.1}
        s0 = self.http.json("POST", "/api/v1/context", {"context": ctx})[1]["settings"]
        st, fb = self.http.json("POST", "/api/v1/feedback", {"session": self.pop["session"], "verdict": "dislike",
                                                             "context": ctx, "settings": s0})
        self.assertEqual(st, 200, fb)
        self.assertEqual(set(fb), {"settings", "variant", "history", "weights"})
        self.assertNotEqual(fb["settings"]["texture"], s0["texture"])
        self.assertGreaterEqual(fb["variant"], 1)
        self.assertEqual(fb["history"][-1]["verdict"], "dislike")
        s1 = self.http.json("POST", "/api/v1/context", {"context": ctx})[1]["settings"]
        self.assertNotEqual(s1, s0)                                   # settings_for moved after the dislike
        st, fb2 = self.http.json("POST", "/api/v1/feedback", {"verdict": "like", "context": ctx, "settings": s1})
        self.assertEqual(st, 200)
        self.assertEqual(len(fb2["history"]), len(fb["history"]) + 1)
        self.assertTrue((Path(self.tmp.name) / "v1_preferences.json").exists())

    def test_clientlog(self):
        st, j = self.http.json("POST", "/api/v1/clientlog", {"msg": "TypeError: x is undefined", "stack": "at f"})
        self.assertEqual((st, j), (200, {}))
        p = self.logs / "v1_client.log"
        rec = json.loads(p.read_text(encoding="utf-8").strip().splitlines()[-1])
        self.assertEqual(rec["msg"], "TypeError: x is undefined")
        long = "self-check " + "x" * 4200                       # the page posts a ~1 KB self-check line
        self.assertEqual(self.http.json("POST", "/api/v1/clientlog", {"msg": long})[1], {})
        rec = json.loads(p.read_text(encoding="utf-8").strip().splitlines()[-1])
        self.assertEqual(rec["msg"], long)
        # cap: a file at the cap is not appended to
        size = p.stat().st_size
        with open(p, "ab") as f:
            f.write(b"#" * (1024 * 1024 - size - 10))
        size = p.stat().st_size
        st, j = self.http.json("POST", "/api/v1/clientlog", {"msg": "one more line that does not fit"})
        self.assertEqual(st, 200)
        self.assertEqual(p.stat().st_size, size)
        self.assertLessEqual(size, 1024 * 1024)

    # -------------------------------------------------------------- page shapes
    def test_reply_shapes_match_the_page(self):
        """Field-for-field shapes of the fixtures in tests/v1_ui_test.js, then the fields v1_ui.js / v1_scene.js
        read (grep), all on REAL replies."""
        info = self.info
        sk, hm = self.pop["skeleton"], self.pop["harmony"]
        r = self.render(settings=v1_state.prism_settings("rainy"))
        fr = r["frames"][10]
        st, keys = self.http.json("POST", "/api/v1/keys/start", {"tonic": 7, "voice": "v1"})
        st, note = self.http.json("POST", "/api/v1/keys/note", {"keys": keys["keys"], "midi": 67, "t": 1.0})
        ctx = self.http.json("GET", "/api/v1/context")[1]
        fb = self.http.json("POST", "/api/v1/feedback", {"verdict": "like", "context": {"time_of_day": "day"},
                                                         "settings": v1_state.default_settings()})[1]
        ab = self.http.json("POST", "/api/v1/ab", {"session": self.pop["session"]})[1]

        def has(obj, keys, label):
            missing = [k for k in keys if k not in obj]
            self.assertEqual(missing, [], label)
        # fixture shapes (v1_ui_test.js: INFO, skeleton(), harmony(), makeRender(), route())
        has(info, ["version", "demos", "prisms", "default_settings", "stems", "device"], "info")
        for d in info["demos"]:
            has(d, ["id", "title_zh", "title_en"], "demo")
        for p in info["prisms"]:
            has(p, ["id", "title_zh", "title_en", "desc_zh", "desc_en", "settings"], "prism")
            has(p["settings"], list(v1_state.default_settings()), "prism settings")
        has(self.pop, ["session", "skeleton", "harmony"], "open")
        has(sk, ["id", "source", "duration", "bpm", "M", "beat_times", "tonic", "mode", "key_name", "key_confidence",
                 "melody", "chroma", "has_audio"], "skeleton")
        has(sk["source"], ["kind", "name"], "skeleton.source")
        for n in sk["melody"][:5]:
            has(n, ["on", "off", "midi", "b_on", "b_off"], "melody note")
        self.assertEqual(len(sk["chroma"][0]), 12)
        has(hm, ["chords", "tension", "surprise", "parts"], "harmony")
        has(hm["parts"], ["tension_terms"], "harmony.parts")
        for c in hm["chords"][:5]:
            has(c, ["k", "z", "roman", "name", "p", "belief"], "chord")
            self.assertEqual(len(c["belief"]), 7)
        has(r, ["render_id", "session", "settings", "sr", "duration", "stems", "frames_hz", "frames", "beat_times",
                "loop", "cycle", "arrangement"], "render")
        has(r["arrangement"]["stems"], ["melody", "harmony", "chords", "bass"], "arrangement")
        for e in r["arrangement"]["stems"]["melody"][:3]:
            has(e, ["b_on", "b_off", "midi", "vel"], "event")
        has(fr, ["t", "beat", "bar", "phase", "chord", "tension", "surprise", "levels", "servo_deg", "oled"], "frame")
        has(fr["chord"], ["z", "roman", "name"], "frame.chord")
        has(fr["levels"], STEMS, "frame.levels")
        has(ab, ["cdr061", "v1"], "ab")
        has(keys, ["keys"], "keys/start")
        has(note, ["harmony", "chord", "tension"], "keys/note")
        has(ctx, ["context", "settings"], "context")
        has(ctx["context"], ["time_of_day", "energy", "cognitive_load", "preset"], "context.context")
        has(fb, ["settings", "variant", "history", "weights"], "feedback")
        for h in fb["history"]:
            has(h, ["n", "score", "verdict"], "history")
        # the fields the page code reads
        src = {f: (WEBV1 / f).read_text(encoding="utf-8") for f in ("v1_ui.js", "v1_scene.js")}
        targets = {
            "info": (r"\b(?:S\.info|info)\.([a-zA-Z_]\w*)", [info]),
            "skeleton": (r"\b(?:S\.skeleton|sk)\.([a-zA-Z_]\w*)", [sk]),
            "harmony": (r"\b(?:S\.harmony|hm)\.([a-zA-Z_]\w*)", [hm]),
            "render": (r"\b(?:S\.render|render|rd)\.([a-zA-Z_]\w*)", [r]),
            "frame": (r"\b(?:frame|fr|f)\.([a-zA-Z_]\w*)", [fr]),
            "resp": (r"\bresp\.([a-zA-Z_]\w*)", [self.pop, note, fb, ab]),
        }
        not_fields = {"length", "then", "slice", "forEach", "map", "filter", "push", "indexOf", "concat", "call"}
        report = {}
        for name, (pat, objs) in targets.items():
            seen = set()
            for text in src.values():
                seen.update(re.findall(pat, text))
            seen -= not_fields
            report[name] = sorted(seen)
            for fld in seen:
                self.assertTrue(any(fld in o for o in objs), f"page reads {name}.{fld}; real reply lacks it")
        print("page fields checked: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in report.items()), flush=True)

    def test_zz_real_files_untouched(self):
        for p in REAL_FILES:
            self.assertEqual(_stat(p), self.real_before[p], f"{p} was modified by the test")


if __name__ == "__main__":
    res = unittest.main(exit=False, verbosity=1).result
    if res.wasSuccessful():
        print("OK")
        sys.exit(0)
    sys.exit(1)
