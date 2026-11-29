"""Tests of the Duet 1.0 engine (duet_host.v1_engine) and the device preview (v1_device). Plain unittest.

    cd host && $PY tests/test_v1_engine.py              run the tests (prints OK)
    cd host && $PY tests/test_v1_engine.py --calibrate  print the chord-accuracy scan used to choose OBS_SCALE

Everything is in memory (no audio files written, no hardware, no sound).

Chord accuracy is measured per beat against the chords the demos were WRITTEN with (test-side only; the engine never
sees them): bach = the best diatonic triad of Bach's four voices in each beat (template: chord tones minus 0.3 x
other notes, + a bonus when the bass has the root); pop and jazz = the roots of the chord lists in v1_demos
(_POP_CHORDS, _JAZZ_BARS; a 7th chord counts as its diatonic triad). A skeleton beat is compared with the score beat
under its midpoint. Thresholds: bach >= 0.60, pop >= 0.70, jazz >= 0.55. Chance is 1/7 = 0.14. The shipped scale
(10) measured bach 0.70 / pop 0.79 / jazz 0.60; the thresholds sit below the values of the 9..12 region of the scan
(bach 0.64-0.70, pop 0.79, jazz 0.60), so a little analysis noise does not flip them, while unit-sum chroma
(bach 0.27, pop 0.83, jazz 0.50) fails bach and jazz.
"""
import io
import json
import math
import sys
import threading
import time
import unittest
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))

import numpy as np  # noqa: E402

from duet_host import harmonizers, proto, v1_demos, v1_device, v1_engine, v1_hmm, v1_state  # noqa: E402
from duet_host.v1_theory import CT, MAJOR  # noqa: E402

SR = v1_engine.SR
STEMS = v1_engine.STEMS
PRISMS = ["morning", "focus", "rainy", "night"]
THRESH = {"bach": 0.60, "pop": 0.70, "jazz": 0.55}


# ------------------------------------------------------------------------------------------------ helpers
def reference_chords(name):
    """Intended chord per score beat (see module docstring) and seconds per score beat."""
    d = v1_demos.demo_parts(name)
    t = d["tonic"]
    spb = 60.0 / d["bpm"]
    if name == "pop":
        out = []
        for root, _ in v1_demos._POP_CHORDS:
            out += [MAJOR.index((root - t) % 12)] * 4
        return out, spb
    if name == "jazz":
        out = []
        for bar in v1_demos._JAZZ_BARS:
            for st, ln, roots, _ in bar:
                out += [MAJOR.index((roots[0] - t) % 12)] * int(ln)
        return out, spb
    out = []
    for b in range(d["n_beats"]):
        w = np.zeros(12)
        bass, blo = None, 999
        for pn, part in d["parts"].items():
            for on, du, m in part:
                ov = min(on + du, b + 1) - max(on, b)
                if ov <= 0:
                    continue
                w[(m - t) % 12] += (0.5 if pn == "melody" else 1.0) * ov
                if pn == "bass" and m < blo:
                    blo, bass = m, (m - t) % 12
        sc = []
        for z in range(7):
            s = sum(w[p] for p in CT[z]) - 0.3 * sum(w[p] for p in range(12) if p not in CT[z])
            if bass == MAJOR[z]:
                s += 0.2 * w.sum()
            sc.append(s)
        out.append(int(np.argmax(sc)))
    return out, spb


def accuracy(name, skeleton, z):
    ref, spb = reference_chords(name)
    bt = skeleton["beat_times"]
    ok = n = 0
    for k in range(len(bt) - 1):
        rb = int(0.5 * (bt[k] + bt[k + 1]) / spb)
        if rb < len(ref):
            n += 1
            ok += int(int(z[k]) == ref[rb])
    return ok / max(n, 1)


def decode(skeleton, scale, pickup, model):
    K = len(skeleton["beat_times"]) - 1
    M = skeleton["M"]
    obs = scale * np.asarray(skeleton["chroma"], dtype=float)
    z, _ = v1_hmm.chords_from_obs(obs, M, pos=[(k - pickup) % M for k in range(K)], model=model)
    return z


def rms(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


def log_spectrum(y, lo=110.0, hi=3000.0, res=0.1):
    """Magnitude on a log-frequency axis (res semitones per bin)."""
    Y = np.abs(np.fft.rfft(np.asarray(y, dtype=np.float64) * np.hanning(len(y))))
    f = np.fft.rfftfreq(len(y), 1.0 / SR)
    grid = lo * 2 ** (np.arange(0, 12 * math.log2(hi / lo), res) / 12)
    return np.log1p(np.interp(grid, f, Y))


def pitch_shift_semitones(a, b, res=0.1, max_shift=8.0):
    """Shift (semitones) that best maps the log spectrum of a onto b."""
    A, B = log_spectrum(a, res=res), log_spectrum(b, res=res)
    A, B = A - A.mean(), B - B.mean()
    best, bl = -1e18, 0
    m = int(max_shift / res)
    for lag in range(-m, m + 1):
        if lag >= 0:
            v = float(np.dot(A[:len(A) - lag], B[lag:]))
        else:
            v = float(np.dot(A[-lag:], B[:len(B) + lag]))
        if v > best:
            best, bl = v, lag
    return bl * res


# ------------------------------------------------------------------------------------------------ tests
class TestEngine(unittest.TestCase):
    eng = None
    sess = {}

    @classmethod
    def setUpClass(cls):
        cls.eng = v1_engine.Engine()
        cls.timing = {}
        for name in v1_demos.DEMO_IDS:
            t0 = time.perf_counter()
            cls.sess[name] = cls.eng.open_demo(name)
            t1 = time.perf_counter()
            cls.eng.render(cls.sess[name]["session"], v1_state.default_settings())
            cls.timing[name] = (t1 - t0, time.perf_counter() - t1)
        print("timing (first engine, cold process): " + ", ".join(
            f"{n}: open {a:.2f} s, render {b:.2f} s" for n, (a, b) in cls.timing.items()), flush=True)

    def sid(self, name):
        return self.sess[name]["session"]

    def stems(self, r):
        return {s: self.eng.stem_array(r["render_id"], s) for s in STEMS}

    def check_render(self, r, label, expect_audio=("melody", "harmony", "chords", "bass", "source"),
                     expect_silent=()):
        st = self.stems(r)
        n = int(round(r["duration"] * SR))
        for s in STEMS:
            self.assertEqual(len(st[s]), n, f"{label}: stem {s} length")
            self.assertTrue(np.isfinite(st[s]).all(), f"{label}: {s} NaN")
        mix = sum(st[s].astype(np.float64) for s in STEMS)
        self.assertLess(float(np.max(np.abs(mix))), 0.9, f"{label}: mix peak")
        for s in expect_audio:
            self.assertGreater(rms(st[s]), 1e-3, f"{label}: {s} should sound")
        for s in expect_silent:
            self.assertEqual(float(np.max(np.abs(st[s]))), 0.0, f"{label}: {s} should be silent")
        self.assertEqual(len(r["frames"]), math.ceil(n * 20 / SR), f"{label}: frame count")
        self.assertEqual(len(r["frames"]), math.ceil(r["duration"] * 20 - 1e-9), f"{label}: frames = ceil(dur*20)")
        for f in r["frames"]:
            self.assertTrue(70 <= f["servo_deg"] <= 110 and isinstance(f["servo_deg"], int))
            self.assertEqual(len(f["oled"]), 4)
            for line in f["oled"]:
                self.assertLessEqual(len(line), 21, line)
                self.assertTrue(all(32 <= ord(c) < 127 for c in line), line)
            self.assertTrue(0 <= f["tension"] <= 1 and 0 <= f["surprise"] <= 1 and 0 <= f["phase"] < 1)
            self.assertEqual(set(f["levels"]), set(STEMS))
            self.assertTrue(all(0 <= v <= 1 for v in f["levels"].values()))
            self.assertEqual(f["bar"], f["beat"] // 4)
        json.dumps(r, allow_nan=False)
        self.assertEqual(r["stems"], STEMS)
        self.assertEqual(set(r["arrangement"]["stems"]), set(v1_engine.NOTE_STEMS))
        return st

    # -------------------------------------------------------------- analysis
    def test_chord_accuracy_per_demo(self):
        line = []
        for name in v1_demos.DEMO_IDS:
            sk = self.sess[name]["skeleton"]
            z = [c["z"] for c in self.sess[name]["harmony"]["chords"]]
            a = accuracy(name, sk, z)
            base = accuracy(name, sk, decode(sk, 1.0, self.sess[name]["pickup_beats"], self.eng.model))
            line.append(f"{name} {a:.2f} (unit-sum chroma {base:.2f})")
            self.assertGreaterEqual(a, THRESH[name], name)
        print("chord accuracy at OBS_SCALE %.0f: %s" % (v1_engine.OBS_SCALE, ", ".join(line)), flush=True)

    def test_pickup_for_bach(self):
        s = self.sess["bach"]
        self.assertEqual(s["pickup_beats"], 1)
        self.assertEqual(s["skeleton"]["pos"][:5], [3, 0, 1, 2, 3])
        self.assertEqual(self.sess["pop"]["pickup_beats"], 0)
        r = self.eng.render(self.sid("bach"), v1_state.default_settings())
        f0 = next(f for f in r["frames"] if f["beat"] == 0)
        f1 = next(f for f in r["frames"] if f["beat"] == 1)
        self.assertIn("bar 0.4", f0["oled"][1])
        self.assertIn("bar 1.1", f1["oled"][1])
        self.assertEqual(f1["bar"], 0)                # page / loop bars stay beat // M

    def test_tension_differs_between_demos(self):
        a = np.asarray(self.sess["bach"]["harmony"]["tension"])
        b = np.asarray(self.sess["jazz"]["harmony"]["tension"])
        n = min(len(a), len(b))
        self.assertGreater(float(np.mean(np.abs(a[:n] - b[:n]))), 0.03)
        for name in v1_demos.DEMO_IDS:
            h = self.sess[name]["harmony"]
            K = len(self.sess[name]["skeleton"]["beat_times"]) - 1
            self.assertEqual(len(h["chords"]), K)
            self.assertEqual(len(h["tension"]), K)
            self.assertGreater(float(np.std(h["tension"])), 0.02, name)
            self.assertGreater(len(set(c["z"] for c in h["chords"])), 2, name)

    # -------------------------------------------------------------- renders
    def test_render_defaults_and_prisms(self):
        for name in v1_demos.DEMO_IDS:
            r = self.eng.render(self.sid(name), v1_state.default_settings())
            self.check_render(r, f"{name}/default", expect_silent=("air",))
            for p in PRISMS:
                s = v1_state.prism_settings(p)
                r = self.eng.render(self.sid(name), s)
                self.check_render(r, f"{name}/{p}", expect_silent=() if s["air"] > 0 else ("air",),
                                  expect_audio=("melody", "harmony", "chords", "bass", "source")
                                  + (("air",) if s["air"] > 0 else ()))
                self.assertEqual(r["settings"], s)

    def test_duration_scales_with_tempo(self):
        s = v1_state.default_settings()
        r1 = self.eng.render(self.sid("pop"), s)
        r2 = self.eng.render(self.sid("pop"), dict(s, tempo=0.8))
        r3 = self.eng.render(self.sid("pop"), dict(s, tempo=1.25))
        self.assertAlmostEqual(r2["duration"] / r1["duration"], 1 / 0.8, delta=1e-4)
        self.assertAlmostEqual(r3["duration"] / r1["duration"], 1 / 1.25, delta=1e-4)
        self.assertAlmostEqual(r2["beat_times"][-1] * 0.8, r1["beat_times"][-1], delta=1e-4)

    def test_transpose_moves_melody_keeps_duration(self):
        s = v1_state.default_settings()
        r0 = self.eng.render(self.sid("pop"), s)
        r3 = self.eng.render(self.sid("pop"), dict(s, transpose=3))
        self.assertEqual(r0["duration"], r3["duration"])
        m0 = [e["midi"] for e in r0["arrangement"]["stems"]["melody"]]
        m3 = [e["midi"] for e in r3["arrangement"]["stems"]["melody"]]
        self.assertEqual([b - a for a, b in zip(m0, m3)], [3] * len(m0))
        shift = pitch_shift_semitones(self.eng.stem_array(r0["render_id"], "melody"),
                                      self.eng.stem_array(r3["render_id"], "melody"))
        self.assertAlmostEqual(shift, 3.0, delta=0.25)
        src = pitch_shift_semitones(self.eng.stem_array(r0["render_id"], "source"),
                                    self.eng.stem_array(r3["render_id"], "source"))
        self.assertAlmostEqual(src, 3.0, delta=0.35)

    def test_perc_zero_lowers_high_band_of_source(self):
        s = v1_state.default_settings()
        hi = []
        for perc in (1.0, 0.0):
            y = self.eng.stem_array(self.eng.render(self.sid("pop"), dict(s, perc=perc))["render_id"], "source")
            Y = np.abs(np.fft.rfft(y.astype(np.float64))) ** 2
            f = np.fft.rfftfreq(len(y), 1.0 / SR)
            hi.append(float(Y[f > 5000].sum()))
        self.assertLess(hi[1], 0.5 * hi[0])

    def test_cdr061_vs_v1(self):
        ab = self.eng.ab(self.sid("jazz"), v1_state.prism_settings("rainy"))
        c, v = ab["cdr061"], ab["v1"]
        self.assertNotEqual(c["render_id"], v["render_id"])
        self.assertEqual(c["duration"], v["duration"])
        self.assertEqual(c["settings"]["tempo"], v["settings"]["tempo"])
        self.assertEqual(c["settings"]["transpose"], v["settings"]["transpose"])
        self.assertEqual(c["settings"]["voice"], "cdr061")
        sc = self.check_render(c, "cdr061", expect_audio=("melody", "harmony"),
                               expect_silent=("chords", "bass", "source", "air"))
        # A/B is Duet vs Duet on the same melody: the v1 side plays without the recording and the ambience
        sv = self.check_render(v, "v1", expect_audio=("melody", "harmony", "chords", "bass"),
                               expect_silent=("source", "air"))
        self.assertGreater(rms(sc["melody"] - sv["melody"]), 1e-3)
        self.assertEqual(c["arrangement"]["stems"]["chords"], [])
        self.assertEqual(c["arrangement"]["stems"]["bass"], [])
        # the 0.6.1 rule: third below every melody note (same melody timing)
        tb = harmonizers.ThirdBelow()
        tb.start({"tonic": self.sess["jazz"]["skeleton"]["tonic"]})
        tr = c["settings"]["transpose"]
        mel, har = c["arrangement"]["stems"]["melody"], c["arrangement"]["stems"]["harmony"]
        self.assertEqual(len(mel), len(har))
        # arrange works before transpose: compare in untransposed pitches (folding aside)
        exp = [tb.step(i, e["b_on"], e["midi"] - tr, 0) for i, e in enumerate(mel)]
        got = [e["midi"] - tr for e in har]
        self.assertGreaterEqual(np.mean([a % 12 == b % 12 for a, b in zip(exp, got)]), 0.99)

    def test_loop_length_and_seam(self):
        s = v1_state.prism_settings("rainy")
        sid = self.sid("pop")
        full = self.eng.render(sid, s)
        lp = self.eng.render(sid, s, loop={"bar0": 1, "bar1": 3})
        bt = np.asarray(self.sess["pop"]["skeleton"]["beat_times"]) / s["tempo"]
        n = int(round((bt[12] - bt[4]) * SR))
        self.assertEqual(int(round(lp["duration"] * SR)), n)
        st = self.check_render(lp, "loop", expect_audio=STEMS)
        self.assertEqual(lp["loop"]["bar0"], 1)
        self.assertEqual(lp["loop"]["bar1"], 3)
        self.assertAlmostEqual(lp["beat_times"][0], 0.0)
        self.assertEqual(len(lp["beat_times"]), 9)
        self.assertEqual({f["beat"] for f in lp["frames"]}, set(range(4, 12)))
        for e in lp["arrangement"]["stems"]["bass"]:
            self.assertTrue(4 <= e["b_on"] < 12 and e["b_off"] <= 12)
        mix = sum(st[k].astype(np.float64) for k in STEMS)
        fs = self.stems(full)
        w = int(0.05 * SR)
        i1 = int(round(bt[12] * SR))
        for k, y in list(st.items()) + [("mix", mix)]:
            y = np.asarray(y, dtype=np.float64)
            step = float(np.percentile(np.abs(np.diff(y)), 99.9))
            self.assertLessEqual(abs(y[0] - y[-1]), max(step, 1e-4), f"seam jump {k}")
        for k in ("source", "air"):
            seam = 20 * math.log10((rms(st[k][-w:]) + 1e-9) / (rms(st[k][:w]) + 1e-9))
            f = fs[k]
            nat = 20 * math.log10((rms(f[i1 - w:i1]) + 1e-9) / (rms(f[i1:i1 + w]) + 1e-9))
            self.assertLess(abs(seam - nat), 2.0, f"{k}: seam {seam:.2f} dB vs continuous {nat:.2f} dB")
        # stationary stem: the literal criterion (last vs first 50 ms of the loop)
        air = 20 * math.log10(rms(st["air"][-w:]) / rms(st["air"][:w]))
        self.assertLess(abs(air), 2.0, f"air seam {air:.2f} dB")
        seam = lp["loop"]["seam"]
        self.assertLessEqual(seam["jump"], seam["step_p999"])
        fmix = sum(fs[k].astype(np.float64) for k in STEMS)
        nat = 20 * math.log10(rms(fmix[i1 - w:i1]) / rms(fmix[i1:i1 + w]))
        print(f"loop seam (pop, rainy, bars 1-3): mix last/first 50 ms {seam['rms_db_diff']:+.2f} dB "
              f"(the continuous render at the same bar line: {nat:+.2f} dB), air {air:+.2f} dB, "
              f"jump {seam['jump']:.4f} vs 99.9th pct step {seam['step_p999']:.4f}", flush=True)
        # a tied chord struck before bar0 is struck again at the loop start: no hole at the start
        self.assertGreater(rms(st["chords"][:int(0.3 * SR)]), 1e-3)

    def test_loop_at_song_start_and_end(self):
        s = v1_state.prism_settings("rainy")
        for name in ("pop", "bach"):
            K = len(self.sess[name]["skeleton"]["beat_times"]) - 1
            nb = math.ceil(K / 4)
            for lp in ({"bar0": 0, "bar1": 1}, {"bar0": nb - 2, "bar1": nb}, {"bar0": 0, "bar1": nb}):
                r = self.eng.render(self.sid(name), s, loop=lp)
                st = self.check_render(r, f"{name} loop {lp}", expect_audio=("melody", "source", "air"))
                for k, y in list(st.items()) + [("mix", sum(st[k].astype(np.float64) for k in STEMS))]:
                    y = np.asarray(y, dtype=np.float64)
                    step = float(np.percentile(np.abs(np.diff(y)), 99.9))
                    self.assertLessEqual(abs(y[0] - y[-1]), max(step, 1e-4), f"{name} {lp} seam jump {k}")

    def test_loop_bad_ranges(self):
        for bad in ({"bar0": 3, "bar1": 3}, {"bar0": -1, "bar1": 2}, {"bar0": 0, "bar1": 999}, {"bar0": "x"}, [1]):
            with self.assertRaises(ValueError):
                self.eng.render(self.sid("pop"), None, loop=bad)

    def test_cycles(self):
        s = v1_state.default_settings()
        sid = self.sid("pop")
        a = self.eng.render(sid, s, loop={"bar0": 0, "bar1": 2}, cycle=0)
        b = self.eng.render(sid, s, loop={"bar0": 0, "bar1": 2}, cycle=1)
        self.assertNotEqual(a["arrangement"], b["arrangement"])
        self.assertNotEqual(self.eng.stem_wav(a["render_id"], "chords"), self.eng.stem_wav(b["render_id"], "chords"))
        self.assertEqual(a["duration"], b["duration"])
        e2 = v1_engine.Engine()
        sid2 = e2.open_demo("pop")["session"]
        self.assertEqual(sid2, sid)
        b2 = e2.render(sid2, s, loop={"bar0": 0, "bar1": 2}, cycle=1)
        self.assertEqual(b2["render_id"], b["render_id"])
        for k in STEMS:
            self.assertEqual(e2.stem_wav(b2["render_id"], k), self.eng.stem_wav(b["render_id"], k), k)

    def test_open_notes_without_audio(self):
        spb = 0.5
        scale = [60, 62, 64, 65, 67, 69, 71, 72, 72, 71, 69, 67, 65, 64, 62, 60]
        notes = [{"on": i * spb, "off": (i + 0.95) * spb, "midi": m} for i, m in enumerate(scale)]
        s = self.eng.open_notes(notes, name="c-scale")
        sk = s["skeleton"]
        self.assertFalse(sk["has_audio"])
        self.assertEqual(sk["tonic"], 0)
        self.assertAlmostEqual(sk["bpm"], 120.0, delta=2.0)
        self.assertEqual(len(s["harmony"]["chords"]), len(sk["beat_times"]) - 1)
        self.assertEqual(s["harmony"]["chords"][0]["z"], 0)          # starts on C over a C scale
        r = self.eng.render(s["session"], v1_state.default_settings())
        self.check_render(r, "notes", expect_audio=("melody", "harmony", "chords", "bass"),
                          expect_silent=("source", "air"))
        with self.assertRaises(ValueError):
            self.eng.open_notes([{"on": 1, "off": 0.5, "midi": 60}])
        with self.assertRaises(ValueError):
            self.eng.open_notes("nope")

    def test_unknown_ids(self):
        with self.assertRaises(v1_engine.NotFound):
            self.eng.render("nope", None)
        with self.assertRaises(v1_engine.NotFound):
            self.eng.stem_wav("nope", "melody")
        with self.assertRaises(v1_engine.NotFound):
            self.eng.open_demo("nope")
        with self.assertRaises(v1_engine.NotFound):
            self.eng.keys_note("nope", 60, 0)

    def test_lru_evicts(self):
        e = v1_engine.Engine(lru_cap_bytes=3 * 1024 * 1024)
        sid = e.open_demo("pop")["session"]
        ids = []
        for i in range(5):
            ids.append(e.render(sid, dict(v1_state.default_settings(), seed=i), loop={"bar0": 0, "bar1": 2})
                       ["render_id"])
        self.assertGreater(e.stats["renders_evicted"], 0)
        self.assertLessEqual(e.memory()["render_bytes"], 3 * 1024 * 1024)
        with self.assertRaises(v1_engine.NotFound):
            e.stem_wav(ids[0], "melody")
        self.assertTrue(e.stem_wav(ids[-1], "melody").startswith(b"RIFF"))

    def test_threads_do_not_double_compute(self):
        e = v1_engine.Engine()
        sid = e.open_demo("pop")["session"]
        base = v1_state.default_settings()
        jobs = [dict(base, seed=77)] * 8 + [dict(base, seed=78)] * 4 + [dict(base, seed=79, tempo=0.9)] * 4
        out, errs = [None] * len(jobs), []

        def run(i):
            try:
                out[i] = e.render(sid, jobs[i], loop={"bar0": 1, "bar1": 3})["render_id"]
            except Exception as ex:      # noqa: BLE001
                errs.append(repr(ex))
        ths = [threading.Thread(target=run, args=(i,)) for i in range(len(jobs))]
        for t in ths:
            t.start()
        for t in ths:
            t.join(60)
        self.assertEqual(errs, [])
        self.assertEqual(len(set(out[:8])), 1)
        self.assertEqual(len(set(out)), 3)
        self.assertEqual(e.stats["renders_computed"], 3)

    # -------------------------------------------------------------- live keys
    def test_keys(self):
        k = self.eng.keys_start(7, "v1")
        lat = []
        tune = [67, 69, 71, 72, 74, 72, 71, 69, 67, 66, 67, 71, 74, 79, 78, 76] * 12
        for i, m in enumerate(tune):
            t0 = time.perf_counter()
            r = self.eng.keys_note(k, m, 1.7e9 + 0.35 * i)
            lat.append(time.perf_counter() - t0)
            self.assertTrue(2 <= len(r["harmony"]) <= 3, r)
            self.assertTrue(all(h < m for h in r["harmony"]), (m, r))
            self.assertTrue(0 <= r["tension"] <= 1)
            self.assertEqual(set(r["chord"]), {"z", "roman", "name"})
        lat = np.asarray(lat) * 1000
        print(f"keys latency: median {np.median(lat):.3f} ms, max {lat.max():.3f} ms over {len(lat)} notes",
              flush=True)
        self.assertLess(float(lat.max()), 10.0)
        # every key the page can send (home 60..71, octave shift -2..+2, two octaves): 2-3 notes, all below
        for tonic in range(12):
            kk = self.eng.keys_start(tonic, "v1")
            for i, m in enumerate(range(36, 108)):
                r = self.eng.keys_note(kk, m, 0.3 * i)
                self.assertTrue(2 <= len(r["harmony"]) <= 3 and all(h < m for h in r["harmony"]), (tonic, m, r))
        # a huge pause and a clock going backwards do not hang or fail
        t0 = time.perf_counter()
        self.eng.keys_note(k, 67, 1.7e9 + 1e6)
        self.eng.keys_note(k, 69, 1.0)
        self.assertLess(time.perf_counter() - t0, 0.05)
        c = self.eng.keys_start(0, "cdr061")
        for i, m in enumerate([60, 62, 64, 65, 67]):
            r = self.eng.keys_note(c, m, i * 0.5)
            self.assertEqual(r["harmony"], [_third_below(m, 0)])
        with self.assertRaises(ValueError):
            self.eng.keys_start(0, "nope")

    # -------------------------------------------------------------- device
    def test_device(self):
        r = self.eng.render(self.sid("pop"), v1_state.default_settings())
        f = r["frames"][30]
        pk = v1_device.frame_to_packets(f, seq=5)
        self.assertEqual(len(pk), 1)
        self.assertEqual(pk[0][:2], proto.SYNC)
        self.assertEqual(pk[0][2], int(proto.T.SERVO))
        self.assertEqual(pk[0][6], f["servo_deg"])
        self.assertEqual(v1_device.oled_lines(f), f["oled"])
        self.assertEqual(v1_device.oled_lines({"oled": ["x" * 40, "é°b"]}), ["x" * 21, "ob", "", ""])
        st = v1_device.device_status()
        self.assertEqual(st["servo"], {"protocol": True, "firmware": False})
        self.assertEqual(st["oled"], {"protocol": False, "firmware": False})
        # the facts behind device_status, from the sources
        root = HOST.parent
        ino = (root / "firmware" / "duet_live" / "duet_live.ino").read_text(encoding="utf-8", errors="replace")
        self.assertIn("SERVO, AUDIO_CTRL, AUDIO_QUERY, SIM_BUTTON: not part of this sketch, ignored", ino)
        # firmware 0.7.0 added OLED_TEXT on purpose (VERIFY_CONTRACT.md 2.3, used by /verify); /v1 still drives no screen
        self.assertEqual([t.name for t in proto.T if "OLED" in t.name or "TEXT" in t.name or "SCREEN" in t.name],
                         ["OLED_TEXT"])


def _third_below(midi, tonic):
    tb = harmonizers.ThirdBelow()
    tb.start({"tonic": tonic})
    return tb.step(0, 0.0, midi, None)


def calibrate():
    """Print the scan used to choose OBS_SCALE (plain scaling of the per-beat chroma)."""
    eng = v1_engine.Engine()
    sess = {n: eng.open_demo(n) for n in v1_demos.DEMO_IDS}
    for pick in ("demo", "none"):
        for scale in (1, 2, 3, 4, 6, 8, 9, 10, 11, 12, 14, 16):
            row = []
            for n in v1_demos.DEMO_IDS:
                sk = sess[n]["skeleton"]
                p = sess[n]["pickup_beats"] if pick == "demo" else 0
                row.append(accuracy(n, sk, decode(sk, scale, p, eng.model)))
            print(f"pickup {pick:4s} scale {scale:3d}: " + "  ".join(f"{n} {a:.2f}" for n, a in
                                                                    zip(v1_demos.DEMO_IDS, row))
                  + f"  mean {np.mean(row):.3f}")


if __name__ == "__main__":
    if "--calibrate" in sys.argv:
        calibrate()
        sys.exit(0)
    res = unittest.main(exit=False, verbosity=1).result
    if res.wasSuccessful():
        print("OK")
        sys.exit(0)
    sys.exit(1)
