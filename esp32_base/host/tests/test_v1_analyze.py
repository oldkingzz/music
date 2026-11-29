"""Tests of the Duet 1.0 analyzer and demos (duet_host/v1_analyze.py, duet_host/v1_demos.py). Plain unittest.

    cd host && ../../duet_v0/.venv/bin/python tests/test_v1_analyze.py

Synthesized inputs only (built here with numpy); the MP3 round trip writes two tiny fixtures (< 300 kB) to
runs/v1_tmp/ (wav + mp3 + m4a, overwritten each run) and calls ffmpeg (no network, no sound played). Tempo convention: the analyzer folds tempo into
60..160 bpm, so every test tempo is chosen inside 81..119 bpm, where the half and the double of the true tempo
both fall outside 60..160 and an octave error cannot survive the fold. Takes about 20-40 s.
"""
import io
import json
import re
import subprocess
import sys
import time
import unittest
from pathlib import Path

import numpy as np

HOST = Path(__file__).resolve().parents[1]
ROOT = HOST.parent
sys.path.insert(0, str(HOST))

from duet_host import v1_analyze as A  # noqa: E402
from duet_host import v1_demos as D  # noqa: E402

SR = 22050
TMP = ROOT / "runs" / "v1_tmp"


# ---------------------------------------------------------------------------------------------------------------
# synthesis of test inputs (own small additive synth, same style as the demos)

def _note(out, t0, dur, midi, amp, harm, attack=0.012, release=0.06, gate=0.9):
    i0 = int(round(t0 * SR))
    n_on = int(dur * gate * SR)
    n_rel = int(release * SR)
    n = min(n_on + n_rel, len(out) - i0)
    if n <= 0:
        return
    t = np.arange(n) / SR
    f = 440.0 * 2 ** ((midi - 69) / 12)
    w = sum(a * np.sin(2 * np.pi * f * k * t) for k, a in enumerate(harm, 1) if f * k < 0.45 * SR)
    env = np.ones(n_on + n_rel)
    na = int(attack * SR)
    env[:na] = 0.5 - 0.5 * np.cos(np.pi * np.arange(na) / na)
    env[n_on:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(n_rel) / n_rel)
    out[i0:i0 + n] += amp * w * env[:n]


def synth_song(bpm, chords, melody, lead_in=0.0):
    """chords: per bar (bass midi, [chord midis]) -> half-note chords + quarter bass.
    melody: [(beat_on, beats, midi)]. Returns (y, true_notes in seconds)."""
    spb = 60.0 / bpm
    n_beats = 4 * len(chords)
    out = np.zeros(int((n_beats * spb + lead_in + 1.0) * SR))
    for b, (root, tones) in enumerate(chords):
        for half in range(2):
            for m in tones:
                _note(out, lead_in + (4 * b + 2 * half) * spb, 2 * spb, m, 0.05, (1, .2, .05), attack=0.02)
        for q in range(4):
            _note(out, lead_in + (4 * b + q) * spb, spb, root, 0.12, (1, .3, .1), attack=0.01)
    truth = []
    for on, d, m in melody:
        _note(out, lead_in + on * spb, d * spb, m, 0.3, (1, .45, .28, .16, .09, .05))
        truth.append({"on": lead_in + on * spb, "off": lead_in + (on + d) * spb, "midi": m})
    out *= 0.7 / np.max(np.abs(out))
    return out.astype(np.float32), truth


def _seq(pairs):
    out, t = [], 0.0
    for d, m in pairs:
        if m is not None:
            out.append((t, d, m))
        t += d
    return out


# C major, I IV V I twice (8 bars), 100 bpm
C_CHORDS = [(36, [55, 60, 64]), (41, [57, 60, 65]), (43, [55, 59, 62]), (36, [55, 60, 64])] * 2
C_MELODY = _seq([(1, 72), (1, 76), (1, 79), (1, 76),  (1, 77), (.5, 76), (.5, 74), (2, 72),
                 (1, 74), (1, 71), (1, 74), (1, 79),  (2, 76), (2, 72),
                 (1, 64), (1, 67), (1, 72), (1, 67),  (1, 69), (1, 72), (2, 77),
                 (1, 74), (1, 77), (1, 74), (1, 71),  (3, 72), (1, None)])
# A major, I vi IV V, twice, 116 bpm (A=57)
A_CHORDS = [(45, [61, 64, 69]), (42, [61, 66, 69]), (38, [62, 66, 69]), (40, [59, 64, 68])] * 2
A_MELODY = _seq([(1, 73), (1, 76), (2, 81),  (1, 78), (1, 76), (2, 73),  (1, 74), (1, 78), (1, 81), (1, 78),
                 (2, 76), (2, 71),  (1, 73), (.5, 71), (.5, 73), (2, 76),  (1, 73), (1, 69), (2, 66),
                 (1, 69), (1, 74), (1, 78), (1, 74),  (2, 71), (2, 69)])


def grid_lag(sk, truth, score_beats):
    """Median signed position (in beats) of the true on-beat onsets relative to the detected grid lines."""
    r = [float(A._beats_frac([n["on"]], sk["beat_times"])[0]) for n, b in zip(truth, score_beats)
         if abs(b - round(b)) < 1e-9]
    r = np.array(r)
    return float(np.median(r - np.round(r)))


def melody_scores(sk, truth):
    """recall: share of true notes with a detected note within +-1 semitone whose b_on lies within half a beat of
    the true onset's position on the detected grid. precision: share of detected notes overlapping a true note
    in time within +-1 semitone."""
    bt = sk["beat_times"]
    hit = 0
    for n in truth:
        eb = float(A._beats_frac([n["on"]], bt)[0])
        hit += any(abs(m["midi"] - n["midi"]) <= 1 and abs(m["b_on"] - eb) <= 0.5 for m in sk["melody"])
    good = sum(any(abs(m["midi"] - n["midi"]) <= 1 and m["on"] < n["off"] and n["on"] < m["off"] for n in truth)
               for m in sk["melody"])
    return hit / max(1, len(truth)), good / max(1, len(sk["melody"]))


class _Checks:
    def check_skeleton(self, sk, has_audio):
        json.dumps(sk)                                                    # JSON-able (no numpy scalars)
        for k in ("id", "source", "duration", "bpm", "M", "beat_times", "tonic", "mode", "key_name",
                  "key_confidence", "melody", "chroma", "has_audio"):
            self.assertIn(k, sk)
        self.assertTrue(re.fullmatch(r"[0-9a-f]{12}", sk["id"]))
        self.assertIn(sk["source"]["kind"], ("audio", "notes", "demo", "keys"))
        self.assertIsInstance(sk["tonic"], int)
        self.assertTrue(0 <= sk["tonic"] <= 11)
        self.assertIn(sk["mode"], ("major", "minor"))
        self.assertIn(sk["M"], (3, 4))
        self.assertTrue(0.0 <= sk["key_confidence"] <= 1.0)
        self.assertEqual(sk["has_audio"], has_audio)
        bt = sk["beat_times"]
        self.assertEqual(len(bt), len(sk["chroma"]) + 1)
        self.assertGreaterEqual(len(sk["chroma"]), 1)
        self.assertTrue(all(b1 > b0 for b0, b1 in zip(bt, bt[1:])), "beat_times must increase")
        self.assertGreaterEqual(bt[0], 0.0)
        for row in sk["chroma"]:
            self.assertEqual(len(row), 12)
            s = sum(row)
            self.assertTrue(abs(s - 1.0) < 1e-4 or s == 0.0, s)
        for n in sk["melody"]:
            self.assertGreaterEqual(n["b_on"], 0.0)                       # pickups are clamped to beat 0
            self.assertLess(n["on"], n["off"])
            self.assertLess(n["b_on"], n["b_off"])
            self.assertIsInstance(n["midi"], int)
        self.assertTrue(60.0 <= sk["bpm"] <= 160.0 or not sk["melody"], sk["bpm"])

    def check_audio(self, sa, sk):
        self.assertEqual(sa.sr, SR)
        for a in (sa.audio, sa.harmonic, sa.percussive):
            self.assertEqual(a.dtype, np.float32)
            self.assertEqual(a.ndim, 1)
            self.assertEqual(len(a), len(sa.audio))
        self.assertAlmostEqual(len(sa.audio) / SR, sk["duration"], places=2)


class TestSynthAudio(unittest.TestCase, _Checks):
    @classmethod
    def setUpClass(cls):
        cls.yc, cls.tc = synth_song(100.0, C_CHORDS, C_MELODY)
        cls.skc, cls.sac = A.analyze_audio(cls.yc, SR, "c_major_test")
        cls.ya, cls.ta = synth_song(116.0, A_CHORDS, A_MELODY, lead_in=0.25)
        # also hand in a different sample rate and a stereo array: both must be handled
        y44 = np.repeat(cls.ya, 2)                                         # crude 44.1 kHz copy
        cls.ska, cls.saa = A.analyze_audio(np.stack([y44, y44]), 44100, "a_major_test")

    def test_c_major_key_tempo_melody(self):
        sk = self.skc
        self.check_skeleton(sk, True)
        self.check_audio(self.sac, sk)
        self.assertEqual(sk["source"]["kind"], "audio")
        self.assertEqual((sk["tonic"], sk["mode"], sk["key_name"]), (0, "major", "C major"))
        self.assertLess(abs(sk["bpm"] / 100.0 - 1), 0.04, sk["bpm"])
        rec, prec = melody_scores(sk, self.tc)
        print(f"\n  C major 100 bpm: bpm {sk['bpm']:.2f}, key {sk['key_name']} ({sk['key_confidence']:.2f}), "
              f"melody recall {rec:.2f} precision {prec:.2f} ({len(sk['melody'])} found / {len(self.tc)} true)")
        self.assertGreaterEqual(rec, 0.8)
        lag = grid_lag(sk, self.tc, [b for b, _, _ in C_MELODY])
        print(f"  C major grid: true on-beat onsets sit {lag:+.3f} beat from the detected beats")
        self.assertLess(abs(lag), 0.03)
        # chroma relative to the tonic: the I chord's pcs 0, 4, 7 dominate the first beat
        row = np.array(sk["chroma"][1])
        self.assertTrue(set(np.argsort(row)[-3:]) <= {0, 4, 7, 2, 11}, row)

    def test_a_major_other_key_tempo(self):
        sk = self.ska
        self.check_skeleton(sk, True)
        self.check_audio(self.saa, sk)
        self.assertEqual((sk["tonic"], sk["mode"]), (9, "major"))
        self.assertEqual(sk["key_name"], "A major")
        self.assertLess(abs(sk["bpm"] / 116.0 - 1), 0.04, sk["bpm"])
        rec, prec = melody_scores(sk, self.ta)
        print(f"\n  A major 116 bpm (44.1 kHz stereo in): bpm {sk['bpm']:.2f}, melody recall {rec:.2f} "
              f"precision {prec:.2f}")
        self.assertGreaterEqual(rec, 0.8)
        lag = grid_lag(sk, self.ta, [b for b, _, _ in A_MELODY])
        print(f"  A major grid: true on-beat onsets sit {lag:+.3f} beat from the detected beats")
        self.assertLess(abs(lag), 0.03)

    def test_content_hash(self):
        sk2, _ = A.analyze_audio(self.yc, SR, "other name")
        self.assertEqual(sk2["id"], self.skc["id"])
        self.assertNotEqual(self.skc["id"], self.ska["id"])

    def test_degenerate_inputs(self):
        for y, label in ((np.zeros(2 * SR, np.float32), "silence 2 s"),
                         (0.01 * np.random.default_rng(0).standard_normal(int(0.3 * SR)).astype(np.float32),
                          "noise 0.3 s"),
                         (np.zeros(10, np.float32), "10 samples"),
                         ((0.3 * np.sin(2 * np.pi * 440 * np.arange(SR) / SR)).astype(np.float32), "tone 1 s")):
            sk, sa = A.analyze_audio(y, SR, label)
            self.check_skeleton(sk, True)
            self.check_audio(sa, sk)
            if label != "tone 1 s":
                self.assertEqual(sk["melody"], [], label)

    def test_cap_90s(self):
        y = np.tile(self.yc, int(np.ceil(95 * SR / len(self.yc))))[:95 * SR]
        sk, sa = A.analyze_audio(y, SR, "long")
        self.assertAlmostEqual(sk["duration"], 90.0, places=2)
        self.assertIn("90", sk["source"]["note"])
        self.assertEqual(len(sa.audio), 90 * SR)


class TestMinorMapping(unittest.TestCase):
    def test_profiles(self):
        # A natural-minor profile -> relative major C (tonic 0), labelled minor
        t, mode, name, conf = A._key_from_profile(np.roll(A.KK_MINOR, 9))
        self.assertEqual((t, mode, name), (0, "minor", "A minor"))
        t, mode, name, _ = A._key_from_profile(np.roll(A.KK_MINOR, 4))       # E minor -> G major
        self.assertEqual((t, mode, name), (7, "minor", "E minor"))
        t, mode, name, _ = A._key_from_profile(np.roll(A.KK_MAJOR, 2))
        self.assertEqual((t, mode, name), (2, "major", "D major"))
        self.assertEqual(A._key_from_profile(np.zeros(12))[:2], (0, "major"))

    def test_minor_notes(self):
        spb = 0.6
        mel = [57, 60, 64, 69, 67, 65, 64, 62, 60, 59, 57, 64, 57, 56, 57]   # A minor tune (with G#)
        notes = [{"on": i * spb, "off": (i + 1) * spb * 0.98, "midi": m} for i, m in enumerate(mel)]
        notes[-1]["off"] = (len(mel) + 2) * spb
        sk = A.analyze_notes(notes)
        self.assertEqual((sk["tonic"], sk["mode"], sk["key_name"]), (0, "minor", "A minor"))


class TestNotes(unittest.TestCase, _Checks):
    def notes_c(self, bpm=120.0, offset=0.0):
        spb = 60.0 / bpm
        return [{"on": offset + on * spb, "off": offset + (on + d) * spb * 0.999, "midi": m}
                for on, d, m in C_MELODY], spb

    def test_given_bpm_and_tonic(self):
        notes, spb = self.notes_c(120.0)
        sk = A.analyze_notes(notes, bpm=120.0, tonic=0, name="c tune")
        self.check_skeleton(sk, False)
        self.assertEqual(sk["source"], {"kind": "notes", "name": "c tune", "note": ""})
        self.assertEqual(sk["bpm"], 120.0)
        self.assertEqual(sk["key_confidence"], 1.0)
        self.assertAlmostEqual(sk["beat_times"][0], 0.0)
        self.assertTrue(np.allclose(np.diff(sk["beat_times"]), spb))
        self.assertEqual(len(sk["melody"]), len(notes))
        for n, (on, d, m) in zip(sk["melody"], C_MELODY):
            self.assertAlmostEqual(n["b_on"], on, places=3)
            self.assertEqual(n["midi"], m)
        # first beat holds C5 only -> relative pc 0
        self.assertEqual(sk["chroma"][0][0], 1.0)
        # rest at the end -> an all-zero row is allowed; every other row sums to 1
        self.assertTrue(all(abs(sum(r) - 1) < 1e-6 or sum(r) == 0 for r in sk["chroma"]))

    def test_estimated_bpm_and_key(self):
        for bpm in (90.0, 108.0):
            notes, spb = self.notes_c(bpm, offset=0.37)
            sk = A.analyze_notes(notes)
            self.check_skeleton(sk, False)
            self.assertLess(abs(sk["bpm"] / bpm - 1), 0.02, (bpm, sk["bpm"]))
            self.assertEqual((sk["tonic"], sk["mode"]), (0, "major"))
            self.assertAlmostEqual(sk["melody"][0]["b_on"] % 1.0, 0.0, places=1)

    def test_transposed_tonic_relative_chroma(self):
        notes, _ = self.notes_c(100.0)
        up = [dict(n, midi=n["midi"] + 5) for n in notes]                      # F major
        sk = A.analyze_notes(up, bpm=100.0)
        self.assertEqual(sk["tonic"], 5)
        sk0 = A.analyze_notes(notes, bpm=100.0)
        self.assertEqual(sk["chroma"], sk0["chroma"])                          # relative to the tonic

    def test_skyline_and_empty(self):
        notes = [{"on": 0, "off": 1, "midi": 60}, {"on": 0, "off": 1, "midi": 64}, {"on": 0.5, "off": 2, "midi": 67}]
        sk = A.analyze_notes(notes, bpm=60.0, tonic=0)
        self.assertEqual([(n["midi"], n["on"], n["off"]) for n in sk["melody"]], [(64, 0.0, 0.5), (67, 0.5, 2.0)])
        sk = A.analyze_notes([])
        self.check_skeleton(sk, False)
        self.assertEqual(sk["melody"], [])


class TestDemos(unittest.TestCase, _Checks):
    @classmethod
    def setUpClass(cls):
        cls.res = {}
        for d in D.DEMO_IDS:
            y, sr = D.demo_audio(d)
            t = time.time()
            sk, sa = A.analyze_audio(y, sr, d, kind="demo")
            cls.res[d] = (y, sr, sk, sa, time.time() - t)

    def test_list(self):
        ids = [d["id"] for d in D.list_demos()]
        self.assertEqual(ids, ["bach", "pop", "jazz"])
        for d in D.list_demos():
            self.assertTrue(d["title_zh"] and d["title_en"])
        self.assertIn("302", D.__doc__)
        with self.assertRaises(KeyError):
            D.demo_notes("nope")

    def test_audio_clean(self):
        for d in D.DEMO_IDS:
            y, sr, *_ = self.res[d]
            self.assertEqual(sr, SR)
            self.assertEqual(y.dtype, np.float32)
            dur = len(y) / sr
            self.assertTrue(20.0 <= dur <= 40.0, (d, dur))
            self.assertLessEqual(float(np.max(np.abs(y))), 0.72)
            self.assertLess(abs(float(y[0])), 1e-3)
            self.assertLess(abs(float(y[-1])), 1e-3)
            # no clicks: no sample-to-sample jump far beyond what the content's highest partials produce
            self.assertLess(float(np.max(np.abs(np.diff(y)))), 0.35, d)

    def test_demo_analysis(self):
        print()
        for d in D.DEMO_IDS:
            y, sr, sk, sa, dt = self.res[d]
            notes, bpm, tonic, M = D.demo_notes(d)
            self.check_skeleton(sk, True)
            self.check_audio(sa, sk)
            self.assertEqual(sk["source"]["kind"], "demo")
            rec, prec = melody_scores(sk, notes)
            print(f"  demo {d}: {len(y) / sr:.1f} s, analysed in {dt:.2f} s; bpm {sk['bpm']:.2f} (true {bpm}); "
                  f"key {sk['key_name']} conf {sk['key_confidence']:.2f} (true tonic {tonic}); "
                  f"melody recall {rec:.2f} precision {prec:.2f} ({len(sk['melody'])} found / {len(notes)} true)")
            self.assertEqual(sk["tonic"], tonic, d)
            self.assertEqual(sk["mode"], "major", d)
            self.assertLess(abs(sk["bpm"] / bpm - 1), 0.04, (d, sk["bpm"]))
            self.assertGreaterEqual(rec, 0.8, d)
            parts = D.demo_parts(d)
            lag = grid_lag(sk, notes, [on for on, _, _ in parts["parts"]["melody"]])
            print(f"    grid lag {lag:+.3f} beat; percussive RMS share "
                  f"{np.sqrt(np.mean(sa.percussive ** 2)) / np.sqrt(np.mean(sa.audio ** 2)):.2f}")
            self.assertLess(abs(lag), 0.05, d)
            # demo_notes through analyze_notes gives the same key and exact beats
            skn = A.analyze_notes(notes, bpm=bpm, tonic=tonic, name=d, kind="demo")
            self.check_skeleton(skn, False)
            self.assertEqual(len(skn["melody"]), len(notes))

    def test_pop_has_percussion(self):
        share = {d: float(np.sqrt(np.mean(self.res[d][3].percussive ** 2)) / np.sqrt(np.mean(self.res[d][0] ** 2)))
                 for d in D.DEMO_IDS}
        self.assertGreater(share["pop"], 1.3 * share["bach"], share)

    def test_timing_30s(self):
        y, sr, *_ = self.res["pop"]
        y30 = y[:30 * sr]
        A.analyze_audio(y30, sr, "warm")                                       # first call: numba / caches
        t = time.time()
        A.analyze_audio(y30 * 0.9, sr, "timed")
        dt = time.time() - t
        print(f"\n  analysis time for a 30 s clip (second call): {dt:.2f} s (target < 15 s)")
        self.assertLess(dt, 15.0)


class TestFiles(unittest.TestCase, _Checks):
    def test_mp3_round_trip(self):
        import soundfile as sf
        TMP.mkdir(parents=True, exist_ok=True)
        y, truth = synth_song(100.0, C_CHORDS[:4], C_MELODY[:14])
        wav = TMP / "analyze_rt.wav"
        mp3 = TMP / "analyze_rt.mp3"
        sf.write(str(wav), y, SR, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(wav),
                        "-b:a", "96k", str(mp3)], check=True, timeout=60)
        self.assertLess(wav.stat().st_size + mp3.stat().st_size, 1_000_000)
        for src in (mp3, mp3.read_bytes(), wav.read_bytes()):
            sk, sa = A.analyze_file(src, "rt.mp3" if not isinstance(src, Path) else None)
            self.check_skeleton(sk, True)
            self.check_audio(sa, sk)
            self.assertLess(abs(sk["duration"] - len(y) / SR), 0.15)             # mp3 padding: not exact
            self.assertEqual(sk["tonic"], 0)
        self.assertEqual(A.analyze_file(mp3)[0]["source"]["name"], "analyze_rt.mp3")
        with self.assertRaises(Exception):
            A.analyze_file(b"not audio at all" * 10)

    def test_m4a_bytes_and_path(self):
        # an .m4a (AAC, index at the end: not decodable from a pipe) as a path and as bytes
        TMP.mkdir(parents=True, exist_ok=True)
        y, _ = synth_song(100.0, C_CHORDS[:2], C_MELODY[:8])
        wav, m4a = TMP / "analyze_rt2.wav", TMP / "analyze_rt2.m4a"
        import soundfile as sf
        sf.write(str(wav), y, SR, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(wav),
                        "-c:a", "aac", "-b:a", "64k", str(m4a)], check=True, timeout=60)
        before = sorted(p.name for p in TMP.iterdir())
        for src in (m4a, m4a.read_bytes()):
            sk, sa = A.analyze_file(src, "x.m4a")
            self.check_skeleton(sk, True)
            self.assertLess(abs(sk["duration"] - len(y) / SR), 0.15)
        self.assertEqual(sorted(p.name for p in TMP.iterdir()), before)          # temp file removed


if __name__ == "__main__":
    t0 = time.time()
    prog = unittest.main(exit=False, verbosity=1)
    print(f"total {time.time() - t0:.1f} s")
    if prog.result.wasSuccessful():
        print("OK")
        sys.exit(0)
    sys.exit(1)
