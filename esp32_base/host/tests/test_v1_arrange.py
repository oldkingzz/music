"""Tests of duet_host/v1_arrange.py (V1_CONTRACT.md 3.3, 4). Standard library unittest, no hardware, no audio.

    cd host && $PY tests/test_v1_arrange.py

Skeleton / Harmony come from small local stand-ins (_Standin...). All musical checkers are written here from
scratch (they do not reuse helpers of the module under test).
"""
import json
import os
import random
import subprocess
import sys
import unittest
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))

from duet_host import v1_arrange  # noqa: E402
from duet_host.v1_arrange import arrange  # noqa: E402

SCALE = (0, 2, 4, 5, 7, 9, 11)
CONSONANT = {3, 4, 7, 8, 9, 12, 15, 16}          # melody - harmony, two-part consonances (no unison, no 4th)
TEXTURES = ("block", "arp", "epiano", "pad", "sparse")
STEMS = ("melody", "harmony", "chords", "bass")


def _StandinSkeleton(melody, K, tonic=0, M=4, bpm=100.0):
    spb = 60.0 / bpm
    return {"id": "standin00000", "source": {"kind": "notes", "name": "standin"}, "duration": K * spb,
            "bpm": bpm, "M": M, "beat_times": [k * spb for k in range(K + 1)], "tonic": tonic, "mode": "major",
            "key_name": "standin", "key_confidence": 1.0,
            "melody": [{"on": a * spb, "off": b * spb, "midi": m, "b_on": a, "b_off": b} for (a, b, m) in melody],
            "chroma": [[0.0] * 12 for _ in range(K)], "has_audio": False}


def _StandinHarmony(zs, tension=None):
    K = len(zs)
    tension = tension if tension is not None else [0.2 + 0.5 * (z in (4, 6)) for z in zs]
    return {"chords": [{"k": k, "z": z, "roman": "?", "name": "?", "p": 1.0, "belief": [0.0] * 7}
                       for k, z in enumerate(zs)],
            "tension": tension, "surprise": [0.0] * len(tension), "parts": {"tension_terms": []}}


# ------------------------------------------------------------------ independent checkers

def chord_root(z, tonic):
    return (tonic + SCALE[z]) % 12


def chord_tones(z, tonic):
    return {(tonic + SCALE[(z + s) % 7]) % 12 for s in (0, 2, 4)}


def z_of_beat(zs, K):
    """The arranger pads a short chord list with its last value."""
    return [zs[min(k, len(zs) - 1)] for k in range(K)] if zs else [0] * K


def sounding(stem, t):
    for e in stem:
        if e["b_on"] - 1e-9 <= t < e["b_off"] - 1e-9:
            return e
    return None


def check_harmony(tc, arr, zs_beats, tonic):
    mel, harm = arr["stems"]["melody"], arr["stems"]["harmony"]
    for h in harm:
        # chord tone of every beat it covers
        k = int(h["b_on"] + 1e-6)
        while k < h["b_off"] - 1e-6:
            tc.assertIn(h["midi"] % 12, chord_tones(zs_beats[k], tonic), f"not a chord tone at beat {k}: {h}")
            k += 1
        # consonant with every melody note it overlaps, and below it
        over = [m for m in mel if m["b_on"] < h["b_off"] - 1e-9 and m["b_off"] > h["b_on"] + 1e-9]
        tc.assertTrue(over, f"harmony note without melody: {h}")
        for m in over:
            tc.assertIn(m["midi"] - h["midi"], CONSONANT, f"dissonant / not below: mel {m} harm {h}")


def check_parallels(tc, arr):
    mel, harm = arr["stems"]["melody"], arr["stems"]["harmony"]
    pts = sorted({e[k] for e in mel + harm for k in ("b_on", "b_off")})
    prev = None
    for t in pts:
        m, h = sounding(mel, t), sounding(harm, t)
        if m is None or h is None:
            prev = None
            continue
        cur = (m["midi"], h["midi"])
        if prev is not None:
            ip, ic = (prev[0] - prev[1]) % 12, (cur[0] - cur[1]) % 12
            moved = prev[0] != cur[0] and prev[1] != cur[1]
            tc.assertFalse(moved and ip == ic and ic in (0, 7), f"parallel {ic} at beat {t}: {prev} -> {cur}")
        prev = cur


def check_bass_roots(tc, arr, zs_beats, tonic):
    bass = arr["stems"]["bass"]
    for k in range(len(zs_beats)):
        if k == 0 or zs_beats[k] != zs_beats[k - 1]:
            hits = [e for e in bass if abs(e["b_on"] - k) < 1e-6]
            tc.assertTrue(hits, f"no bass onset on change beat {k}")
            tc.assertIn(chord_root(zs_beats[k], tonic), {e["midi"] % 12 for e in hits}, f"beat {k}: {hits}")


def check_generic(tc, arr, K):
    json.dumps(arr)
    tc.assertEqual(set(arr["stems"]), set(STEMS))
    for name, stem in arr["stems"].items():
        last_off = {}
        for e in sorted(stem, key=lambda e: e["b_on"]):
            tc.assertIsInstance(e["midi"], int)
            for key in ("b_on", "b_off", "vel"):
                tc.assertIsInstance(e[key], float, (name, e))
            tc.assertTrue(0.0 <= e["b_on"] < e["b_off"] <= K + 1e-9, (name, e))
            tc.assertTrue(28 <= e["midi"] <= 96, (name, e))
            tc.assertTrue(0.0 <= e["vel"] <= 1.0, (name, e))
            tc.assertGreaterEqual(e["b_on"], last_off.get(e["midi"], 0.0) - 1e-9, f"same-pitch overlap in {name}")
            last_off[e["midi"]] = e["b_off"]


def onsets(arr):
    return sum(len(v) for v in arr["stems"].values())


# ------------------------------------------------------------------ fixtures

# C major, I-IV-V-I, one bar each; melody quarter notes, all chord tones in a soprano register.
IVVI = [0] * 4 + [3] * 4 + [4] * 4 + [0] * 4
MEL_C = [(0, 1, 76), (1, 2, 74 - 2), (2, 3, 79), (3, 4, 76),
         (4, 5, 77), (5, 6, 81), (6, 8, 72),
         (8, 9, 74), (9, 10, 71), (10, 11, 79), (11, 12, 74),
         (12, 13, 72), (13, 14, 76), (14, 16, 72)]


def ivvi(settings=None, cycle=0):
    sk = _StandinSkeleton(MEL_C, 16)
    return arrange(sk, _StandinHarmony(IVVI), settings or {}, None, cycle)


class TestCMajor(unittest.TestCase):
    def test_harmony_chord_tones_and_consonance(self):
        for tex in TEXTURES:
            for d in (0.0, 0.5, 1.0):
                arr = ivvi({"texture": tex, "density": d})
                check_generic(self, arr, 16)
                check_harmony(self, arr, IVVI, 0)
                check_parallels(self, arr)
                # every melody note here is a chord tone, so the second voice must cover all of it
                cov = sum(e["b_off"] - e["b_on"] for e in arr["stems"]["harmony"])
                self.assertAlmostEqual(cov, 16.0, places=5)
                for e in arr["stems"]["harmony"]:
                    self.assertTrue(53 <= e["midi"] <= 77, e)

    def test_bass_roots(self):
        for tex in TEXTURES:
            for d in (0.0, 0.3, 0.6, 0.9, 1.0):
                for c in (0, 1, 2):
                    check_bass_roots(self, ivvi({"texture": tex, "density": d}, c), IVVI, 0)

    def test_density_zero_still_plays(self):
        for tex in TEXTURES:
            arr = ivvi({"texture": tex, "density": 0.0})
            for name in STEMS:
                self.assertTrue(arr["stems"][name], (tex, name))

    def test_density_scales_onsets(self):
        for tex in TEXTURES:
            lo = ivvi({"texture": tex, "density": 0.1})
            hi = ivvi({"texture": tex, "density": 0.9})
            self.assertLess(onsets(lo), onsets(hi), tex)
            self.assertLessEqual(len(lo["stems"]["chords"]), len(hi["stems"]["chords"]), tex)
            self.assertLess(len(lo["stems"]["bass"]), len(hi["stems"]["bass"]), tex)

    def test_textures_distinct(self):
        for d in (0.1, 0.5, 0.9):
            seen = {}
            for tex in TEXTURES:
                ch = json.dumps(ivvi({"texture": tex, "density": d})["stems"]["chords"], sort_keys=True)
                self.assertNotIn(ch, seen, f"{tex} == {seen.get(ch)} at density {d}")
                seen[ch] = tex

    def test_sparse_has_rests_and_upper_register(self):
        ch = ivvi({"texture": "sparse", "density": 0.3})["stems"]["chords"]
        sounding_time = sum(1 for k in range(64) if sounding(ch, k / 4.0) is not None) / 64.0
        self.assertLess(sounding_time, 0.75)
        self.assertGreaterEqual(min(e["midi"] for e in ch), 60)

    def test_cycles(self):
        for tex in TEXTURES:
            a0, a0b = ivvi({"texture": tex}, 0), ivvi({"texture": tex}, 0)
            a1, a1b = ivvi({"texture": tex}, 1), ivvi({"texture": tex}, 1)
            self.assertEqual(json.dumps(a0), json.dumps(a0b))
            self.assertEqual(json.dumps(a1), json.dumps(a1b))
            self.assertNotEqual(json.dumps(a0["stems"]), json.dumps(a1["stems"]), tex)
            self.assertNotEqual(json.dumps(a0["stems"]["chords"]), json.dumps(a1["stems"]["chords"]), tex)
            for c in (1, 2, 3):
                arr = ivvi({"texture": tex}, c)
                check_generic(self, arr, 16)
                check_harmony(self, arr, IVVI, 0)
                check_parallels(self, arr)
        # a single-chord input still varies with the cycle
        sk = _StandinSkeleton([(0, 4, 72)], 4)
        h = _StandinHarmony([0] * 4)
        for tex in TEXTURES:
            self.assertNotEqual(json.dumps(arrange(sk, h, {"texture": tex}, None, 0)["stems"]),
                                json.dumps(arrange(sk, h, {"texture": tex}, None, 1)["stems"]), tex)

    def test_deterministic_across_processes(self):
        code = ("import sys, json; sys.path.insert(0, %r); sys.path.insert(0, %r);"
                "import test_v1_arrange as t; print(json.dumps(t.ivvi({'texture': 'arp', 'seed': 3}, 2)))"
                % (str(HOST), str(HOST / "tests")))
        outs = set()
        for hs in ("1", "999"):
            env = dict(os.environ, PYTHONHASHSEED=hs)
            outs.add(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                    timeout=60, check=True).stdout)
        self.assertEqual(len(outs), 1)
        self.assertEqual(outs.pop().strip(), json.dumps(ivvi({"texture": "arp", "seed": 3}, 2)))

    def test_melody_kept(self):
        arr = ivvi({"density": 0.5})
        got = [(e["b_on"], e["b_off"], e["midi"]) for e in arr["stems"]["melody"]]
        self.assertEqual(got, [(float(a), float(b), m) for (a, b, m) in MEL_C])

    def test_leaps_do_not_cause_rests(self):
        # chord-tone melody with octave and sixth leaps over one chord: the voice must never rest
        mel = [(0, 1, 72), (1, 2, 84), (2, 3, 76), (3, 4, 64 + 12), (4, 5, 67), (5, 6, 79), (6, 8, 72)]
        sk = _StandinSkeleton(mel, 8)
        for d in (0.0, 0.5, 1.0):
            arr = arrange(sk, _StandinHarmony([0] * 8), {"density": d}, None, 0)
            check_harmony(self, arr, [0] * 8, 0)
            cov = sum(e["b_off"] - e["b_on"] for e in arr["stems"]["harmony"])
            self.assertAlmostEqual(cov, 8.0, places=5, msg=f"density {d}")

    def test_prisms_from_state(self):
        try:
            from duet_host import v1_state
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"v1_state not usable: {exc}")
        for name, preset in [("default", v1_state.default_settings())] + list(v1_state.PRISMS.items()):
            st = v1_state.clamp_settings(dict(preset))
            arr = ivvi(st)
            check_generic(self, arr, 16)
            check_harmony(self, arr, IVVI, 0)
            self.assertEqual((arr["style"]["texture"], arr["style"]["voice"]), (st["texture"], st["voice"]), name)

    def test_no_consonant_tone_gives_rest(self):
        # F5 over C major: no chord tone below forms a consonance -> explicit rest
        sk = _StandinSkeleton([(0, 2, 72), (2, 4, 77)], 4)
        arr = arrange(sk, _StandinHarmony([0] * 4), {}, None, 0)
        self.assertIsNone(sounding(arr["stems"]["harmony"], 2.5))
        self.assertIsNotNone(sounding(arr["stems"]["harmony"], 0.5))


def third_below_rule(m, tonic):
    pc = (m - tonic) % 12
    j = SCALE.index(pc)
    return m - ((pc - SCALE[(j - 2) % 7]) % 12)


class TestCdr061(unittest.TestCase):
    def test_third_below_exact(self):
        for tonic in (0, 7, 3):
            mel = []
            t = 0.0
            for i, deg in enumerate([0, 2, 4, 5, 4, 2, 1, 0, 6, 3]):
                m = 60 + ((tonic + SCALE[deg]) % 12)       # 60..71: the third below stays in F3..F5
                mel.append((t, t + 1.0, m))
                t += 1.0
            sk = _StandinSkeleton(mel, 10, tonic=tonic)
            for c in (0, 1):
                arr = arrange(sk, _StandinHarmony([0, 3, 4, 0, 5, 1, 4, 0, 3, 0]),
                              {"voice": "cdr061", "texture": "arp", "density": 0.9}, None, c)
                check_generic(self, arr, 10)
                self.assertEqual(arr["stems"]["chords"], [])
                self.assertEqual(arr["stems"]["bass"], [])
                mel_ev, harm = arr["stems"]["melody"], arr["stems"]["harmony"]
                self.assertEqual(len(harm), len(mel_ev))
                for m, h in zip(mel_ev, harm):
                    self.assertEqual((h["b_on"], h["b_off"]), (m["b_on"], m["b_off"]))
                    self.assertEqual(h["midi"], third_below_rule(m["midi"], tonic))
                    self.assertIn(m["midi"] - h["midi"], (3, 4))

    def test_matches_harmonizers(self):
        from duet_host.harmonizers import ThirdBelow
        rng = random.Random(5)
        mel = [(i, i + 1, rng.randint(45, 90)) for i in range(20)]
        sk = _StandinSkeleton(mel, 20, tonic=2)
        arr = arrange(sk, _StandinHarmony([0] * 20), {"voice": "cdr061"}, None, 0)
        tb = ThirdBelow()
        tb.start({"tonic": 2})
        for i, (m, h) in enumerate(zip(arr["stems"]["melody"], arr["stems"]["harmony"])):
            self.assertEqual(h["midi"], tb.step(i, m["b_on"], m["midi"], 1.0))


def random_case(rng):
    tonic = rng.randrange(12)
    M = rng.choice((3, 4))
    K = rng.randrange(6, 33)
    # chord path: random walk with some holds; sometimes starts and ends on vi (minor home)
    home = rng.choice((0, 5))
    zs = [home]
    while len(zs) < K:
        nz = rng.choice((0, 1, 2, 3, 4, 5, 6, home, 4, 3))
        zs += [nz] * rng.randrange(1, M + 2)
    zs = zs[:K]
    zs[-1] = home
    if rng.random() < 0.2:
        zs = zs[:max(1, K - rng.randrange(1, 4))]            # chord list shorter than K
    tension = [rng.random() for _ in range(K if rng.random() < 0.8 else max(1, K // 2))]
    mel = []
    t = rng.choice((0.0, 0.5))
    while t < K + 1 and rng.random() > 0.02:
        dur = rng.choice((0.25, 0.5, 0.5, 1.0, 1.0, 1.5, 2.0, 3.0))
        deg = rng.randrange(7)
        m = 12 * rng.randrange(4, 7) + (tonic + SCALE[deg]) % 12   # 48..83 range diatonic
        a, b = t, t + dur
        r = rng.random()
        if r < 0.05:
            b = a                                                  # zero length
        elif r < 0.1:
            b = a + dur + 1.0                                       # overlaps the next
        mel.append((a, b, m))
        t += dur if rng.random() > 0.1 else dur + 1.0               # some rests
    if rng.random() < 0.06:
        mel = []
    return tonic, M, K, zs, tension, mel


class TestProperty(unittest.TestCase):
    def test_random_cases(self):
        rng = random.Random(20261124)
        for n in range(50):
            tonic, M, K, zs, tension, mel = random_case(rng)
            sk = _StandinSkeleton(mel, K, tonic=tonic, M=M)
            hm = _StandinHarmony(zs, tension)
            zb = z_of_beat(zs, K)
            settings = {"texture": rng.choice(TEXTURES), "density": rng.random(), "seed": rng.randrange(100)}
            for c in (0, 1, 2, 3):
                with self.subTest(case=n, cycle=c, settings=settings):
                    arr = arrange(sk, hm, settings, None, c)
                    check_generic(self, arr, K)
                    check_harmony(self, arr, zb, tonic)
                    check_parallels(self, arr)
                    check_bass_roots(self, arr, zb, tonic)
                    self.assertTrue(arr["stems"]["chords"])
            arr = arrange(sk, hm, {"voice": "cdr061"}, None, 0)
            check_generic(self, arr, K)
            self.assertEqual((arr["stems"]["chords"], arr["stems"]["bass"]), ([], []))

    def test_degenerate_inputs(self):
        sk = _StandinSkeleton([], 8)
        arr = arrange(sk, _StandinHarmony([0, 0, 3, 3, 4, 4, 0, 0]), {}, None, 0)
        check_generic(self, arr, 8)
        self.assertEqual(arr["stems"]["harmony"], [])
        self.assertTrue(arr["stems"]["bass"])
        arr = arrange({"beat_times": [0.0], "melody": []}, {"chords": [], "tension": []}, None, None, 0)
        self.assertEqual(arr["stems"], {k: [] for k in STEMS})
        # melody given in seconds only (no b_on/b_off)
        sk = _StandinSkeleton([(0, 2, 72), (2, 4, 76)], 4)
        for n in sk["melody"]:
            del n["b_on"], n["b_off"]
        arr = arrange(sk, _StandinHarmony([0] * 4), {}, None, 0)
        self.assertEqual([(e["b_on"], e["b_off"]) for e in arr["stems"]["melody"]], [(0.0, 2.0), (2.0, 4.0)])


class TestWithRealFilter(unittest.TestCase):
    def test_filter_hint_keeps_constraints(self):
        try:
            from duet_host import v1_hmm
            model = v1_hmm.load_model()
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"v1_hmm not usable: {exc}")
        arr = ivvi({"density": 0.5})
        arr_f = arrange(_StandinSkeleton(MEL_C, 16), _StandinHarmony(IVVI), {"density": 0.5}, model, 0)
        self.assertTrue(arr_f["style"]["arrange"]["filter_hint"])
        check_generic(self, arr_f, 16)
        check_harmony(self, arr_f, IVVI, 0)
        check_parallels(self, arr_f)
        self.assertEqual(arr["stems"]["bass"], arr_f["stems"]["bass"])


if __name__ == "__main__":
    res = unittest.main(exit=False, verbosity=1).result
    ok = res.wasSuccessful()
    print("OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)
