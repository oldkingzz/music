"""Tests of duet_host/v1_state.py: settings clamping, prisms, context parsing, the preference learner and its
persistence. Standard library unittest.

    cd host && $PY tests/test_v1_state.py

Writes only under runs/v1_tmp/state_test_* (a fresh folder per run); never the real runs/v1_preferences.json.
"""
import json
import sys
import threading
import time
import unittest
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))

from duet_host import v1_state as st  # noqa: E402

TMP = HOST.parent / "runs" / "v1_tmp" / f"state_test_{time.strftime('%Y%m%d-%H%M%S')}_{id(object()) % 10000}"
TMP.mkdir(parents=True, exist_ok=True)
_counter = [0]


def tmp_path(name="prefs"):
    _counter[0] += 1
    return TMP / f"{name}_{_counter[0]}.json"


def scaled_diff(a, b, k):
    lo, hi, _ = st.RANGES[k]
    return abs(a[k] - b[k]) / (hi - lo)


def big_changes(a, b, thr=0.1):
    """Continuous keys that differ by >= thr in absolute units for 0..1 keys, or the scaled equivalent."""
    # 0..1 keys: |a-b| >= thr; tempo (range 0.8) and transpose (range 24): |a-b|/range >= thr
    return [k for k in st.CONT_KEYS if scaled_diff(a, b, k) >= thr - 1e-9]


def distance(a, b):
    return sum(scaled_diff(a, b, k) ** 2 for k in st.CONT_KEYS if k != "transpose") ** 0.5


class TestSettings(unittest.TestCase):
    def test_defaults_keys(self):
        d = st.default_settings()
        self.assertEqual(list(d), st.SETTINGS_KEYS)
        self.assertEqual(d["tempo"], 1.0)
        self.assertEqual(d["transpose"], 0)
        self.assertEqual(d["texture"], "block")

    def test_clamp_garbage(self):
        for g in (None, 5, "x", [], {"tempo": "fast"}, {"tempo": float("nan")}, {"tempo": float("inf")}):
            self.assertEqual(st.clamp_settings(g), st.default_settings(), g)
        c = st.clamp_settings({"tempo": 9, "transpose": -40.4, "warmth": -1, "perc": "0.3", "density": True,
                               "air_kind": "RAIN", "texture": "trumpet", "voice": None, "seed": 3.7,
                               "unknown": 1, "space": [1]})
        self.assertEqual(list(c), st.SETTINGS_KEYS)
        self.assertEqual(c["tempo"], 1.4)
        self.assertEqual(c["transpose"], -12)
        self.assertIsInstance(c["transpose"], int)
        self.assertEqual(c["warmth"], 0.0)
        self.assertAlmostEqual(c["perc"], 0.3)
        self.assertEqual(c["density"], 0.5)
        self.assertEqual(c["air_kind"], "rain")
        self.assertEqual(c["texture"], "block")
        self.assertEqual(c["voice"], "v1")
        self.assertEqual(c["seed"], 4)
        self.assertEqual(c["space"], 0.3)
        json.dumps(c)


class TestPrisms(unittest.TestCase):
    def test_valid_and_different(self):
        self.assertEqual(set(st.PRISMS), {"morning", "focus", "rainy", "night"})
        for name, p in st.PRISMS.items():
            for t in st.PRISM_TEXT_KEYS:
                self.assertTrue(isinstance(p[t], str) and p[t], (name, t))
            s = st.prism_settings(name)
            self.assertEqual(s, st.clamp_settings(s))
            self.assertEqual({k: p[k] for k in st.SETTINGS_KEYS}, s)
        names = list(st.PRISMS)
        for i in range(4):
            for j in range(i + 1, 4):
                a, b = st.prism_settings(names[i]), st.prism_settings(names[j])
                diff = [k for k in st.SETTINGS_KEYS if a[k] != b[k]]
                self.assertGreaterEqual(len(diff), 3, (names[i], names[j], diff))
        r, n = st.prism_settings("rainy"), st.prism_settings("night")
        self.assertEqual((r["transpose"], r["air_kind"], r["texture"]), (-2, "rain", "epiano"))
        self.assertEqual((n["transpose"], n["air_kind"], n["texture"]), (-3, "room", "sparse"))
        self.assertEqual(len(st.prism_list()), 4)
        json.dumps(st.prism_list())


class TestContext(unittest.TestCase):
    def test_full(self):
        c = st.context_from_json({"time": "2026-11-24T07:30:00-05:00", "energy": 0.8, "cognitive_load": 0.2,
                                  "hrv_ms": 48.5, "calendar": {"busy": False}, "preset": "rainy", "steps": 9000})
        self.assertEqual(c.tod(), "morning")
        self.assertEqual((c.energy, c.cognitive_load, c.hrv_optional, c.preset), (0.8, 0.2, 48.5, "rainy"))
        self.assertEqual(c.warnings, [])
        json.dumps(c.to_dict())

    def test_missing_and_wrong(self):
        c = st.context_from_json({})
        self.assertIn(c.tod(), st.TIMES)
        self.assertEqual((c.energy, c.cognitive_load, c.hrv_optional, c.preset), (0.5, 0.3, None, None))
        for bad in (None, "x", 3, [1]):
            c = st.context_from_json(bad)
            self.assertIsInstance(c, st.Context)
        c = st.context_from_json({"time": "tea time", "energy": "lots", "cognitive_load": 7, "hrv_ms": -3,
                                  "calendar": "busy", "preset": "disco"})
        self.assertEqual((c.energy, c.cognitive_load, c.hrv_optional, c.preset), (0.5, 1.0, None, None))
        self.assertGreaterEqual(len(c.warnings), 5, c.warnings)
        self.assertEqual(st.context_from_json({"time": 22}).tod(), "night")
        self.assertEqual(st.context_from_json({"time_of_day": "evening"}).tod(), "evening")
        self.assertEqual(st.context_from_json({"calendar": {"busy": True}}).cognitive_load, 0.7)
        self.assertEqual(st.context_from_json({"context": {"preset": "night"}}).preset, "night")
        c = st.context_from_json({"preset": ["x"], "energy": 0.9, "time": 8})
        self.assertEqual((c.preset, c.energy, c.tod()), (None, 0.9, "morning"))
        self.assertEqual(len(c.warnings), 1)

    def test_settings_for_without_prefs(self):
        for name in st.PRISMS:
            self.assertEqual(st.settings_for({"preset": name}, None), st.prism_settings(name))
        m = st.settings_for({"time": "morning", "energy": 0.5, "cognitive_load": 0.0})
        n = st.settings_for({"time": "night", "energy": 0.5, "cognitive_load": 0.0})
        self.assertGreater(m["tempo"], n["tempo"])
        self.assertGreater(n["space"], m["space"])
        hi = st.settings_for({"time": "day", "energy": 0.9})
        lo = st.settings_for({"time": "day", "energy": 0.1})
        self.assertGreater(hi["tempo"], lo["tempo"])
        for v in range(1, 8):
            a, b = st.settings_for({"preset": "focus"}, None, 0), st.settings_for({"preset": "focus"}, None, v)
            self.assertNotEqual(a["texture"], b["texture"])
            self.assertGreaterEqual(len(big_changes(a, b)), 2)
            self.assertEqual(b, st.settings_for({"preset": "focus"}, None, v))  # deterministic


class TestPreferences(unittest.TestCase):
    CTX_A = {"time": "morning", "energy": 0.8, "cognitive_load": 0.2}
    CTX_B = {"time": "night", "energy": 0.2, "cognitive_load": 0.8}

    def test_dislike_changes(self):
        p = st.Preferences(tmp_path())
        for start in (st.settings_for(self.CTX_A, p), st.prism_settings("night"), st.default_settings()):
            r = p.feedback(self.CTX_A, start, "dislike")
            new = r["settings"]
            self.assertEqual(new, st.clamp_settings(new))
            self.assertNotEqual(new["texture"], start["texture"])
            self.assertGreaterEqual(len(big_changes(start, new)), 2, (start, new))
            self.assertGreaterEqual(r["variant"], 1)
        # settings_for now also returns a different variant than before
        p2 = st.Preferences(tmp_path())
        before = st.settings_for(self.CTX_A, p2)
        p2.feedback(self.CTX_A, before, "dislike")
        after = st.settings_for(self.CTX_A, p2)
        self.assertNotEqual(after["texture"], before["texture"])
        self.assertGreaterEqual(len(big_changes(before, after)), 2)
        with self.assertRaises(ValueError):
            p2.feedback(self.CTX_A, before, "meh")

    def test_repeated_dislikes_try_new_textures(self):
        p = st.Preferences(tmp_path())
        cur = st.settings_for(self.CTX_A, p)
        seen = [cur["texture"]]
        for _ in range(4):
            new = p.feedback(self.CTX_A, cur, "dislike")["settings"]
            self.assertNotEqual(new["texture"], cur["texture"])
            self.assertGreaterEqual(len(big_changes(cur, new)), 2, (cur, new))
            seen.append(new["texture"])
            cur = new
        self.assertEqual(len(set(seen)), 5, seen)

    def test_like_drifts_in_bucket_only(self):
        p = st.Preferences(tmp_path())
        target = st.clamp_settings({**st.settings_for(self.CTX_A), "warmth": 0.9, "space": 0.7, "density": 0.2,
                                    "texture": "epiano"})
        a0, b0 = st.settings_for(self.CTX_A, p), st.settings_for(self.CTX_B, p)
        dists = [distance(a0, target)]
        for _ in range(6):
            r = p.feedback(self.CTX_A, target, "like")
            self.assertEqual(r["variant"], 0)
            dists.append(distance(st.settings_for(self.CTX_A, p), target))
        self.assertTrue(all(dists[i + 1] < dists[i] for i in range(len(dists) - 1)), dists)
        self.assertLess(dists[-1], 0.5 * dists[0])
        self.assertEqual(st.settings_for(self.CTX_A, p)["texture"], "epiano")
        self.assertEqual(st.settings_for(self.CTX_B, p), b0)
        h = p.history()
        self.assertEqual([x["n"] for x in h], list(range(1, 7)))
        self.assertTrue(all(h[i + 1]["score"] > h[i]["score"] for i in range(5)))
        self.assertTrue(all(set(x) >= {"n", "score", "verdict", "t"} for x in h))
        self.assertNotEqual(a0, st.settings_for(self.CTX_A, p))

    def test_round_trip(self):
        path = tmp_path()
        p = st.Preferences(path)
        s = st.settings_for(self.CTX_A, p)
        p.feedback(self.CTX_A, s, "like")
        p.feedback(self.CTX_A, s, "dislike")
        p.feedback(self.CTX_B, st.prism_settings("night"), "like")
        q = st.Preferences(path)
        self.assertEqual(q.history(), p.history())
        self.assertEqual(q.weights(), p.weights())
        for c in (self.CTX_A, self.CTX_B):
            self.assertEqual(st.settings_for(c, q), st.settings_for(c, p))
        self.assertEqual([f.name for f in path.parent.glob(f".{path.stem}.*.tmp")], [])
        self.assertIsNone(q.load_warning)

    def test_corrupt_file(self):
        for bad in ("{not json", '{"buckets": 3}', "[]", "", '{"buckets": {}, "history": [{"x": 1}]}'):
            path = tmp_path("corrupt")
            path.write_text(bad, encoding="utf-8")
            p = st.Preferences(path)
            self.assertEqual(p.history(), [])
            self.assertIsNotNone(p.load_warning)
            kept = list(path.parent.glob(f"{path.stem}.corrupt-*.json"))
            self.assertEqual(len(kept), 1, bad)
            self.assertEqual(kept[0].read_text(encoding="utf-8"), bad)
            p.feedback(self.CTX_A, st.default_settings(), "like")
            self.assertEqual(len(json.loads(path.read_text(encoding="utf-8"))["history"]), 1)
            self.assertTrue(kept[0].exists())
        # missing file and missing folder: start fresh, create on first save
        path = TMP / "sub_missing" / "prefs.json"
        p = st.Preferences(path)
        self.assertEqual(p.history(), [])
        self.assertFalse(path.exists())
        p.feedback(self.CTX_A, st.default_settings(), "dislike")
        self.assertTrue(path.exists())

    def test_threads(self):
        path = tmp_path("threads")
        p = st.Preferences(path)
        errors = []

        def work(i):
            try:
                ctx = self.CTX_A if i % 2 else self.CTX_B
                for j in range(10):
                    p.feedback(ctx, st.settings_for(ctx, p), "like" if (i + j) % 3 else "dislike")
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

        ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        self.assertEqual(errors, [])
        h = p.history()
        self.assertEqual([x["n"] for x in h], list(range(1, 81)))
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(on_disk["history"]), 80)
        self.assertEqual(st.Preferences(path).history(), h)

    def test_default_path_not_touched(self):
        self.assertEqual(st.DEFAULT_PATH.name, "v1_preferences.json")
        self.assertEqual(st.DEFAULT_PATH.parent.name, "runs")


if __name__ == "__main__":
    res = unittest.main(exit=False, verbosity=1).result
    ok = res.wasSuccessful()
    print("OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)
