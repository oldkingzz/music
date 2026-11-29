"""Tests of product_context (weather parsing and cache, time bands, suggestion, echo), product_state (ledger,
momentum plan, streak, config) and product_device (frame). Plain unittest; no network, no real clock, no ioreg.

    cd host && $PY tests/test_product_context.py            (prints OK)

RAW is the shape of a real Open-Meteo answer (one request by hand on 2026-11-28 for 39.95 N 75.17 W, copied here).
"""
import copy
import datetime as dt
import sys
import tempfile
import unittest
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))

from duet_host import product_context as pc  # noqa: E402
from duet_host import product_device, product_state  # noqa: E402

TZ = dt.timezone(dt.timedelta(hours=-5))
RAW = {"latitude": 39.935707, "longitude": -75.16384, "utc_offset_seconds": -18000, "timezone": "America/New_York",
       "current": {"time": "2026-11-28T17:15", "interval": 900, "temperature_2m": 8.6, "weather_code": 3,
                   "precipitation": 0.0, "rain": 0.0, "showers": 0.0, "snowfall": 0.0, "is_day": 0},
       "daily": {"time": ["2026-11-28"], "sunrise": ["2026-11-28T07:00"], "sunset": ["2026-11-28T16:37"]}}


def at(h, m=0, day=28):
    return dt.datetime(2026, 11, day, h, m, tzinfo=TZ)


def rainy():
    r = copy.deepcopy(RAW)
    r["current"].update(weather_code=61, rain=0.4, precipitation=0.4)
    return r


SONG = {"id": "s1", "timebases": [
    {"id": "orig", "vocals": [{"id": "orig"}, {"id": "voice_a"}],
     "accompaniments": [{"id": "orig"}, {"id": "nodrums"}, {"id": "piano_cello"},
                        {"id": "ambient_musicgen", "aligned": False}],
     "layers": [{"id": "rain"}]},
    {"id": "night", "vocals": [{"id": "orig"}, {"id": "voice_a"}], "accompaniments": [{"id": "piano_cello"}]}]}


def ctx_for(t, raw=RAW):
    w, sr, ss = pc.parse_weather(raw, t)
    return pc.build_context(t, w, sr, ss, {"lat": 39.95, "lon": -75.17, "label_zh": "费城", "label_en": "Phila"})


class TestWeather(unittest.TestCase):
    def test_parse(self):
        w, sr, ss = pc.parse_weather(RAW, at(17, 20))
        self.assertTrue(w["ok"])
        self.assertEqual((w["code"], w["label_en"], w["raining"], w["snowing"], w["temp_c"]),
                         (3, "Overcast", False, False, 8.6))
        self.assertEqual(sr.isoformat(), "2026-11-28T07:00:00-05:00")
        self.assertEqual(ss.isoformat(), "2026-11-28T16:37:00-05:00")
        w, _, _ = pc.parse_weather(rainy(), at(17))
        self.assertTrue(w["raining"])
        r = copy.deepcopy(RAW)
        r["current"].update(weather_code=73, snowfall=1.2)
        self.assertTrue(pc.parse_weather(r, at(17))[0]["snowing"])
        for c in list(pc.WMO):
            r["current"]["weather_code"] = c
            self.assertTrue(pc.parse_weather(r, at(17))[0]["label_zh"])

    def test_place_offset_not_mac_zone(self):
        # a clock in another zone: darkness still comes from the place's own offset
        utc_now = dt.datetime(2026, 11, 28, 20, 0, tzinfo=dt.timezone.utc)     # 15:00 in Philadelphia
        c = ctx_for(utc_now)
        self.assertIs(c["is_dark"], False)
        self.assertIs(ctx_for(dt.datetime(2026, 11, 28, 22, 0, tzinfo=dt.timezone.utc))["is_dark"], True)

    def test_cache_and_failure(self):
        calls = []

        def ok(lat, lon, timeout):
            calls.append((lat, lon, timeout))
            return RAW
        c = pc.WeatherCache(ok)
        for m in (0, 5, 9):
            w, _, _ = c.get(39.95, -75.17, at(12, m))
            self.assertTrue(w["ok"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], (39.95, -75.17, 3.0))
        c.get(39.95, -75.17, at(12, 11))                                   # > 10 min: fetched again
        self.assertEqual(len(calls), 2)

        def bad(lat, lon, timeout):
            calls.append("bad")
            raise TimeoutError("timed out")
        c = pc.WeatherCache(bad)
        w, sr, ss = c.get(39.95, -75.17, at(12))
        self.assertEqual((w["ok"], sr, ss), (False, None, None))
        self.assertIn("timed out", w["reason"])
        c.get(39.95, -75.17, at(12, 0))
        self.assertEqual(calls.count("bad"), 1)                            # failure cached briefly
        c.get(39.95, -75.17, at(12, 2))
        self.assertEqual(calls.count("bad"), 2)
        ctx = pc.build_context(at(18), w, None, None, {"lat": 1, "lon": 2})
        self.assertIsNone(ctx["is_dark"])
        self.assertEqual(pc.weather_word(w), "no weather")

    def test_bad_answer_is_a_failure(self):
        c = pc.WeatherCache(lambda *a: {"current": {}})
        self.assertFalse(c.get(1, 2, at(12))[0]["ok"])


class TestBands(unittest.TestCase):
    def test_bands(self):
        ss = at(16, 37)
        self.assertEqual(pc.time_band(at(3), ss), "late")
        self.assertEqual(pc.time_band(at(8), ss), "morning")
        self.assertEqual(pc.time_band(at(13), ss), "day")
        self.assertEqual(pc.time_band(at(16, 0), ss), "dusk")
        self.assertEqual(pc.time_band(at(17, 20), ss), "dusk")
        self.assertEqual(pc.time_band(at(17, 30), ss), "night")
        self.assertEqual(pc.time_band(at(18)), "dusk")                      # no sunset known
        self.assertEqual(pc.time_band(at(21)), "night")


class TestSuggest(unittest.TestCase):
    def test_rules(self):
        s = pc.suggest(SONG, ctx_for(at(13)))
        self.assertEqual((s["timebase"], s["vocal"], s["accompaniment"], s["rain"], s["learned"]),
                         ("orig", "orig", "orig", False, False))
        s = pc.suggest(SONG, ctx_for(at(23)))
        self.assertEqual((s["timebase"], s["vocal"], s["accompaniment"]), ("night", "voice_a", "piano_cello"))
        s = pc.suggest(SONG, ctx_for(at(13), rainy()))
        self.assertEqual((s["timebase"], s["accompaniment"], s["rain"]), ("orig", "piano_cello", True))
        self.assertTrue(any("雨" in r for r in s["reasons_zh"]))
        # never an unaligned backing, never something missing
        for h in range(24):
            for raw in (RAW, rainy()):
                s = pc.suggest(SONG, ctx_for(at(h), raw))
                self.assertTrue(pc.recipe_exists(SONG, s), s)
                self.assertNotEqual(s["accompaniment"], "ambient_musicgen")

    def test_learning(self):
        c = ctx_for(at(13))
        key = list(pc.context_key(c))
        good = lambda acc: {"song": "s1", "ctx_key": key, "verdict": "good",  # noqa: E731
                            "recipe": {"timebase": "orig", "vocal": "orig", "accompaniment": acc, "rain": False}}
        s = pc.suggest(SONG, c, [good("nodrums")])
        self.assertEqual(s["accompaniment"], "nodrums")
        self.assertTrue(s["learned"])
        # feedback from another kind of moment does not count
        other = dict(good("nodrums"), ctx_key=["night", True, False])
        s = pc.suggest(SONG, c, [other, other])
        self.assertEqual(s["accompaniment"], "orig")
        self.assertFalse(s["learned"])
        # another song's feedback does not count
        s = pc.suggest(SONG, c, [dict(good("nodrums"), song="s2")])
        self.assertFalse(s["learned"])
        # "change" on the rule pick moves away from it, and the rejected recipe is never returned
        rej = {"timebase": "orig", "vocal": "orig", "accompaniment": "orig", "rain": False}
        s = pc.suggest(SONG, c, [{"song": "s1", "ctx_key": key, "verdict": "change", "recipe": rej}], avoid=rej)
        self.assertNotEqual({k: s[k] for k in rej}, rej)

    def test_echo(self):
        c = ctx_for(at(23, day=29))
        self.assertIsNone(pc.echo([], c, "2026-11-29"))
        same_day = {"date": "2026-11-29", "ctx_key": list(pc.context_key(c)), "recipe": {"a": 1}}
        self.assertIsNone(pc.echo([same_day], c, "2026-11-29"))
        far = {"date": "2026-11-20", "ctx_key": ["morning", False, False], "recipe": {"x": 1}}
        near = {"date": "2026-11-25", "ctx_key": list(pc.context_key(c)), "recipe": {"x": 2}}
        e = pc.echo([far, near, same_day], c, "2026-11-29")
        self.assertEqual((e["date"], e["recipe"], e["context_distance"]), ("2026-11-25", {"x": 2}, 0))
        self.assertIsNone(e["diary"])


class TestState(unittest.TestCase):
    def test_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            for i in range(7):
                out = product_state.day_add(Path(d), "2026-11-28", f"2026-11-28T10:0{i}:00", f"t{i}", i == 0, "test",
                                            "s1", 5, 6)
                self.assertEqual(out["note_index"], i % 5)
                self.assertEqual(out["bloom_ready"], i + 1 >= 6)
            v = product_state.day_view(product_state.day_load(Path(d), "2026-11-28"), 6)
            self.assertEqual(v["count"], 7)
            self.assertTrue(v["events"][0]["simulated"])
            self.assertFalse(v["events"][1]["simulated"])
            s = product_state.day_settle(Path(d), "2026-11-28", "2026-11-28T22:00:00", 6)
            self.assertEqual((s["note_indices"], s["bloom"], s["count"]), ([0, 1, 2, 3, 4, 0, 1], True, 7))
            self.assertTrue(product_state.day_load(Path(d), "2026-11-28")["settled"])
            self.assertIsNone(product_state.day_add(Path(d), "2026-11-29", "t", "x", False, "t", None, 0, 6)["note_index"])
            self.assertTrue((Path(d) / "product_day_20261128.json").is_file())

    def test_plan_and_rate(self):
        p = product_state.momentum_plan("start", False, ["orig", "night"], None)
        self.assertEqual((p["ramp_s"], p["fade_out_after_active_s"]), (600.0, 45.0))
        self.assertEqual(product_state.rate_at(p, 0), 0.84)
        self.assertEqual(product_state.rate_at(p, 300), 0.92)
        self.assertEqual(product_state.rate_at(p, 9999), 1.0)
        p = product_state.momentum_plan("start", True, ["orig"], None)
        self.assertEqual((p["ramp_s"], p["fade_out_after_active_s"]), (60.0, 10.0))
        p = product_state.momentum_plan("low", True, ["orig", "night"], None)
        self.assertEqual((p["timebase"], p["hold_s"], p["open_s"], p["lowpass_hz"]), ("night", 20.0, 40.0, 2500.0))
        self.assertEqual(product_state.rate_at(p, 10), 0.94)
        self.assertEqual(product_state.rate_at(p, 40), 0.97)
        p = product_state.momentum_plan("low", False, ["orig"], None)
        self.assertEqual((p["timebase"], p["hold_s"], p["open_s"]), ("orig", 180.0, 360.0))
        self.assertIsNone(product_state.momentum_plan("idle", False, [], None))

    def test_streak(self):
        s = product_state.Streak()
        self.assertEqual(s.update(100.0, 1.0), 1.0)
        self.assertEqual(s.update(110.0, 2.0), 11.0)
        self.assertEqual(s.update(120.0, 7.0), 0.0)
        self.assertEqual(s.update(125.0, 0.5), 0.5)

    def test_config(self):
        with tempfile.TemporaryDirectory() as d:
            c = product_state.load_config(Path(d))
            self.assertEqual((c["lat"], c["lon"], c["threshold"]), (39.95, -75.17, 12))
            (Path(d) / "product_config.json").write_text('{"lat": 40.7, "lon": -74.0, "threshold": "x", "label_en": "NYC"}')
            c = product_state.load_config(Path(d))
            self.assertEqual((c["lat"], c["lon"], c["threshold"], c["label_en"]), (40.7, -74.0, 12, "NYC"))
            (Path(d) / "product_config.json").write_text('{"lat": 400}')
            self.assertEqual(product_state.load_config(Path(d))["lat"], 39.95)


class TestDevice(unittest.TestCase):
    def test_frame(self):
        song = {"id": "s1", "title_ascii": "A very long title that is too long"}
        rec = {"timebase": "night", "vocal": "voice_a", "accompaniment": "piano_cello", "rain": True}
        for st in ({"kind": "idle"}, {"kind": "start", "rate": 0.861}, {"kind": "note", "count": 7, "threshold": 12},
                   {"kind": "echo", "date": "2026-11-28"}, {"kind": "chime"}, {"kind": "low", "rate": 0.94}):
            f = product_device.frame(song, rec, at(17, 5), "overcast", 8.6, st)
            self.assertEqual(len(f["oled"]), 4)
            for line in f["oled"]:
                self.assertLessEqual(len(line), 21)
                self.assertTrue(line.isascii())
            self.assertEqual(len(f["rgb"]), 3)
            self.assertIn(f["rgb_mode"], ("steady", "breathe", "off"))
            self.assertEqual((f["firmware"]["oled_text"], f["firmware"]["rgb"], f["firmware"]["spk_audio"]),
                             (False, False, False))
        f = product_device.frame(song, rec, at(17, 5), "overcast", 8.6, {"kind": "start", "rate": 0.861})
        self.assertEqual(f["oled"][3], "start 0.86x")
        self.assertEqual(f["oled"][2], "17:05 overcast 9C")
        self.assertTrue(f["oled"][1].endswith(" N +r"))
        f = product_device.frame(song, rec, at(17, 5), "rain", None, {"kind": "note", "count": 7, "threshold": 12})
        self.assertEqual(f["oled"][3], "+1 note 7/12")
        self.assertEqual(product_device.frame(None, None, at(1), "wx?", None, {"kind": "echo", "date": "2026-11-28"})
                         ["oled"][3], "echo 2026-11-28")


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=1, exit=True)
