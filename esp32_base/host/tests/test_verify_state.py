"""Tests of the /verify state machine (duet_host/verify_state.py): step lists from the REAL installed bundle (read only)
and from a recorded-melody source, gestures and intents, rev / log / cause bookkeeping, the OLED lines. Plain unittest,
no link, no HTTP, no threads; the clocks are fake ones the tests move.

    cd host && $PY tests/test_verify_state.py
"""
import datetime as dt
import sys
import unittest
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
ROOT = HOST.parent
sys.path.insert(0, str(HOST))

from duet_host import product_bundle  # noqa: E402
from duet_host import verify_state as vs  # noqa: E402

REAL = (product_bundle.find_bundle(ROOT / "songs").folder if product_bundle.find_bundle(ROOT / "songs") else ROOT / "songs" / "bundle" / "20261128_194716_r19")
TZ = dt.timezone(dt.timedelta(hours=-5))


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def wall():
    return dt.datetime(2026, 11, 28, 21, 5, tzinfo=TZ)


def recorded_song():
    """What render_recorded returns, in the bundle's shape (one timebase orig, a synth vocal, piano_cello)."""
    return {"id": "recorded", "kind": "recorded", "title": "recorded", "_sr": 44100,
            "timebases": [{"id": "orig", "tempo_ratio": 1.0, "frames": 441000, "duration_s": 10.0,
                           "vocals": [{"id": "orig", "kind": "synth", "file": "vocals/orig.flac"}],
                           "accompaniments": [{"id": "piano_cello", "file": "accompaniment/piano_cello.flac"}]}]}


def load_real():
    b, errs, _ = product_bundle.validate(REAL, check_audio=False)
    if b is None:
        raise unittest.SkipTest(f"the real bundle {REAL} is not valid here: {errs[:3]}")
    return b


def sources_of(bundle, recorded=None):
    out = [{"id": s["id"], "title": s["title"], "title_ascii": s.get("title_ascii"), "kind": "bundle",
            "song": dict(s, _sr=bundle["sr"], kind="bundle")} for s in bundle["songs"]]
    if recorded:
        out.append({"id": "recorded", "title": "the melody I just recorded", "title_zh": "刚录的旋律",
                    "title_en": "the melody I just recorded", "title_ascii": "my melody",
                    "kind": "recorded", "song": recorded})
    return out


def ids(steps):
    return [s["id"] for s in steps]


class TestSteps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = load_real()
        cls.dream = next(s for s in cls.b["songs"] if s["id"] == "frost_dreamers")
        cls.scar = next(s for s in cls.b["songs"] if s["id"] == "makemi_scarborough_fair")

    def test_real_bundle_shape_as_the_contract_says(self):
        self.assertEqual([t["id"] for t in self.dream["timebases"]], ["orig", "night", "cover_b"])
        self.assertEqual([t["id"] for t in self.scar["timebases"]], ["orig", "night"])

    def test_m2_dreamers(self):
        self.assertEqual(ids(vs.m2_steps(self.dream, "orig")), ["none", "piano_cello", "nodrums", "orig",
                                                                 "ambient_musicgen"])
        self.assertEqual(ids(vs.m2_steps(self.dream, "night")), ["none", "piano_cello", "nodrums"])
        self.assertEqual(ids(vs.m2_steps(self.dream, "cover_b")), ["none", "piano_cello"])
        amb = vs.m2_steps(self.dream, "orig")[-1]
        self.assertFalse(amb["aligned"])
        self.assertIn("voice muted", amb["label_en"])

    def test_m2_scarborough_has_no_original_backing(self):
        self.assertEqual(ids(vs.m2_steps(self.scar, "orig")), ["none", "piano_cello", "ambient_musicgen"])
        self.assertEqual(ids(vs.m2_steps(self.scar, "night")), ["none", "piano_cello"])

    def test_m3(self):
        self.assertEqual(ids(vs.m3_steps(self.dream)), ["orig:orig", "orig:voice_a", "orig:voice_b", "cover_b:voice_b",
                                                        "night:voice_b"])
        self.assertEqual(ids(vs.m3_steps(self.scar)), ["orig:orig", "orig:voice_a", "orig:voice_b", "night:voice_b"])
        self.assertEqual(vs.m3_steps(recorded_song()), [])

    def test_recorded_steps(self):
        self.assertEqual(ids(vs.m2_steps(recorded_song(), "orig")), ["none", "piano_cello"])

    def test_recipe_problem_and_fit(self):
        self.assertIsNone(vs.recipe_problem(self.dream, {"timebase": "orig", "vocal": "orig", "accompaniment": "none"}))
        self.assertIn("accompaniment", vs.recipe_problem(self.scar, {"timebase": "orig", "vocal": "orig",
                                                                      "accompaniment": "nodrums"}))
        self.assertIn("vocal", vs.recipe_problem(self.dream, {"timebase": "cover_b", "vocal": "orig",
                                                              "accompaniment": "piano_cello"}))
        r, notes = vs.fit_recipe(self.dream, {"timebase": "cover_b", "vocal": "voice_b", "accompaniment": "nodrums",
                                              "rain": True})
        self.assertEqual(r, {"timebase": "cover_b", "vocal": "voice_b", "accompaniment": "piano_cello", "rain": True})
        self.assertTrue(notes)

    def test_position_maps_by_tempo_ratio(self):
        self.assertAlmostEqual(vs.map_position(44.0, self.dream, "orig", "night"), 50.0, places=6)
        self.assertAlmostEqual(vs.map_position(50.0, self.dream, "night", "orig"), 44.0, places=6)


class TestMachine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = load_real()

    def setUp(self):
        self.clock = Clock()
        self.rec = None
        self.m = vs.Machine(lambda: sources_of(self.b, self.rec), clock=self.clock, wall=wall)

    def g(self, gesture, cause="board", **kw):
        rev = self.m.rev
        fx = self.m.gesture(gesture, cause, **kw)
        self.assertEqual(self.m.rev, rev + 1, f"{gesture} must bump rev exactly once")
        self.assertEqual(self.m.last_change["cause"], cause)
        return fx

    def test_start_state(self):
        s = self.m.snapshot()
        self.assertEqual((s["module"], s["source"], s["output"], s["playing"]), (1, "frost_dreamers", "mac", False))
        self.assertEqual(s["recipe"], {"timebase": "orig", "vocal": "orig", "accompaniment": "piano_cello",
                                       "rain": False})
        self.assertEqual(s["outputs_available"], ["mac"])
        self.assertEqual(s["board"]["spk_gain"], 0)
        self.assertEqual(s["audio"]["engine"], "not_available")
        self.assertEqual(len(s["oled"]), 4)

    def test_double_steps_backing_and_starts(self):
        fx = self.g("double")
        s = self.m.snapshot()
        self.assertEqual((s["module"], s["recipe"]["accompaniment"], s["playing"]), (2, "nodrums", True))
        self.assertEqual(fx, [("player", None)])
        self.assertIn("starts from the last position", s["log"][0]["what_en"])
        self.assertEqual(s["log"][0]["cause"], "board")
        self.assertEqual(s["oled"][0], "M2 backing")
        self.assertEqual(s["rgb"]["mode"], "steady")
        seen = [s["recipe"]["accompaniment"]]
        for _ in range(4):
            self.g("double")
            seen.append(self.m.recipe["accompaniment"])
        self.assertEqual(seen, ["nodrums", "orig", "ambient_musicgen", "none", "piano_cello"])

    def test_ambient_plays_alone_and_gives_the_position_back(self):
        self.m.gesture("double", "board")           # nodrums, playing from 0
        self.clock.t += 30.0
        self.m.gesture("double", "board")           # orig backing
        self.m.gesture("double", "board")           # ambient: own loop from 0
        s = self.m.snapshot()
        self.assertTrue(s["recipe_effect"]["vocal_muted"])
        self.assertAlmostEqual(s["duration_s"], 29.94, places=2)
        self.assertAlmostEqual(s["position_s"], 0.0, places=3)
        self.clock.t += 35.0                        # wraps over its own length
        self.assertAlmostEqual(self.m.snapshot()["position_s"], 35.0 - 29.94, places=2)
        self.m.gesture("double", "board")           # none: back to the song position
        self.assertAlmostEqual(self.m.snapshot()["position_s"], 30.0, places=3)

    def test_triple_cycle_and_backing_fallback(self):
        self.m.intent({"recipe": {"accompaniment": "nodrums"}})
        self.m.intent({"seek_s": 44.0})
        got = []
        for _ in range(5):
            self.g("triple", "page", simulated=True)
            got.append((self.m.recipe["timebase"], self.m.recipe["vocal"], self.m.recipe["accompaniment"]))
        self.assertEqual(got, [("orig", "voice_a", "nodrums"), ("orig", "voice_b", "nodrums"),
                               ("cover_b", "voice_b", "piano_cello"), ("night", "voice_b", "piano_cello"),
                               ("orig", "orig", "piano_cello")])
        log = self.m.snapshot()["log"]
        self.assertTrue(all(e.get("simulated") for e in log[:5]))
        self.assertIn("backing nodrums -> piano_cello", log[2]["what_en"])
        # night entered at 44 s of cover_b (ratio 1.0): 50 s in night; back to orig: 44 s
        self.assertAlmostEqual(self.m.snapshot()["position_s"], 44.0, places=3)

    def test_triple_over_ambient_brings_an_aligned_backing(self):
        for _ in range(3):
            self.m.gesture("double", "board")
        self.assertEqual(self.m.recipe["accompaniment"], "ambient_musicgen")
        self.m.gesture("triple", "board")
        self.assertEqual((self.m.recipe["vocal"], self.m.recipe["accompaniment"]), ("voice_a", "piano_cello"))

    def test_scarborough(self):
        self.m.intent({"source": "makemi_scarborough_fair"})
        self.assertEqual(self.m.recipe["accompaniment"], "piano_cello")
        self.m.gesture("double", "board")
        self.assertEqual(self.m.recipe["accompaniment"], "ambient_musicgen")
        self.m.gesture("double", "board")
        self.assertEqual(self.m.recipe["accompaniment"], "none")
        with self.assertRaises(vs.IntentError):
            self.m.intent({"recipe": {"accompaniment": "nodrums"}})

    def test_single_pauses_and_asks_the_board_only_from_the_page(self):
        self.m.gesture("double", "board")
        self.assertTrue(self.m.playing)
        fx = self.g("single", "board", acted=True)
        self.assertFalse(self.m.playing)
        self.assertEqual(self.m.module, 1)
        self.assertNotIn("take", [e[0] for e in fx])             # the board already acted: no second toggle
        self.m.board["connected"] = True
        fx = self.g("single", "page", simulated=True)
        self.assertIn(("take", {"op": "toggle"}), fx)
        self.m.board["connected"] = False
        fx = self.g("single", "page", simulated=True)
        self.assertNotIn("take", [e[0] for e in fx])
        self.assertIn("needs the board", self.m.snapshot()["log"][0]["what_en"])

    def test_long_is_cat_and_many_does_nothing(self):
        self.m.gesture("double", "board")
        fx = self.g("long")
        s = self.m.snapshot()
        self.assertEqual((s["module"], s["cat"]["on"], s["playing"]), ("cat", True, False))
        self.assertIn(("weather", None), fx)
        self.assertEqual(s["oled"][0], "CAT")
        self.assertEqual(s["oled"][1], "21:05 Sat")
        self.assertTrue(s["oled_breathe"])
        self.assertEqual(s["rgb"]["mode"], "breathe")
        self.m.set_weather(False, "weather offline")
        self.assertEqual(self.m.snapshot()["oled"][2], "weather offline")
        before = dict(self.m.recipe)
        self.assertEqual(self.g("many"), [])
        self.assertEqual((self.m.module, self.m.recipe), ("cat", before))

    def test_board_acted_alone(self):
        self.g("double", acted=True, host_present=False)
        self.assertEqual(self.m.module, 2)
        self.assertFalse(self.m.playing)
        self.assertIn("acted alone", self.m.snapshot()["log"][0]["what_en"])

    def test_recording_blocks_a_step(self):
        self.m.note_take({"state": "recording"})
        fx = self.g("double", "page", simulated=True)
        self.assertEqual(fx, [])
        self.assertIn("recording", self.m.snapshot()["log"][0]["what_en"])

    def test_recorded_source(self):
        self.rec = recorded_song()
        self.m.recorded_ready(self.rec, {"stamp": "20261128_210000", "key": "C major", "bpm": 100,
                                         "chords": ["C", "G"]})
        s = self.m.snapshot()
        self.assertEqual((s["source"], s["module"], s["playing"], s["recipe"]["accompaniment"]),
                         ("recorded", 2, True, "piano_cello"))
        self.assertIn({"id": "recorded", "title": "the melody I just recorded", "title_zh": "刚录的旋律",
                       "title_en": "the melody I just recorded", "kind": "recorded"}, s["sources"])
        self.assertEqual(s["steps"]["m3"], [])
        fx = self.g("triple", "board")
        self.assertEqual(fx, [])
        self.assertEqual(self.m.snapshot()["oled"][0], "M3 needs a song")
        self.assertIn("nothing changed", self.m.snapshot()["log"][0]["what_en"])
        self.g("double")
        self.assertEqual(self.m.recipe["accompaniment"], "none")

    def test_intents_validate_before_changing(self):
        rev = self.m.rev
        for bad in ({}, {"nope": 1}, {"source": "x"}, {"recipe": {"timebase": "nope"}}, {"output": "board"},
                    {"seek_s": -1}, {"play": "yes"}, {"m1": {"tempo": 300}}, {"spk_gain": 10},
                    {"cat": {"note": True, "stop": True}}, {"source": "makemi_scarborough_fair", "play": 1}):
            with self.assertRaises(vs.IntentError, msg=str(bad)):
                self.m.intent(bad)
        self.assertEqual(self.m.rev, rev)
        self.assertEqual(self.m.source, "frost_dreamers")

    def test_intents(self):
        ans, fx = self.m.intent({"play": True})
        self.assertEqual(fx, [("player", None)])
        self.clock.t += 5
        self.assertAlmostEqual(self.m.snapshot()["position_s"], 5.0)
        self.m.intent({"recipe": {"timebase": "night"}})
        self.assertAlmostEqual(self.m.snapshot()["position_s"], 5.0 / 0.88, places=3)
        self.m.intent({"output": "mac"})
        self.m.report_now(12.5, True)
        self.assertAlmostEqual(self.m.snapshot()["position_s"], 12.5)
        with self.assertRaises(vs.IntentError):
            self.m.intent({"m1": {"replay": True}})          # no board: refused, nothing changes
        self.m.board["connected"] = True
        _, fx = self.m.intent({"m1": {"transpose": 3, "tempo": 80, "replay": True}})
        self.assertIn(("take", {"op": "play", "transpose": 3, "tempo": 80}), fx)
        self.assertFalse(self.m.playing)
        ans, fx = self.m.intent({"send_to_m2": True})
        self.assertEqual(fx, [])
        self.assertEqual((ans["ok"], bool(ans["reason_zh"]), bool(ans["reason_en"])), (False, True, True))
        self.assertIn("refused", self.m.snapshot()["log"][0]["what_en"])
        _, fx = self.m.intent({"cat": {"slow_start": True}})
        self.assertEqual(fx, [("cat_trial", {"what": "slow_start"})])
        self.assertEqual(self.m.module, "cat")

    def test_board_output_and_gain(self):
        self.m.board_connected({"fw": "duet_live", "ver": "0.7.0", "cap": {"btn", "oled", "rgb", "spk"},
                                "spk_fs": 16000}, "sim-live", "sim", "sim-live")
        s = self.m.snapshot()
        self.assertEqual(s["board"]["cap"], ["btn", "oled", "rgb", "spk"])
        self.assertTrue(s["board"]["simulator"])
        self.assertEqual(s["outputs_available"], ["mac"])      # the engine is not available
        self.m.set_engine("ready", "test engine")
        self.assertEqual(self.m.outputs_available(), ["board", "mac"])
        _, fx = self.m.intent({"spk_gain": 40})
        self.assertEqual(fx, [("spk_gain", 40)])
        self.m.intent({"output": "board"})
        with self.assertRaises(vs.IntentError):
            self.m.report_now(1.0, True)
        self.m.board_connected({"fw": "duet_live", "ver": "0.7.0", "cap": ["btn", "oled", "rgb", "spk"]},
                               "sim-live", "sim", "sim-live")
        self.assertEqual(self.m.spk_gain, 0)                   # back to 0 on every connect
        self.m.board_disconnected("拔了", "unplugged", "board")
        s = self.m.snapshot()
        self.assertEqual((s["board"]["connected"], s["board"]["reason"], s["output"]), (False, "unplugged", "mac"))

    def test_board_output_position_after_timebase_change(self):
        """While the board plays, a timebase change must not leave the player's old (unmapped) position in charge:
        the hub would seek back to it."""
        self.m.board_connected({"fw": "duet_live", "ver": "0.7.0", "cap": ["btn", "oled", "rgb", "spk"]},
                               "sim-live", "sim", "sim-live")
        self.m.set_engine("ready", "test")
        self.m.intent({"output": "board"})
        self.m.intent({"play": True})
        self.m.note_player({"playing": True, "position_s": 44.0})
        self.m.intent({"recipe": {"timebase": "night"}})
        self.assertAlmostEqual(self.m.snapshot()["position_s"], 50.0, places=3)   # 44 / 0.88, not 44
        self.assertAlmostEqual(self.m.player["position_s"], 50.0, places=3)
        self.m.intent({"seek_s": 10.0})
        self.assertAlmostEqual(self.m.snapshot()["position_s"], 10.0, places=3)

    def test_m1_volume(self):
        self.assertEqual(self.m.snapshot()["m1"]["volume"], 20)
        ans, fx = self.m.intent({"m1": {"volume": 35}})
        self.assertEqual((ans["ok"], fx), (True, []))                # no board: kept, sent on connect
        self.assertIn("sent on connect", self.m.snapshot()["log"][0]["what_en"])
        self.m.board["connected"] = True
        _, fx = self.m.intent({"m1": {"volume": 50}})
        self.assertEqual(fx, [("take_settings", {"volume": 50})])
        _, fx = self.m.intent({"m1": {"volume": 40, "replay": True}})
        self.assertEqual(fx[0], ("take_settings", {"volume": 40}))
        self.assertEqual(fx[-1][0], "take")
        with self.assertRaises(vs.IntentError):
            self.m.intent({"m1": {"volume": -1}})

    def test_output_choice_survives_reconnect_and_hints(self):
        info = {"fw": "duet_live", "ver": "0.7.0", "cap": ["btn", "oled", "rgb", "spk"], "spk_fs": 48000}
        self.m.set_engine("ready", "test")
        self.m.board_connected(info, "auto", "board", "/dev/cu.x")
        self.m.intent({"output": "board"})
        self.m.intent({"spk_gain": 40})
        self.m.board_disconnected("拔了", "unplugged", "board")
        self.assertEqual((self.m.output, self.m.output_wanted), ("mac", "board"))
        self.m.board_connected(info, "auto", "board", "/dev/cu.x", via="page /verify")
        s = self.m.snapshot()
        self.assertEqual((s["output"], s["board"]["spk_gain"]), ("board", 0))
        self.assertIn("output: board speaker", s["log"][0]["what_en"])
        self.assertIn("(request from page /verify)", s["log"][0]["what_en"])
        self.assertIsNone(s["hint"])                                  # nothing plays
        self.m.intent({"play": True})
        self.assertEqual(self.m.snapshot()["hint"]["why"], "gain_zero")
        self.m.intent({"spk_gain": 30})
        self.m.note_take({"state": "recording"})
        self.assertEqual(self.m.snapshot()["hint"]["why"], "muted_recording")

    def test_synth_vocal_words(self):
        tb = {"vocals": [{"id": "orig", "kind": "synth", "label_zh": "旋律（合成音色）",
                          "label_en": "Melody (synth, the board-like wavetable)"}]}
        zh, en, oled = vs.voice_words(tb, "orig")
        self.assertTrue(zh.startswith("旋律："))
        self.assertTrue(en.startswith("melody: "))
        self.assertEqual(oled, "melody: synth")
        self.assertEqual(vs.voice_words({"vocals": [{"id": "voice_a", "kind": "converted"}]}, "voice_a")[2], "voice A")

    def test_every_logged_change_has_a_cause(self):
        self.m.gesture("double", "board")
        self.m.intent({"play": False})
        self.m.say("server", "x", "x")
        for e in self.m.snapshot()["log"]:
            self.assertIn(e["cause"], vs.CAUSES)
            self.assertTrue(e["what_zh"] and e["what_en"])
        revs = [e["rev"] for e in self.m.snapshot()["log"]]
        self.assertEqual(revs, sorted(set(revs), reverse=True))

    def test_module_colours_after_the_cap(self):
        from duet_host import proto
        capped = {}
        for mod, (r, g, b, mode) in vs.RGB.items():
            c = proto.rgb_capped(r, g, b)
            self.assertGreaterEqual(max(c), 12, (mod, c))
            capped[mod] = tuple(c)
        self.assertEqual(len(set(capped.values())), 4, capped)
        # far enough apart to tell by eye: some channel differs by 8 or more between any two modules
        mods = list(capped)
        for i in range(4):
            for j in range(i + 1, 4):
                self.assertGreaterEqual(max(abs(x - y) for x, y in zip(capped[mods[i]], capped[mods[j]])), 8)
        self.m.gesture("double", "board")
        self.assertEqual(self.m.snapshot()["rgb"]["capped"], list(capped[2]))

    def test_oled_is_ascii_21(self):
        for g in ("double", "triple", "long", "single"):
            self.m.gesture(g, "board", acted=True)
            for line in self.m.snapshot()["oled"]:
                self.assertTrue(line.isascii() and len(line) <= 21, line)


if __name__ == "__main__":
    unittest.main(verbosity=1)
