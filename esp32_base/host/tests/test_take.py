"""Tests of the take mode on the Mac side (sketch duet_live 0.4.0 / 0.5.0): the TAKE_CTRL / TAKE_STATE / SIM_BUTTON
frames (both lengths of each), the Python mirror of cleanRecording and of the playback settings transpose / tempo
(duet_host/take.py), and Link.take_ctrl against the simulator in live mode (board_sim --live, target "sim-live"),
including the simulated button and a take replayed with other settings. Standard library unittest.

    .venv/bin/python host/tests/test_take.py            (from esp32_base/)

Touches no hardware: the link is always the simulator, never "auto" or a /dev path; no Mac microphone or speaker
is used. A whole take in the simulator runs in real time (about 8 s recording + 8.4 s playback; the playback
settings test records 8 s again and plays about 7 s).
"""
import struct
import sys
import time
import unittest
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))

from duet_host import proto, take  # noqa: E402
from duet_host.link import Link  # noqa: E402
from duet_host.proto import T  # noqa: E402

# The fake melody's 14 notes as the tracker gives them in one loop, and the 11 left after cleanRecording (the same
# lists are RAW_NOTES / TAKE_NOTES in firmware/host_tests/test_take.cpp).
RAW = [(60, 96, 464), (60, 592, 976), (67, 1088, 1472), (67, 1584, 1968), (69, 2096, 2480), (69, 2592, 2976),
       (67, 3088, 3968), (65, 4096, 4464), (65, 4592, 4976), (64, 5088, 5472), (64, 5584, 5968), (62, 6096, 6464),
       (62, 6592, 6976), (60, 7088, 7968)]
CLEAN = [(60, 96, 464), (60, 592, 976), (67, 1088, 1968), (69, 2096, 2976), (67, 3088, 3968), (65, 4096, 4464),
         (65, 4592, 4976), (64, 5088, 5968), (62, 6096, 6464), (62, 6592, 6976), (60, 7088, 7968)]
HARM = [57, 57, 64, 65, 64, 62, 62, 60, 59, 59, 57]
REC_S = 8.03          # stop between the 14th note's off (7968 ms) and the next loop's first note (8096 ms)


def as_notes(rows):
    return [{"midi": m, "vel": 0, "on_ms": a, "off_ms": b} for m, a, b in rows]


def wait_state(link, state, timeout):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        if link.take_ctrl(proto.TK_CMD_QUERY)["state"] == state:
            return True
        time.sleep(0.05)
    return False


paired, stopped_prefix = take.paired, take.stopped_prefix

# ====================================================================== 1. frames and the mirror
class TestTakeProto(unittest.TestCase):
    def test_codes_and_lengths(self):
        self.assertEqual((T.TAKE_CTRL, T.SIM_BUTTON, T.TAKE_STATE), (0x1A, 0x1B, 0x2B))
        self.assertEqual(proto.LEN_RANGE[T.TAKE_CTRL], (4, 6))
        self.assertEqual(proto.LEN_RANGE[T.SIM_BUTTON], (1, 1))
        self.assertEqual(proto.LEN_RANGE[T.TAKE_STATE], (16, 18))
        self.assertEqual((proto.TAKE_CTRL_LEN, proto.TAKE_CTRL_LEN_V1, proto.TAKE_STATE_LEN, proto.TAKE_STATE_LEN_V1),
                         (6, 4, 18, 16))
        self.assertEqual(proto.LN_TAKE, 0x08)
        self.assertEqual((proto.TK_FAKE, proto.TK_MELODY, proto.TK_HARMONY, proto.TF_BUTTON, proto.TF_REPLY),
                         (1, 2, 4, 0x40, 0x80))

    def test_builders(self):
        fr = proto.take_ctrl(5, proto.TK_CMD_START, fake=True, melody=True, harmony=False, volume=300, bpm=90)
        self.assertEqual(fr[2:6], bytes([0x1A, 5, 4, 0]))
        self.assertEqual(fr[6:10], bytes([1, 0x03, 255, 90]))
        fr = proto.take_ctrl(6, proto.TK_CMD_PLAY)
        self.assertEqual(fr[6:10], bytes([3, 0x06, 30, 120]))
        self.assertEqual(proto.sim_button(1, True)[6], 1)
        got = proto.Parser().feed(proto.take_ctrl(1, 0) + proto.sim_button(2, False))
        self.assertEqual([(g.type, g.seq) for g in got], [(T.TAKE_CTRL, 1), (T.SIM_BUTTON, 2)])

    def test_builder_settings(self):
        # 0 / 100: the old 4-byte payload (a firmware before 0.5.0 understands it); anything else: 6 bytes
        self.assertEqual(len(proto.take_ctrl(1, proto.TK_CMD_PLAY, transpose=0, tempo=100)), 6 + 4 + 1)
        fr = proto.take_ctrl(2, proto.TK_CMD_PLAY, transpose=-7, tempo=150)
        self.assertEqual(fr[4:6], bytes([6, 0]))
        self.assertEqual(fr[6:12], bytes([3, 0x06, 30, 120, 0xF9, 150]))
        self.assertEqual(proto.take_ctrl(3, 1, transpose=5)[10:12], bytes([5, 100]))
        self.assertEqual(proto.take_ctrl(3, 1, tempo=50)[10:12], bytes([0, 50]))
        # clamped as on the board
        self.assertEqual(proto.take_ctrl(4, 3, transpose=40, tempo=999)[10:12], bytes([12, 200]))
        self.assertEqual(proto.take_ctrl(4, 3, transpose=-40, tempo=0)[10:12], bytes([0xF4, 50]))
        # forced lengths
        self.assertEqual(proto.take_ctrl(5, 3, ext=True)[4:6], bytes([6, 0]))
        self.assertEqual(proto.take_ctrl(5, 3, ext=True)[10:12], bytes([0, 100]))
        self.assertEqual(proto.take_ctrl(5, 3, transpose=3, ext=False)[4:6], bytes([4, 0]))
        got = proto.Parser().feed(proto.take_ctrl(6, 3, transpose=2) + proto.take_ctrl(7, 3))
        self.assertEqual([(g.seq, len(g.payload)) for g in got], [(6, 6), (7, 4)])
        # 5 bytes is inside the header range (so the stream stays in sync) but no builder makes it
        self.assertEqual(len(proto.Parser().feed(proto.encode(T.TAKE_CTRL, 8, bytes(5)))), 1)
        with self.assertRaises(ValueError):
            proto.encode(T.TAKE_CTRL, 9, bytes(7))

    def test_decoder(self):
        p = struct.pack("<BBBBHHII", 2, 1, 0x80 | 0x40 | 0x06, 30, 11, 14, 1234, 7968)
        d = proto.decode_take_state(p)
        self.assertEqual((d["state"], d["state_name"], d["result"], d["result_name"]), (2, "playing", 1, "ok"))
        self.assertEqual((d["fake"], d["melody"], d["harmony"], d["button"], d["reply"]), (False, True, True, True, True))
        self.assertEqual((d["volume"], d["notes"], d["raw_notes"], d["pos_ms"], d["dur_ms"]), (30, 11, 14, 1234, 7968))
        self.assertEqual(proto.decode_payload(proto.Frame(int(T.TAKE_STATE), 0, p))["notes"], 11)
        self.assertEqual((d["transpose"], d["tempo"]), (0, 100))          # 16 bytes: a firmware before 0.5.0
        p18 = p + struct.pack("<bB", -5, 150)
        d = proto.decode_take_state(p18)
        self.assertEqual((d["notes"], d["dur_ms"], d["transpose"], d["tempo"]), (11, 7968, -5, 150))
        got = proto.Parser().feed(proto.encode(T.TAKE_STATE, 3, p) + proto.encode(T.TAKE_STATE, 4, p18))
        self.assertEqual([len(g.payload) for g in got], [16, 18])
        n = proto.decode_live_note(bytes([1, 60, 90, 0x08 | 0x01, 96, 0, 0, 0]))
        self.assertTrue(n["take"] and n["fake"])

    def test_clean_mirror(self):
        self.assertEqual([(n["midi"], n["on_ms"], n["off_ms"]) for n in take.clean(as_notes(RAW))], CLEAN)
        rows = [(60, 0, 300), (60, 420, 600), (62, 600, 699), (64, 800, 900), (64, 1021, 1200), (67, 1300, 1400),
                (67, 1450, 1460), (67, 1500, 1700)]     # the same case as test_clean in test_take.cpp
        self.assertEqual([(n["midi"], n["on_ms"], n["off_ms"]) for n in take.clean(as_notes(rows))],
                         [(60, 0, 600), (64, 800, 900), (64, 1021, 1200), (67, 1300, 1700)])
        self.assertEqual(take.harmonize(as_notes(CLEAN), "third_below"), HARM)
        self.assertEqual(take.harmonize(as_notes(CLEAN), None), [-1] * 11)
        ev = take.playback_events(as_notes(CLEAN[:1]), HARM[:1])
        self.assertEqual(ev, [(1, 60, 96), (3, 57, 96), (2, 60, 464), (4, 57, 464)])
        self.assertEqual(take.playback_events(as_notes(CLEAN[:1]), HARM[:1], harmony_on=False), [(1, 60, 96), (2, 60, 464)])
        self.assertEqual(take.level({"take": "2"}), 2)
        self.assertEqual((take.level({"take": "1"}), take.level({}), take.level({"take": "x"})), (1, 0, 0))
        evs = [{"kind": 1, "midi": m, "t_ms": a} if k == 0 else {"kind": 2, "midi": m, "t_ms": b}
               for m, a, b in RAW for k in (0, 1)]
        self.assertEqual([(n["midi"], n["on_ms"], n["off_ms"]) for n in take.notes_from_events(evs)], RAW)


    def test_settings_mirror(self):
        notes = as_notes(CLEAN)
        base = take.playback_events(notes, HARM)
        self.assertEqual(take.playback_events(notes, HARM, transpose=0, tempo=100), base)
        up = take.playback_events(notes, HARM, transpose=5, tempo=200)
        self.assertEqual(up, [(k, m + 5, t // 2) for k, m, t in base])
        down = take.playback_events(notes, HARM, transpose=-7, tempo=50)
        self.assertEqual(down, [(k, m - 7, t * 2) for k, m, t in base])
        self.assertEqual(take.playback_events(notes[:1], HARM[:1], transpose=1, tempo=150),
                         [(1, 61, 64), (3, 58, 64), (2, 61, 309), (4, 58, 309)])     # 96*100//150, 464*100//150
        # clamped as the board clamps: transpose to -12..+12, tempo to 50..200, notes to 0..127
        self.assertEqual(take.playback_events(notes, HARM, transpose=40, tempo=999),
                         take.playback_events(notes, HARM, transpose=12, tempo=200))
        self.assertEqual(take.playback_events(notes, HARM, transpose=-40, tempo=0),
                         take.playback_events(notes, HARM, transpose=-12, tempo=50))
        hi = take.playback_events([{"midi": 120, "on_ms": 0, "off_ms": 200}], [125], transpose=12)
        self.assertEqual(hi, [(1, 127, 0), (3, 127, 0), (2, 127, 200), (4, 127, 200)])
        lo = take.playback_events([{"midi": 5, "on_ms": 0, "off_ms": 200}], [-1], transpose=-12)
        self.assertEqual(lo, [(1, 0, 0), (2, 0, 200)])       # no harmony stays no harmony (not -1 - 12)
        # 120 s at tempo 50: 240000 ms
        self.assertEqual(take.played_ms(120000, 50), 240000)
        self.assertEqual(take.played_ms(7968, 200), 3984)
        self.assertTrue(paired(down) and paired(up))


# ====================================================================== 2. the simulator
class TestTakeSim(unittest.TestCase):
    def setUp(self):
        self.link = Link.open("sim-live")
        self.addCleanup(self.link.close)

    def test_info_and_query(self):
        info = self.link.hello()
        # 0.7.0: the simulator reports the firmware's own version (was "0.6.0")
        self.assertEqual((info.get("ver"), info.get("take")), ("0.7.0", "2"))
        # 0.6.0: the status screen field; the simulator has no screen. Its own keys still fit after it.
        self.assertEqual(info.get("oled"), "0")
        self.assertNotIn("oled_addr", info)
        for k in ("sim", "sink_blocks", "sink_peak", "sink_crc"):
            self.assertIn(k, info)
        fr, _dt = self.link._request(T.HELLO, proto.hello, T.INFO, 1.0)    # the raw INFO text
        text = fr.payload.decode("ascii")
        self.assertLessEqual(len(text), 240)
        self.assertIn(";take=2;oled=0;cap=bors;spk_fs=22050;sim=1;", text)   # 0.7.0: cap, spk_fs after oled
        st = self.link.take_ctrl(proto.TK_CMD_QUERY)
        self.assertTrue(st["reply"])
        self.assertEqual((st["state"], st["result"], st["notes"], st["volume"]), (0, 0, 0, 30))
        self.assertEqual((st["transpose"], st["tempo"]), (0, 100))        # boot defaults

    def test_whole_fake_take(self):
        self.link.configure("third_below", 0, 4)
        st = self.link.take_ctrl(proto.TK_CMD_START, fake=True, volume=40)
        self.assertEqual((st["state_name"], st["fake"], st["volume"]), ("recording", True, 40))
        lst = self.link.live_ctrl(listen=True, sing=True, fake=True, wait_hw=False)   # refused while recording
        self.assertFalse(lst["listen"] or lst["sing"])
        time.sleep(REC_S)
        rec = [n for n in self.link.live_drain()["notes"]]
        self.assertTrue(all(n["take"] and n["fake"] for n in rec))
        self.assertEqual([(n["midi"], n["on_ms"], n["off_ms"]) for n in take.notes_from_events(rec)], RAW)
        periodic = [s for s in self.link.take_states if s["state"] == proto.TS_RECORDING]
        self.assertGreater(len(periodic), 70)
        st = self.link.take_ctrl(proto.TK_CMD_STOP_PLAY)
        self.assertEqual((st["state_name"], st["result_name"], st["notes"], st["raw_notes"], st["dur_ms"]),
                         ("playing", "ok", 11, 14, 7968))
        self.assertTrue(wait_state(self.link, proto.TS_IDLE, 10.0))
        pb = [(n["kind"], n["midi"], n["t_ms"]) for n in self.link.live_drain()["notes"] if n["take"]]
        self.assertEqual(pb, take.playback_events(as_notes(CLEAN), HARM))
        info = self.link.hello()
        self.assertGreater(int(info["sink_peak"]), 2000)
        last = self.link.last_take_state
        self.assertEqual((last["state"], last["result"], last["notes"]), (0, 1, 11))
        # replay, then stop during playback: the sounding notes end, the state goes idle
        self.link.live_clear()
        st = self.link.take_ctrl(proto.TK_CMD_PLAY, harmony=False)
        self.assertEqual((st["state_name"], st["melody"], st["harmony"]), ("playing", True, False))
        time.sleep(1.2)                                   # inside note 3 (67, 1088 .. 1968)
        st = self.link.take_ctrl(proto.TK_CMD_STOP_PLAYBACK)
        self.assertEqual(st["state_name"], "idle")
        ev = [(n["kind"], n["midi"]) for n in self.link.live_drain()["notes"]]
        self.assertEqual(ev, [(1, 60), (2, 60), (1, 60), (2, 60), (1, 67), (2, 67)])
        # play again while it plays: starts from the top and still ends (no voice left sounding)
        st = self.link.take_ctrl(proto.TK_CMD_PLAY)
        time.sleep(1.2)
        st = self.link.take_ctrl(proto.TK_CMD_PLAY)
        self.assertEqual((st["state_name"], st["pos_ms"]), ("playing", 0))
        self.assertTrue(wait_state(self.link, proto.TS_IDLE, st["dur_ms"] / 1000 + 3.0))
        self.link.live_clear()
        # the simulated button (no Mac: no HOST_BEAT): a double click plays the take again, a press stops it
        # (0.7.0: the double click acts 400 ms after the second release; the press during playback acts at once)
        self.link.take_states.clear()
        for _ in range(2):
            self.link.sim_button(True)
            time.sleep(0.08)
            self.link.sim_button(False)
            time.sleep(0.12)
        time.sleep(0.45)
        btn = [s for s in self.link.take_states if s["button"]]
        self.assertTrue(btn and btn[-1]["state_name"] == "playing", btn)
        time.sleep(0.4)
        self.link.sim_button(True)
        time.sleep(0.08)
        self.link.sim_button(False)
        time.sleep(0.15)
        btn = [s for s in self.link.take_states if s["button"]]
        self.assertEqual(btn[-1]["state_name"], "idle")
        self.assertEqual(self.link.take_ctrl(proto.TK_CMD_QUERY)["state"], proto.TS_IDLE)

    def test_playback_settings(self):
        """Record once (settings 0 / 100), then replay the same take transposed and faster, transposed and slower
        (stopped early), and with the old 4-byte payload: the stored take is unchanged."""
        self.link.configure("third_below", 0, 4)
        st = self.link.take_ctrl(proto.TK_CMD_START, fake=True)
        self.assertEqual((st["state_name"], st["transpose"], st["tempo"]), ("recording", 0, 100))
        time.sleep(REC_S)
        st = self.link.take_ctrl(proto.TK_CMD_STOP)                        # stop without playing
        self.assertEqual((st["state_name"], st["notes"], st["dur_ms"]), ("idle", 11, 7968))
        notes = as_notes(CLEAN)
        # up 5 at 200 %: the whole playback, at half the time
        self.link.live_clear()
        st = self.link.take_ctrl(proto.TK_CMD_PLAY, transpose=5, tempo=200)
        self.assertEqual((st["state_name"], st["transpose"], st["tempo"], st["dur_ms"], st["pos_ms"]),
                         ("playing", 5, 200, 3984, 0))
        t0 = time.monotonic()
        self.assertTrue(wait_state(self.link, proto.TS_IDLE, 4.0 + 3.0))
        dt = time.monotonic() - t0
        self.assertLess(dt, 5.5)                                           # 3984 ms + the release tail
        pb = [(n["kind"], n["midi"], n["t_ms"]) for n in self.link.live_drain()["notes"] if n["take"]]
        self.assertEqual(pb, take.playback_events(notes, HARM, transpose=5, tempo=200))
        self.assertTrue(paired(pb))
        periodic = [s for s in self.link.take_states if s["state"] == proto.TS_PLAYING]
        self.assertTrue(periodic and all(s["dur_ms"] == 3984 and s["transpose"] == 5 for s in periodic))
        # a query (4 bytes, no settings) does not reset them
        st = self.link.take_ctrl(proto.TK_CMD_QUERY)
        self.assertEqual((st["transpose"], st["tempo"], st["dur_ms"]), (5, 200, 3984))
        # down 7 at 50 %: twice as long; stopped after 1.5 s
        self.link.live_clear()
        st = self.link.take_ctrl(proto.TK_CMD_PLAY, transpose=-7, tempo=50)
        self.assertEqual((st["state_name"], st["transpose"], st["tempo"], st["dur_ms"]), ("playing", -7, 50, 15936))
        time.sleep(1.5)
        mid = self.link.take_ctrl(proto.TK_CMD_QUERY)
        self.assertTrue(1300 <= mid["pos_ms"] <= 1800, mid["pos_ms"])
        st = self.link.take_ctrl(proto.TK_CMD_STOP_PLAYBACK)
        self.assertEqual(st["state_name"], "idle")
        pb = [(n["kind"], n["midi"], n["t_ms"]) for n in self.link.live_drain()["notes"] if n["take"]]
        self.assertTrue(stopped_prefix(pb, take.playback_events(notes, HARM, transpose=-7, tempo=50)), pb)
        self.assertEqual(pb[0], (proto.LN_HEARD_ON, 60 - 7, 192))
        # clamped by the board: +40 / 999 -> +12 / 200
        st = self.link.take_ctrl(proto.TK_CMD_PLAY, transpose=40, tempo=999)
        self.assertEqual((st["transpose"], st["tempo"]), (12, 200))
        # the old 4-byte PLAY: 0 / 100 again, the take as recorded
        self.link.live_clear()
        st = self.link.take_ctrl(proto.TK_CMD_PLAY)
        self.assertEqual((st["state_name"], st["transpose"], st["tempo"], st["dur_ms"], st["notes"]),
                         ("playing", 0, 100, 7968, 11))
        time.sleep(1.2)
        self.link.take_ctrl(proto.TK_CMD_STOP_PLAYBACK)
        pb = [(n["kind"], n["midi"], n["t_ms"]) for n in self.link.live_drain()["notes"] if n["take"]]
        self.assertTrue(stopped_prefix(pb, take.playback_events(notes, HARM)), pb)
        # a raw 6-byte TAKE_CTRL with 0 / 100 means the same as the 4-byte one
        self.link.send(proto.take_ctrl(200, proto.TK_CMD_QUERY, ext=True))
        time.sleep(0.2)
        self.assertEqual((self.link.last_take_state["seq"], self.link.last_take_state["tempo"]), (200, 100))
        self.assertEqual(self.link.stats()["bad_header"], 0)


    def test_button_single_click_and_empty_take(self):
        # 0.7.0 (was test_button_long_press_and_empty_take: a long press recorded): a single click records from the
        # simulator's "real microphone" (silence), 400 ms after its release; the next press stops it: no notes
        self.link.sim_button(True)
        time.sleep(0.1)
        self.link.sim_button(False)
        time.sleep(0.55)
        st = self.link.take_ctrl(proto.TK_CMD_QUERY)
        self.assertEqual((st["state_name"], st["fake"]), ("recording", False))
        self.assertTrue(any(s["button"] and s["state"] == proto.TS_RECORDING for s in self.link.take_states))
        time.sleep(0.5)
        self.link.sim_button(True)
        time.sleep(0.1)
        self.link.sim_button(False)
        time.sleep(0.15)
        st = self.link.take_ctrl(proto.TK_CMD_QUERY)
        self.assertEqual((st["state_name"], st["result_name"], st["notes"]), ("idle", "no_notes", 0))
        self.assertEqual(self.link.take_ctrl(proto.TK_CMD_PLAY)["result_name"], "no_notes")

    def test_abortive_recording_keeps_the_take(self):
        """0.7.0: a recording with no note that lasted under 700 ms (a fumbled double click: record, stop at once)
        leaves the previous take current (result "kept"); a longer silent one replaces it as before."""
        self.link.take_ctrl(proto.TK_CMD_START, fake=True)
        time.sleep(2.2)
        st = self.link.take_ctrl(proto.TK_CMD_STOP)
        kept = st["notes"]
        self.assertGreaterEqual(kept, 3)
        self.link.take_ctrl(proto.TK_CMD_START)                 # the "real microphone": silence
        time.sleep(0.2)
        st = self.link.take_ctrl(proto.TK_CMD_STOP)
        self.assertEqual((st["state_name"], st["result_name"], st["notes"]), ("idle", "kept", kept))
        self.assertEqual(self.link.take_ctrl(proto.TK_CMD_PLAY)["result_name"], "ok")
        self.link.take_ctrl(proto.TK_CMD_STOP_PLAYBACK)
        time.sleep(0.1)
        # the button: two clicks 0.5 s apart (two singles) -> the gesture that stopped it says kept
        self.link.events()
        self.link.sim_gesture("single")
        self.link.sim_gesture("single")
        btn = [e for e in self.link.events() if e["event"] == "button"]
        self.assertEqual([(e["gesture"], e["kept"]) for e in btn], [("single", False), ("single", True)])
        self.assertEqual(self.link.board_state()["screen_lines"][0], "M1 kept")
        self.assertEqual(self.link.last_take_state["result_name"], "kept")
        # a silent recording of 1 s replaces it
        self.link.take_ctrl(proto.TK_CMD_START)
        time.sleep(1.0)
        st = self.link.take_ctrl(proto.TK_CMD_STOP)
        self.assertEqual((st["result_name"], st["notes"]), ("no_notes", 0))

    def test_take_settings_only(self):
        """0.7.0: the playback volume / transpose / tempo without recording or playing; the take is not touched."""
        self.link.hello()
        self.link.take_ctrl(proto.TK_CMD_START, fake=True, volume=0)
        time.sleep(1.2)
        st = self.link.take_ctrl(proto.TK_CMD_STOP)
        notes, dur = st["notes"], st["dur_ms"]
        self.assertEqual(st["volume"], 0)
        d = self.link.take_settings(volume=55)
        self.assertEqual((d["state_name"], d["volume"], d["transpose"], d["tempo"], d["notes"], d["dur_ms"]),
                         ("idle", 55, 0, 100, notes, dur))
        d = self.link.take_settings(transpose=-30, tempo=300)        # clamped; the volume stays
        self.assertEqual((d["volume"], d["transpose"], d["tempo"]), (55, -12, 200))
        self.assertEqual(self.link.take_ctrl(proto.TK_CMD_QUERY)["notes"], notes)

    def test_take_settings_refused_by_an_old_firmware(self):
        with Link.open("sim") as lk:                    # the plain simulator: no take mode at all
            lk.hello()
            with self.assertRaises(Exception):
                lk.take_settings(volume=30, timeout=0.3)

    def test_refused_while_live(self):
        self.link.live_ctrl(listen=True, fake=True)
        st = self.link.take_ctrl(proto.TK_CMD_START, fake=True)
        self.assertEqual((st["state_name"], st["result_name"]), ("idle", "refused"))
        self.link.live_ctrl(listen=False)
        st = self.link.take_ctrl(proto.TK_CMD_START, fake=True)
        self.assertEqual(st["state_name"], "recording")
        time.sleep(0.6)
        st = self.link.take_ctrl(proto.TK_CMD_STOP)       # stop without playing
        self.assertEqual((st["state_name"], st["result_name"], st["notes"]), ("idle", "ok", 1))
        self.assertTrue(self.link.live_ctrl(listen=True, fake=True)["listen"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
