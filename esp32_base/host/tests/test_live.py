"""Tests of the live chain on the Mac side (sketch duet_live): the new frames, the 16 kHz fake-microphone mirror,
the Link methods against the simulator in live mode (board_sim --live, target "sim-live"), and check_live's skip.
Standard library unittest.

    .venv/bin/python host/tests/test_live.py            (from esp32_base/)

Touches no hardware: the link is always the simulator, never "auto" or a /dev path; no Mac microphone or speaker
is used. Check records go to a temporary directory.
"""
import contextlib
import io
import json
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))
sys.path.insert(0, str(HOST / "checks"))

import numpy as np  # noqa: E402

from duet_host import fake_audio, proto, runlog  # noqa: E402
from duet_host.link import Link, LinkError  # noqa: E402
from duet_host.proto import T  # noqa: E402

# The same golden values are asserted in firmware/host_tests/test_live.cpp (C++ side).
LOOP16_CRC = 0xA35C56ED
FIRST16 = [0, 36, 136, 283, 463, 660, 858, 1042]
KNOWN16 = {100: -3973, 1000: 3859, 5000: -5844, 12345: 7408, 127999: 0}
TWINKLE = [60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60]


# ====================================================================== 1. the new frames
class TestLiveProto(unittest.TestCase):
    def test_codes_and_lengths(self):
        self.assertEqual((T.LIVE_CTRL, T.SYNTH_NOTE, T.LIVE_NOTE, T.LIVE_STATE, T.MIC_HOP),
                         (0x18, 0x19, 0x28, 0x29, 0x2A))
        for t, n in ((T.LIVE_CTRL, 4), (T.SYNTH_NOTE, 2), (T.LIVE_NOTE, 8), (T.LIVE_STATE, 24), (T.MIC_HOP, 512)):
            self.assertEqual(proto.LEN_RANGE[t], (n, n))
        self.assertEqual(proto.LEN_RANGE[T.MIC_AUDIO], (480, 480))      # the old ones are untouched
        self.assertEqual(proto.LEN_RANGE[T.AUDIO_STATS], (48, 48))

    def test_builders(self):
        fr = proto.live_ctrl(7, listen=True, sing=False, fake=True, monitor=True, volume=150, bpm=90)
        self.assertEqual(fr[2:7], bytes([0x18, 7, 4, 0, 0x0D]))
        self.assertEqual(fr[7:10], bytes([150, 90, 0]))                  # > 100 is clamped by the device
        fr = proto.synth_note(3, 69, 200)
        self.assertEqual(fr[6:8], bytes([69, 127]))
        got = proto.Parser().feed(proto.live_ctrl(1, True, True, False, False) + proto.synth_note(2, 60, 0))
        self.assertEqual([(g.type, g.seq) for g in got], [(T.LIVE_CTRL, 1), (T.SYNTH_NOTE, 2)])

    def test_decoders(self):
        n = proto.decode_live_note(bytes([3, 57, 99, 1, 4, 3, 2, 1]))
        self.assertEqual((n["kind"], n["kind_name"], n["midi"], n["vel"], n["fake"], n["from_host"], n["t_ms"]),
                         (3, "sung_on", 57, 99, True, False, 0x01020304))
        p = struct.pack("<BBbbfBbbBIHHI", 0x81 | 0x20, 100, -1, 57, 261.5, 97, -14, -50, 0, 123456, 14, 13, 0xA0B0C0D0)
        s = proto.decode_live_state(p)
        self.assertEqual((s["listen"], s["spk_up"], s["reply"], s["sing"], s["error"]), (True, True, True, False, False))
        self.assertEqual((s["heard"], s["sung"], s["freq"], s["conf"], s["level"], s["cents"]), (-1, 57, 261.5, 97, -14, -50))
        self.assertEqual((s["hops"], s["heard_n"], s["sung_n"], s["spk_blocks"]), (123456, 14, 13, 0xA0B0C0D0))
        self.assertNotIn("reserved", s)
        hop = proto.decode_mic_hop(struct.pack("<256h", *range(-128, 128)))
        self.assertEqual((len(hop), hop[0], hop[-1]), (256, -128, 127))
        fr = proto.Frame(int(T.LIVE_NOTE), 0, bytes(8))
        self.assertEqual(proto.decode_payload(fr)["kind"], 0)


# ====================================================================== 2. the 16 kHz mirror
class TestMirror16(unittest.TestCase):
    def test_golden_values_shared_with_cpp(self):
        x = fake_audio.samples16(0, fake_audio.LOOP16)
        self.assertEqual(fake_audio.LOOP16, 128000)
        self.assertEqual([int(v) for v in x[:8]], FIRST16)
        for n, v in KNOWN16.items():
            self.assertEqual(int(x[n]), v, n)
        self.assertEqual(int(x.astype(np.int64).sum()), 37410)
        self.assertEqual(fake_audio.peak(x), 11999)
        self.assertEqual(fake_audio.crc32(x), LOOP16_CRC)

    def test_scalar_equals_numpy(self):
        idx = set(range(0, 400)) | set(range(fake_audio.LOOP16 - 300, fake_audio.LOOP16 + 300))
        for s, ln, _ in fake_audio.note_table16():
            for d in (-1, 0, 1, 79, 80, 81, ln - 161, ln - 160, ln - 159, ln - 1, ln, ln + 1):
                if s + d >= 0:
                    idx.add(s + d)
        rng = np.random.default_rng(2)
        idx |= set(int(v) for v in rng.integers(0, 3 * fake_audio.LOOP16, 2000))
        idx = sorted(idx)
        x = fake_audio.samples16(idx[0], idx[-1] - idx[0] + 1)
        for n in idx:
            self.assertEqual(int(x[n - idx[0]]), fake_audio.sample16(n), n)

    def test_melody_gaps_and_the_50ms_variant(self):
        x = fake_audio.samples16(0, fake_audio.LOOP16)
        for s, sound, _ in fake_audio.note_table16():
            self.assertTrue(np.all(x[s + sound: s + sound + fake_audio.GAP16] == 0))
            self.assertGreater(int(np.max(np.abs(x[s: s + sound].astype(np.int32)))), 10000)
        self.assertEqual([m for _, _, m in fake_audio.note_table16()], TWINKLE)
        y = fake_audio.samples16(0, fake_audio.LOOP16, gap=fake_audio.GAP16_50MS)
        self.assertTrue(all(fake_audio.sample16(n, fake_audio.GAP16_50MS) == int(y[n]) for n in range(0, 128000, 997)))
        self.assertEqual(fake_audio.hop16(3).tolist(), x[768:1024].tolist())

    def test_the_24khz_mirror_is_unchanged(self):
        self.assertEqual(fake_audio.crc32(fake_audio.samples(0, fake_audio.LOOP)), 0x1F16E13D)
        self.assertEqual((fake_audio.RATE, fake_audio.GAP, fake_audio.LOOP), (24000, 1200, 192000))


# ====================================================================== 3. the link to the simulator as duet_live
class TestLinkSimLive(unittest.TestCase):
    def setUp(self):
        self.link = Link.open("sim-live")
        self.addCleanup(self.link.close)

    def test_info(self):
        info = self.link.hello()
        self.assertEqual((self.link.kind, self.link.port), ("sim", "sim-live"))
        for k, v in (("fw", "duet_live"), ("ver", "0.7.0"), ("proto", "2"), ("live", "1"), ("mic_rate", "16000"),
                     ("spk_rate", "22050"), ("mic_pins", "11/12/13"), ("spk_pins", "4/5/6"), ("sim", "1"),
                     ("oled", "0")):
            self.assertEqual(info.get(k), v, k)
        self.assertNotIn("audio", info)              # so check_audio skips this firmware

    def test_live_ctrl_reply_and_gates(self):
        st = self.link.live_ctrl()
        self.assertTrue(st["reply"])
        self.assertFalse(st["listen"] or st["sing"] or st["mic_up"] or st["spk_up"])
        st = self.link.live_ctrl(listen=True, sing=True, fake=False, volume=40, bpm=0)
        self.assertTrue(st["listen"] and st["sing"] and st["mic_up"] and st["spk_up"] and not st["fake"])
        self.assertEqual(st["volume"], 40)
        st = self.link.live_ctrl(listen=False, volume=250)
        self.assertEqual(st["volume"], 100)

    def test_periodic_states_never_answer_a_request(self):
        # Periodic LIVE_STATE frames have their own seq (from 0 at every LISTEN edge); a LIVE_CTRL waiting for its
        # reply must only take the frame with LS_REPLY.
        self.link.live_ctrl(listen=True, fake=True)
        for _ in range(60):
            st = self.link.live_ctrl(listen=True, fake=True)
            self.assertTrue(st["reply"])
            time.sleep(0.01)
        states = list(self.link.live_states)
        self.assertGreater(len(states), 5)
        self.assertTrue(all(not s["reply"] for s in states))

    def test_melody_notes_and_drain(self):
        self.link.configure("third_below", 0, 4)
        self.link.live_ctrl(listen=True, fake=True)
        time.sleep(1.1)                              # 68 hops: notes 1, 2 and the start of 3
        got = self.link.live_drain()
        notes = got["notes"]
        self.assertEqual([(n["kind_name"], n["midi"], n["t_ms"]) for n in notes[:6]],
                         [("heard_on", 60, 96), ("sung_on", 57, 96), ("heard_off", 60, 464), ("sung_off", 57, 464),
                          ("heard_on", 60, 592), ("sung_on", 57, 592)])
        self.assertEqual([n["seq"] for n in notes], list(range(len(notes))))
        self.assertTrue(all(n["fake"] for n in notes))
        self.assertGreaterEqual(len(got["states"]), 10)
        self.assertEqual(len(self.link.live_notes), 0)   # drained

    def test_monitor_hops_equal_the_mirror(self):
        self.link.live_ctrl(listen=True, fake=True, monitor=True)
        time.sleep(0.6)
        self.link.live_ctrl(listen=False)
        hops = self.link.live_drain()["hops"]
        self.assertGreater(len(hops), 30)
        self.assertEqual([h["seq"] for h in hops], list(range(len(hops))))
        x = np.frombuffer(b"".join(h["pcm"] for h in hops), dtype="<i2")
        self.assertTrue(np.array_equal(x, fake_audio.samples16(0, len(x))))

    def test_synth_note_needs_sing(self):
        self.link.live_ctrl(sing=False)
        self.link.synth_note(69, 100)
        time.sleep(0.15)
        self.assertEqual(len(self.link.live_notes), 0)
        st0 = self.link.live_ctrl(sing=True)
        self.link.synth_note(69, 100)
        time.sleep(0.4)
        self.link.synth_note(69, 0)
        st1 = self.link.live_ctrl(sing=True)
        ev = self.link.live_drain()["notes"]
        self.assertEqual([(n["kind_name"], n["midi"], n["from_host"], n["t_ms"]) for n in ev],
                         [("sung_on", 69, True, 0), ("sung_off", 69, True, 0)])
        self.assertGreater(st1["spk_blocks"], st0["spk_blocks"] + 20)
        self.assertGreater(int(self.link.hello()["sink_peak"]), 1000)
        self.assertEqual(st1["sung_n"], 0)            # host notes are not plug-in notes

    def test_ping_and_notes_still_work(self):
        self.link.configure("third_below", 0, 4)
        self.link.live_ctrl(listen=True, fake=True, monitor=True, sing=True)
        for _ in range(20):
            self.assertGreater(self.link.ping()["rtt_us"], 0)
        self.assertEqual(self.link.note(0, 64, 0.0, None)["midi"], 60)


class TestOldSimUnchanged(unittest.TestCase):
    def test_plain_sim_has_no_live_chain(self):
        link = Link.open("sim")
        self.addCleanup(link.close)
        info = link.hello()
        self.assertEqual(info["fw"], "board_sim")
        self.assertNotIn("live", info)
        self.assertEqual(link.port, "sim")
        with self.assertRaises(LinkError):
            link.live_ctrl(listen=True, timeout=0.3)
        self.assertGreater(link.ping()["rtt_us"], 0)


# ====================================================================== 4. the live check's skip
class TestCheckLive(unittest.TestCase):
    def run_check(self, *argv):
        import check_live
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        old_runs, old_argv = runlog.RUNS, sys.argv
        runlog.RUNS = Path(tmp.name)
        sys.argv = ["check_live.py", *argv]
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                rc = check_live.main()
        finally:
            runlog.RUNS, sys.argv = old_runs, old_argv
        lines = (Path(tmp.name) / "checks.jsonl").read_text().splitlines()
        return rc, out.getvalue(), json.loads(lines[-1])

    def test_skips_firmware_without_live(self):
        rc, text, rec = self.run_check("--target", "sim")
        self.assertEqual(rc, 0, text)
        self.assertIn("skipped: this firmware has no live chain", text)
        self.assertEqual(rec["skipped"], "no live chain")

    def test_expected_list_matches_reference(self):
        import check_live
        notes = [{"kind": k, "midi": m, "t_ms": t} for k, m, t in check_live.EXPECTED]
        heard = [m for k, m, _ in check_live.EXPECTED if k == proto.LN_HEARD_ON]
        sung = [m for k, m, _ in check_live.EXPECTED if k == proto.LN_SUNG_ON]
        self.assertEqual(heard, TWINKLE + [60])
        self.assertEqual(check_live.reference_sung(notes), sung)


# ====================================================================== 6. firmware 0.7.0: the driver of section 3
class TestBoardV7Proto(unittest.TestCase):
    def test_codes_lengths_and_helpers(self):
        self.assertEqual((T.HOST_BEAT, T.OLED_TEXT, T.RGB, T.BOARD_QUERY, T.GESTURE, T.BOARD_STATE),
                         (0x1C, 0x1D, 0x1E, 0x1F, 0x2C, 0x2D))
        self.assertEqual(proto.LEN_RANGE[T.OLED_TEXT], (87, 87))
        self.assertEqual(proto.LEN_RANGE[T.BOARD_STATE], (44, 176))
        self.assertEqual(proto.caps({"cap": "bor"}), {"btn", "oled", "rgb"})
        self.assertEqual(proto.caps({"cap": "bors"}), {"btn", "oled", "rgb", "spk"})
        self.assertEqual(proto.caps({}), set())
        # the cut is what the board shows: 4 lines, printable ASCII, 21 characters
        self.assertEqual(proto.oled_cut(["caf\u00e9", "x" * 30, "tab\there", "4", "fifth"]),
                         ["caf?", "x" * 21, "tab?here", "4"])
        self.assertEqual(proto.oled_cut([]), ["", "", "", ""])
        # the same CRC as firmware/host_tests/test_board.cpp pins for these lines
        self.assertEqual(proto.screen_crc(["Module 2", "piano_cello", "", "1/4"]), 0x1C9C65FB)
        self.assertEqual(proto.rgb_capped(255, 128, 0), [24, 12, 0])
        self.assertEqual((proto.ttl_ds(5.0), proto.ttl_ds(0), proto.ttl_ds(-1), proto.ttl_ds(0.01), proto.ttl_ds(1e9)),
                         (50, 0, 0, 1, 0xFFFF))
        f = proto.oled_text(3, ["a"], breathe=True, ttl_s=2.5)
        self.assertEqual((f[2], len(f), f[6], f[7], f[8], f[9]), (T.OLED_TEXT, 6 + 87 + 1, 1, 25, 0, ord("a")))
        f = proto.rgb(4, 300, -5, 128, "breathe", 1.0)
        self.assertEqual(list(f[6:12]), [255, 0, 128, 2, 10, 0])
        with self.assertRaises(KeyError):
            proto.rgb(4, 1, 2, 3, "blink")


class TestBoardV7Sim(unittest.TestCase):
    def setUp(self):
        self.link = Link.open("sim-live")
        self.addCleanup(self.link.close)

    def test_hello_board_state_oled_rgb(self):
        info = self.link.hello()
        self.assertEqual((info["cap"], info["spk_fs"]), ({"btn", "oled", "rgb", "spk"}, 22050))
        st = self.link.board_state()
        for k in ("host_present", "beat_age_ms", "screen_source", "screen_lines", "screen_crc", "screen_breathe",
                  "screen_ttl_ms", "own_mode", "oled_hw", "drawn_crc", "drawn_count", "rgb_source", "rgb_mode",
                  "rgb_target", "rgb_shown", "rgb_ttl_ms", "take_state", "take_state_name", "button_pressed",
                  "button_raw", "gestures", "last_gesture", "uptime_ms", "seq", "rtt_us"):
            self.assertIn(k, st)
        self.assertEqual((st["host_present"], st["beat_age_ms"], st["screen_source"], st["own_mode"], st["oled_hw"],
                          st["drawn_crc"], st["last_gesture"]), (False, None, "own", "normal", False, None, None))
        self.assertEqual(st["screen_lines"], ["Duet", "1x = record"])
        self.assertEqual(st["screen_crc"], proto.screen_crc(st["screen_lines"]))
        self.assertTrue(self.link.host_beat())
        time.sleep(0.05)
        self.assertTrue(self.link.board_state()["host_present"])
        lines = ["M2", "piano_cello", "caf\u00e9", "y" * 25]
        st = self.link.oled_text(lines, breathe=True, ttl_s=0.6)
        self.assertEqual((st["screen_source"], st["screen_lines"], st["screen_breathe"]),
                         ("host", proto.oled_cut(lines), True))
        self.assertEqual(st["screen_crc"], proto.screen_crc(proto.oled_cut(lines)))
        time.sleep(0.8)
        self.assertEqual(self.link.board_state()["screen_source"], "own")
        st = self.link.rgb(255, 0, 255, mode="steady", ttl_s=0.6)
        self.assertEqual((st["rgb_target"], st["rgb_mode"]), ([24, 0, 24], "steady"))
        time.sleep(0.1)
        self.assertEqual((self.link.board_state()["rgb_shown"], self.link.board_state()["rgb_source"]),
                         ([24, 0, 24], "host"))
        time.sleep(0.7)
        self.assertEqual(self.link.board_state()["rgb_source"], "own")
        with self.assertRaises(ValueError):
            self.link.rgb(1, 2, 3, mode="blink")
        # the seq counter is shared by the three requests BOARD_STATE answers
        seqs = [self.link.board_state()["seq"], self.link.oled_text(["x"], ttl_s=0)["seq"],
                self.link.rgb(0, 0, 0, ttl_s=0)["seq"], self.link.board_state()["seq"]]
        self.assertEqual([(b - seqs[0]) & 0xFF for b in seqs], [0, 1, 2, 3])

    def test_events_from_the_simulated_button(self):
        self.link.hello()
        self.link.events()
        self.link.sim_gesture("long")                     # no Mac: the quiet screen
        ev = self.link.events()
        btn = [e for e in ev if e["event"] == "button"]
        self.assertEqual(len(btn), 1)
        e = btn[0]
        for k in ("kind", "gesture", "immediate", "host_present", "acted", "t_ms"):
            self.assertIn(k, e)
        self.assertEqual((e["kind"], e["gesture"], e["immediate"], e["host_present"], e["acted"]),
                         ("button", "long", False, False, True))
        self.assertEqual(self.link.board_state()["screen_lines"], ["CAT"])
        self.link.sim_gesture("single")                   # records (silence: the simulator's real microphone)
        time.sleep(0.3)
        ev = self.link.events()
        kinds = [(x["event"], x["kind"]) for x in ev]
        self.assertIn(("button", "button"), kinds)
        self.assertIn(("take", "take"), kinds)            # the TAKE_STATE copies carry kind "take"
        self.assertTrue(all("kind" in x and "event" in x for x in ev))
        self.link.take_ctrl(proto.TK_CMD_STOP)
        self.assertTrue(self.link.take_states)            # link.take_states still has them (separate queue)


class TestSimButtonBunched(unittest.TestCase):
    """(2026-11-28, S's report: 4 clicks counted as a triple in the simulator.) SIM_BUTTON frames that reach the
    simulator in one read (the host was late) used to give a 0 ms press: a lost click, a simulator artefact. The
    simulator now holds each level at least 30 ms."""

    def test_bunched_frames_still_count(self):
        with Link.open("sim-live") as lk:
            lk.hello()
            lk.events()
            lk.sim_gesture("long")
            # four clicks whose press and release go out in ONE write each (as if the host had been late)
            for k in range(4):
                lk.send(proto.sim_button(10 + 2 * k, True) + proto.sim_button(11 + 2 * k, False))
                time.sleep(0.15)
            time.sleep(0.6)
            btn = [e for e in lk.events() if e["event"] == "button"]
            self.assertEqual([(e["gesture"], e["clicks"]) for e in btn], [("long", 1), ("many", 4)])
            # S's sequence exactly: hold 1 s, release, then four clicks at once (the next press only a few ms after the
            # release). On the board a let-go under ~30 ms is a bounce (the first click would join the long press);
            # the simulator holds every level 30 ms, so here the four clicks count. A thumb cannot let go that briefly.
            lk.sim_button(True)
            time.sleep(1.0)
            lk.sim_button(False)
            for k in range(4):
                lk.sim_button(True)
                time.sleep(0.12)
                lk.sim_button(False)
                time.sleep(0.15)
            time.sleep(0.6)
            btn = [e for e in lk.events() if e["event"] == "button"]
            self.assertEqual([(e["gesture"], e["clicks"]) for e in btn], [("long", 1), ("many", 4)])
            # and all eight levels in one write: still four clicks
            data = b"".join(proto.sim_button(40 + k, k % 2 == 0) for k in range(8))
            lk.send(data)
            time.sleep(1.0)
            btn = [e for e in lk.events() if e["event"] == "button"]
            self.assertEqual([(e["gesture"], e["clicks"]) for e in btn], [("many", 4)])


class TestSpeakerStreamSim(unittest.TestCase):
    """Stage 2: the speaker stream against the simulator's ring (the board's own SpkStream), always at gain 0."""

    def test_stream_counters_crc_and_events(self):
        with Link.open("sim-live") as lk:
            info = lk.hello()
            self.assertEqual(info["spk_fs"], 22050)
            st = lk.spk_ctrl("query")
            for k in ("kind", "level_ms", "played", "underruns", "muted", "gain", "open"):
                self.assertIn(k, st)
            self.assertEqual((st["kind"], st["open"], st["gain"], st["reply"], st["ring_ms"]), ("spk", False, 0, True, 743))
            st = lk.spk_ctrl("start", gain=0)
            self.assertTrue(st["open"])
            x = (6000 * np.sin(2 * np.pi * 300 * np.arange(11025) / 22050)).astype(np.int16)
            lk.events()
            self.assertEqual(lk.spk_write(x), 11025)
            time.sleep(0.05)
            st = lk.spk_ctrl("query")
            self.assertEqual((st["rx_samples"], st["rx_frames"], st["seq_gaps"]), (11025, 44, 0))
            import zlib
            self.assertEqual(st["crc"], zlib.crc32(x.astype("<i2").tobytes()) & 0xFFFFFFFF)
            self.assertEqual(st["peak"], int(np.max(np.abs(x.astype(int)))))
            time.sleep(0.8)
            st = lk.spk_ctrl("query")
            self.assertEqual((st["played"], st["level"], st["gain"]), (11025, 0, 0))
            ev = [e for e in lk.events() if e["event"] == "spk"]
            self.assertGreater(len(ev), 8)
            self.assertTrue(all(e["kind"] == "spk" and not e["reply"] for e in ev))
            self.assertAlmostEqual(ev[0]["level_ms"], ev[0]["level"] * 1000 / 22050)
            self.assertEqual(lk.spk_ctrl("gain", gain=150)["gain"], 100)
            self.assertEqual(lk.spk_ctrl("gain", gain=0)["gain"], 0)
            with self.assertRaises(ValueError):
                lk.spk_ctrl("gain")
            with self.assertRaises(ValueError):
                lk.spk_ctrl("pause")
            self.assertFalse(lk.spk_ctrl("stop")["open"])
            self.assertEqual(lk.stats()["bad_header"], 0)


class TestBoardV7OldFirmware(unittest.TestCase):
    def test_fails_fast_without_the_capability(self):
        with Link.open("sim") as lk:                      # the plain simulator: no cap=
            info = lk.hello()
            self.assertEqual((info["cap"], info["spk_fs"]), (set(), None))
            t0 = time.monotonic()
            for call in (lambda: lk.oled_text(["x"]), lambda: lk.rgb(1, 2, 3), lambda: lk.board_state(),
                         lambda: lk.spk_ctrl("start", gain=0), lambda: lk.spk_write([0, 1])):
                with self.assertRaises(LinkError):
                    call()
            self.assertLess(time.monotonic() - t0, 0.1)    # at once, no 1 s timeout
            self.assertFalse(lk.host_beat())


if __name__ == "__main__":
    unittest.main(verbosity=2)
