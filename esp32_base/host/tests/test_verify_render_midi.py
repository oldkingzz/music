"""Tests of verify_render.render_midi_song and tools/make_midi_song.py on a tiny synthetic POP909-like song. Plain
unittest.

    cd host && $PY tests/test_verify_render_midi.py            (prints OK)

The synthetic song (written with mido into a temporary folder, with beat_midi.txt, chord_midi.txt, key_audio.txt and
a minimal index.xlsx) is 50 bars of 4/4 at 120 bpm: verses low, a high chorus at bars 16..23 repeated at 36..43,
a BRIDGE riff, and a PIANO track with sustain pedal. It renders with the tiny synthetic note bank of
test_verify_render. One test reads (never writes) the real POP909 song 501: MIDI, index and the excerpt choice.
"""
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

HOST = Path(__file__).resolve().parents[1]
ROOT = HOST.parent
sys.path.insert(0, str(HOST))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from duet_host import product_bundle, verify_render as vr  # noqa: E402
from test_verify_render import make_bank  # noqa: E402

BEAT = 0.5
BARS = 50
CHORUS = [(16, 24), (36, 44)]
REAL = ROOT.parent / "duet_v0" / "data" / "external" / "pop909" / "POP909"


def write_xlsx(path, rows):
    cells = []
    for i, r in enumerate(rows, 1):
        cs = "".join(f'<c r="{chr(65 + j)}{i}" t="inlineStr"><is><t>{v}</t></is></c>' for j, v in enumerate(r))
        cells.append(f'<row r="{i}">{cs}</row>')
    xml = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
           + "".join(cells) + "</sheetData></worksheet>")
    with zipfile.ZipFile(str(path), "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", xml)


def make_song(root, sid="042"):
    """Returns the chord labels per bar (C G Am F) used by the annotation."""
    import mido
    d = Path(root) / sid
    d.mkdir(parents=True)
    tpb = 480
    prog = [("C:maj", 60), ("G:maj", 67), ("A:min", 69), ("F:maj", 65)]
    mel, bridge, piano = [], [], []                  # (start beat, dur beats, pitch, vel)
    for bar in range(BARS):
        b0 = bar * 4
        lab, root_m = prog[bar % 4]
        ch = any(a <= bar < e for a, e in CHORUS)
        if 4 <= bar < BARS - 2 and not (24 <= bar < 28):
            base = 72 if ch else 60
            third = 4 if lab.endswith("maj") else 3
            pat = [0, third, 7, third] if ch else [0, 2, third, 2]
            if ch:
                for i, p in enumerate(pat):
                    mel.append((b0 + i, 0.9, base + (root_m - 60) % 12 + p - (12 if root_m > 64 else 0), 85))
            else:
                for i, p in enumerate(pat):
                    mel.append((b0 + i, 0.9, base + (root_m - 60) % 12 + p + (bar % 3), 80))
        else:
            bridge.append((b0, 2, 76, 90))
        for i in range(4):                           # left hand root, right hand triad
            piano.append((b0 + i, 0.9, root_m - 24, 70))
        piano.append((b0, 3.5, root_m - 12, 60))
    mf = mido.MidiFile(ticks_per_beat=tpb)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    mf.tracks.append(t0)
    for name, notes, pedal in (("MELODY", mel, False), ("BRIDGE", bridge, False), ("PIANO", piano, True)):
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        ev = []
        for s, du, p, v in notes:
            ev.append((int(s * tpb), 1, mido.Message("note_on", note=p, velocity=v)))
            ev.append((int((s + du) * tpb), 0, mido.Message("note_off", note=p, velocity=0)))
        if pedal:
            for bar in range(BARS):
                ev.append((int(bar * 4 * tpb) + 10, 2, mido.Message("control_change", control=64, value=100)))
                ev.append((int((bar * 4 + 3.9) * tpb), 0, mido.Message("control_change", control=64, value=0)))
        ev.sort(key=lambda x: (x[0], x[1]))
        last = 0
        for t, _, m in ev:
            tr.append(m.copy(time=t - last))
            last = t
        mf.tracks.append(tr)
    mf.save(str(d / f"{sid}.mid"))
    beats = "\n".join(f"{k * BEAT} {1.0 if k % 2 == 0 else 0.0} {1.0 if k % 4 == 0 else 0.0}"
                      for k in range(BARS * 4))
    (d / "beat_midi.txt").write_text(beats + "\n")
    (d / "chord_midi.txt").write_text("".join(f"{b * 4 * BEAT}\t{(b + 1) * 4 * BEAT}\t{prog[b % 4][0]}\n"
                                              for b in range(BARS)))
    (d / "key_audio.txt").write_text(f"0.0\t{BARS * 4 * BEAT}\tC:maj\n")
    write_xlsx(Path(root) / "index.xlsx", [["song_id", "name", "artist", "modify_times", "num_beats_per_measure"],
                                           [sid, "测试歌 Test", "某歌手", "1", "2"],
                                           ["043", "另一首", "别人", "1", "2"]])
    return prog


class TestMidiSong(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.pop = cls.root / "POP909"
        cls.pop.mkdir()
        make_song(cls.pop)
        cls.bank = make_bank(cls.root / "bank", piano=(36, 84), cello=(36, 55), secs=0.6)
        cls.out = cls.root / "songs" / "library" / "pop909_042"
        cls.entry = vr.render_midi_song(cls.pop, 42, out_dir=cls.out, bank_dir=cls.bank)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_tracks_and_index(self):
        tr = vr.midi_tracks(self.pop / "042" / "042.mid")
        self.assertEqual({"MELODY", "BRIDGE", "PIANO"} <= set(tr), True)
        self.assertAlmostEqual(tr["MELODY"]["notes"][0]["on"], 4 * 4 * BEAT, places=6)       # 120 bpm
        self.assertTrue(tr["PIANO"]["pedal"])
        idx = vr.pop909_index(self.pop)
        self.assertEqual(idx[0]["name"], "测试歌 Test")
        self.assertEqual(vr.label_root_quality("C:maj/3"), (0, "maj"))
        self.assertEqual(vr.label_root_quality("A:min7"), (9, "min"))
        self.assertEqual(vr.label_root_quality("Bb:7"), (10, "maj"))
        self.assertEqual(vr.label_root_quality("N"), (None, None))
        self.assertEqual(vr.label_root_quality("D:sus4"), (2, "other"))

    def test_shape_and_levels(self):
        e, out = self.entry, self.out
        b, err, warn = product_bundle.validate(out)
        self.assertEqual(err, [], err)
        self.assertEqual(len(b["songs"]), 1)
        self.assertTrue((out / "DONE").is_file())
        self.assertEqual(e["id"], "pop909_042")
        self.assertEqual(e["origin"], "dataset")
        self.assertEqual(e["license"], vr.POP909_LICENSE)
        self.assertEqual((e["title"], e["artist"]), ("测试歌 Test", "某歌手"))
        self.assertTrue(e["title_ascii"].isascii() and len(e["title_ascii"]) <= 21)
        self.assertEqual([t["id"] for t in e["timebases"]], ["orig", "night"])
        for tb in e["timebases"]:
            self.assertEqual([v["id"] for v in tb["vocals"]], ["orig", "piano"])
            self.assertTrue(all(v["kind"] == "synth" for v in tb["vocals"]))
            self.assertEqual([a["id"] for a in tb["accompaniments"]], ["piano_cello", "pop909_piano"])
            self.assertTrue(all(a["aligned"] for a in tb["accompaniments"]))
            ys = {}
            for key in ("vocals", "accompaniments"):
                for it in tb[key]:
                    y, sr = sf.read(str(out / it["file"]), dtype="float64", always_2d=True)
                    self.assertEqual(len(y), tb["frames"])
                    ys[(key, it["id"])] = y.mean(axis=1)
            for (k1, v), yv in ys.items():
                if k1 != "vocals":
                    continue
                self.assertAlmostEqual(vr.lufs(yv, sr), vr.MELODY_LUFS + tb["gain_db"], delta=0.6)
                for (k2, a), ya in ys.items():
                    if k2 == "accompaniments":
                        self.assertLessEqual(20 * np.log10(np.max(np.abs(yv + ya))), -0.9)
                        self.assertAlmostEqual(vr.lufs(ya, sr) - vr.lufs(yv, sr), vr.BACKING_OFFSET_LU, delta=0.7)
        night = e["timebases"][1]
        self.assertAlmostEqual(night["tempo_ratio"], 0.88)
        self.assertEqual(night["semitones"], -2)
        self.assertAlmostEqual(night["duration_s"] - vr.LIB_TAIL_S,
                               (e["timebases"][0]["duration_s"] - vr.LIB_TAIL_S) / 0.88, delta=0.01)
        text = json.dumps(e, ensure_ascii=False).lower()
        for w in ("no singing", "synth", "human-made", "没有人声", "not a recording"):
            self.assertIn(w, text)

    def test_excerpt_on_a_bar_and_with_the_chorus(self):
        t0, t1 = self.entry["excerpt_in_source"]
        bar = 4 * BEAT
        self.assertAlmostEqual(t0 / bar, round(t0 / bar), places=6)
        self.assertAlmostEqual(t1 / bar, round(t1 / bar), places=6)
        self.assertTrue(vr.EXCERPT_MIN_S <= t1 - t0 <= vr.EXCERPT_MAX_S)
        ch = self.entry["analysis"]["excerpt_choice"]["chorus_bars"]
        self.assertTrue(set(ch) & set(range(16, 24)))           # the high repeated bars are found
        self.assertTrue(any(t0 <= b * bar < t1 for b in ch))
        self.assertTrue(self.entry["analysis"]["melody"])

    def test_scores(self):
        s = self.entry["analysis"]["hmm_vs_annotation"]
        for k in ("same_root", "same_root_and_quality", "key_same", "beats_scored"):
            self.assertIn(k, s)
        self.assertGreater(s["beats_scored"], 100)
        self.assertTrue(0.0 <= s["same_root"] <= 1.0)
        self.assertTrue(s["key_same_signature"])                 # a C / Am song: our key has no sharps or flats
        # the scorer itself on a hand-made case: HMM says I (C) everywhere in C major
        bt = [0.0, 0.5, 1.0, 1.5, 2.0]
        ann = [(0.0, 1.0, "C:maj"), (1.0, 1.5, "C:min"), (1.5, 2.0, "N")]
        r = vr.score_against(bt, [0, 0, 0, 0], 0, "C major", ann, "A:min", 0.0)
        self.assertEqual(r["beats_scored"], 3)
        self.assertAlmostEqual(r["same_root"], 1.0)
        self.assertAlmostEqual(r["same_root_and_quality"], 2 / 3, places=3)
        self.assertFalse(r["key_same"])
        self.assertTrue(r["key_same_signature"])

    def test_never_overwrites_and_cli(self):
        with self.assertRaises(FileExistsError):
            vr.render_midi_song(self.pop, 42, out_dir=self.out, bank_dir=self.bank)
        py = sys.executable
        r = subprocess.run([py, str(ROOT / "tools" / "make_midi_song.py"), "--pop909", str(self.pop), "--list", "歌手"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("042", r.stdout)
        self.assertNotIn("043", r.stdout)
        r = subprocess.run([py, str(ROOT / "tools" / "make_midi_song.py"), "--pop909", str(self.pop),
                            "--songs", str(self.root / "songs"), "42"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("skipped", r.stdout)                       # batch mode skips what exists

    def test_pedal_and_window(self):
        notes = [{"on": 1.0, "off": 1.2, "midi": 60, "vel": 70}, {"on": 3.0, "off": 3.2, "midi": 62, "vel": 70}]
        w = vr._window(notes + [{"on": 0.5, "off": 1.5, "midi": 50, "vel": 70}], 0.9, 3.1)
        self.assertEqual([n["midi"] for n in w], [60, 62])
        self.assertAlmostEqual(w[1]["off"], 3.1 - 0.9)
        ext = vr._pedal_extend(notes, [(0.9, True), (2.0, False), (3.1, True)], 0.0, 10.0)
        self.assertAlmostEqual(ext[0]["sound_end"], 2.0)          # held by the pedal until it lifts
        self.assertAlmostEqual(ext[1]["sound_end"], 3.2 + 2.0)    # pedal never lifts: 2 s more, then the file decays


class TestRealSong501(unittest.TestCase):
    def test_real_501_reads(self):
        d = REAL / "501"
        if not (d / "501.mid").is_file():
            print("SKIPPED: POP909 not on this Mac")
            return
        idx = vr.pop909_index(REAL)
        row = next(r for r in idx if r["song_id"] == "501")
        self.assertEqual(row["name"], "明月天涯")
        tr = vr.midi_tracks(d / "501.mid")
        self.assertGreater(len(tr["MELODY"]["notes"]), 300)
        b, dn = vr.read_beats(d / "beat_midi.txt")
        t0, t1, how = vr.choose_excerpt(tr["MELODY"]["notes"], b, dn)
        self.assertTrue(vr.EXCERPT_MIN_S <= t1 - t0 <= vr.EXCERPT_MAX_S)
        self.assertIn(t0, [b[i] for i in range(len(b)) if dn[i]])
        self.assertEqual(vr.read_key(d / "key_audio.txt"), "E:min")


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=1, exit=True)
