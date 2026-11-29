"""Tests of verify_render.render_recorded (VERIFY_CONTRACT.md section 5). Plain unittest.

    cd host && $PY tests/test_verify_render.py            (prints OK)

All renders but one use a tiny synthetic note bank in a temporary folder (short sine files with a marked onset at
1 ms, the real bank's layout and curves), so they run in a fraction of a second and write a few hundred KB to a
temporary folder. One test reads (never writes) the real note bank of the newest bundle to prove its index covers
what the arranger emits and times a 20 s take rendered from it into a temporary folder.
"""
import json
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))

from duet_host import product_bundle, verify_render as vr  # noqa: E402

BSR = 22050
CURVES = {"piano_velocity_to_rms_dbfs_first_500ms_midi60": {"20": -33.35, "60": -18.44, "127": -7.8},
          "cello_velocity_to_rms_dbfs_first_500ms_midi48": {"20": -37.66, "60": -21.76, "127": -9.26},
          "cello_cc11_to_rms_dbfs_midi48_v72": {"40": -32.35, "64": -24.15, "104": -15.75, "127": -12.25}}


def make_bank(folder, piano=(50, 70), cello=(36, 55), secs=1.0):
    """Sine notes with a decaying envelope; the onset sample sits 1 ms into the file, the rest before it is 0."""
    folder = Path(folder)
    notes = []
    for inst, (lo, hi), vels in (("piano", piano, (40, 84)), ("cello", cello, (52, 72))):
        (folder / inst).mkdir(parents=True, exist_ok=True)
        for m in range(lo, hi + 1):
            for v in vels:
                n = int(secs * BSR)
                t = np.arange(n) / BSR
                y = np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t) * np.exp(-t / 0.6) * (v / 127)
                y = np.concatenate([np.zeros(int(0.001 * BSR)), y])[:n] * 0.5
                rel = f"{inst}/{inst}_{m:03d}_v{v:03d}.flac"
                sf.write(str(folder / rel), y.astype(np.float32), BSR, subtype="PCM_16", format="FLAC")
                notes.append({"instrument": inst, "midi": m, "velocity": v, "file": rel, "seconds": secs,
                              "onset_sample_in_file_ms": 1.0})
    meta = {"schema": 1, "sr": BSR, "channels": 1, "soundfont": "synthetic test bank",
            "instruments": {"piano": {"velocities": [40, 84], "end_fade_s": 0.12},
                            "cello": {"velocities": [52, 72], "cc11": 100, "end_fade_s": 0.3}},
            "dynamics": {"curves": CURVES}, "notes": notes}
    (folder / "notebank.json").write_text(json.dumps(meta))
    return folder


def take(pitches, start=0.0, step=0.5, dur=0.4, gaps=None):
    out, t = [], start
    for i, m in enumerate(pitches):
        out.append({"midi": m, "on_ms": int(round(t * 1000)), "off_ms": int(round((t + dur) * 1000))})
        t += step + (gaps or {}).get(i, 0.0)
    return out


C_TUNE = [60, 62, 64, 65, 67, 65, 64, 62, 60, 64, 67, 72, 71, 67, 62, 60]


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.bank = make_bank(Path(cls.tmp.name) / "bank")
        cls.n = 0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def render(self, notes, **kw):
        type(self).n += 1
        out = Path(self.tmp.name) / f"rec{self.n}"
        e = vr.render_recorded(notes, out_dir=out, bank_dir=self.bank, **kw)
        return e, out

    def check_sane(self, e, out):
        """Bundle shape, same length, no clipping, loudness relation; returns (melody, backing)."""
        b, err, warn = product_bundle.validate(out)
        self.assertEqual(err, [], err)
        self.assertEqual(b["songs"][0]["id"], "recorded")
        tb = e["timebases"][0]
        self.assertEqual(tb["id"], "orig")
        self.assertEqual([v["id"] for v in tb["vocals"]], ["orig"])
        self.assertEqual(tb["vocals"][0]["kind"], "synth")
        self.assertEqual([a["id"] for a in tb["accompaniments"]], ["piano_cello"])
        self.assertTrue(tb["accompaniments"][0]["aligned"])
        mel, sr1 = sf.read(str(out / tb["vocals"][0]["file"]), dtype="float64")
        acc, sr2 = sf.read(str(out / tb["accompaniments"][0]["file"]), dtype="float64")
        self.assertEqual(acc.ndim, 2)                              # stereo like the bundle's backings
        self.assertTrue(np.array_equal(acc[:, 0], acc[:, 1]))
        acc = acc[:, 0]
        self.assertEqual((sr1, sr2), (BSR, BSR))                  # the bank's rate
        self.assertEqual(len(mel), tb["frames"])
        self.assertEqual(len(acc), tb["frames"])
        self.assertEqual(e["sr"], BSR)
        peak = float(np.max(np.abs(mel + acc)))
        self.assertLessEqual(20 * math.log10(peak), -0.9)          # the sum stays below -1 dBFS (16-bit rounding)
        self.assertGreater(float(np.max(np.abs(acc))), 1e-3)       # there is a backing
        lm, la = vr.lufs(mel, BSR), vr.lufs(acc, BSR)
        self.assertAlmostEqual(la - lm, vr.BACKING_OFFSET_LU, delta=0.6)
        for k in ("key", "bpm", "chords", "note", "sr"):
            self.assertIn(k, e)
        self.assertTrue(all(isinstance(c, str) for c in e["chords"]))
        text = json.dumps(e).lower()
        for word in ("synth", "single-note samples", "not a recording", "melody alone"):
            self.assertIn(word, text)
        return mel, acc


class TestRender(Base):
    def test_normal_take(self):
        notes = take(C_TUNE, start=0.2)
        t0 = time.perf_counter()
        e, out = self.render(notes)
        dt = time.perf_counter() - t0
        mel, acc = self.check_sane(e, out)
        self.assertEqual(e["key"], "C major")
        self.assertAlmostEqual(e["bpm"], 120.0, delta=1.0)
        # every piano / cello event sits on the beat grid (eighths for the right hand), within the jitter
        an = e["analysis"]
        bt = np.array(an["beats"] + [an["beat_end"]])
        half = np.sort(np.concatenate([bt, (bt[:-1] + bt[1:]) / 2]))
        ev = json.loads((out / "song.json").read_text())["events"]
        self.assertTrue(ev)
        for x in ev:
            d = float(np.min(np.abs(half - x["t"]))) if x["inst"] == "piano" else float(np.min(np.abs(bt - x["t"])))
            lim = 0.016 if x["inst"] == "piano" else 0.036                  # cello enters 20 ms after the beat
            self.assertLessEqual(d, lim, x)
        # the backing starts at the first beat: nothing before it, sound within a few ms after
        sr = e["sr"]
        first = int((bt[0] - 0.02) * sr)
        self.assertLess(float(np.max(np.abs(acc[:max(first, 1)]))), 1e-4)
        self.assertGreater(float(np.max(np.abs(acc[int(bt[0] * sr):int((bt[0] + 0.05) * sr)]))), 1e-3)
        # the melody's first note starts where the take's first note starts (after the leading-rest cut)
        on = int(an["melody"][0]["t"] * sr)
        self.assertLess(float(np.max(np.abs(mel[:max(on - 2, 1)]))), 1e-4)
        self.assertGreater(float(np.max(np.abs(mel[on:on + int(0.02 * sr)]))), 1e-3)
        self.assertLess(dt, 5.0)
        # files under out_dir only, chords from the HMM recorded with the third guard
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["DONE", "bundle.json", "orig", "song.json"])
        for c in an["chords"]:
            self.assertIn(c["third"], ("major", "minor", "open", "dim"))
            if c["third"] in ("major", "minor"):
                ev3 = c["third_evidence"]
                s3 = ev3["melody_s_maj3"] if c["third"] == "major" else ev3["melody_s_min3"]
                self.assertGreaterEqual(s3, vr.VOCAL_MIN_S)
            pcs = set(c["pcs"])
            if c["third"] == "open":
                self.assertEqual(len(pcs), 2)
        piano_pcs = {}
        for x in ev:
            if x["inst"] == "piano" and x["role"] == "piano_rh":
                piano_pcs.setdefault(x["k"], set()).add(x["midi"] % 12)
        for c in an["chords"]:
            for k in range(c["k0"], c["k1"] + 1):
                self.assertTrue(piano_pcs.get(k, set()) <= set(c["pcs"]))

    def test_one_note(self):
        e, out = self.render([{"midi": 64, "on_ms": 500, "off_ms": 900}])
        self.check_sane(e, out)
        self.assertGreaterEqual(len(e["chords"]), 1)
        self.assertGreater(e["timebases"][0]["duration_s"], 2.0)

    def test_two_notes(self):
        e, out = self.render([{"midi": 67, "on_ms": 0, "off_ms": 300}, {"midi": 72, "on_ms": 400, "off_ms": 1200}])
        self.check_sane(e, out)

    def test_long_rests(self):
        notes = take([60, 64, 67], start=0.0) + take([65, 64, 62, 60], start=9.0)
        e, out = self.render(notes)
        mel, acc = self.check_sane(e, out)
        sr = e["sr"]
        self.assertGreater(e["timebases"][0]["duration_s"], 10.0)
        # the melody is silent in the rest, the backing goes on (the chords carry the rest)
        a, b = int(3.0 * sr), int(8.0 * sr)
        self.assertLess(float(np.max(np.abs(mel[a:b]))), 1e-3)
        self.assertGreater(float(np.sqrt(np.mean(acc[a:b] ** 2))), 1e-4)

    def test_starts_on_a_rest(self):
        e, out = self.render(take(C_TUNE[:8], start=3.5))
        mel, acc = self.check_sane(e, out)
        self.assertAlmostEqual(e["render"]["leading_rest_cut_s"], 3.5 - vr.LEAD_S, delta=1e-3)
        self.assertAlmostEqual(e["analysis"]["melody"][0]["t"], vr.LEAD_S, delta=1e-3)
        sr = e["sr"]
        self.assertGreater(float(np.max(np.abs(mel[int(vr.LEAD_S * sr):int((vr.LEAD_S + 0.05) * sr)]))), 1e-3)

    def test_seconds_input_and_bad_notes(self):
        notes = [{"midi": 60, "on": 0.0, "off": 0.5}, {"midi": 64, "on": 0.5, "off": 0.4},   # off < on: dropped
                 {"midi": 200, "on": 1.0, "off": 1.5}, {"midi": 67, "on": 1.0, "off": 1.5}]
        e, out = self.render(notes)
        self.check_sane(e, out)
        self.assertEqual(len(e["analysis"]["melody"]), 2)
        with self.assertRaises(ValueError):
            self.render([])

    def test_never_overwrites(self):
        e, out = self.render(take([60, 62, 64]))
        before = (out / "orig" / "vocal_orig.flac").stat().st_mtime_ns
        with self.assertRaises(FileExistsError):
            vr.render_recorded(take([67, 65]), out_dir=out, bank_dir=self.bank)
        self.assertEqual((out / "orig" / "vocal_orig.flac").stat().st_mtime_ns, before)

    def test_transposition_fallback(self):
        # bank piano 50..70 only: the left hand (38..50) and a high melody push notes outside it
        e, out = self.render(take([84, 86, 88, 89, 91, 89, 88, 86], start=0.0))
        self.check_sane(e, out)
        ev = json.loads((out / "song.json").read_text())["events"]
        outside = [x for x in ev if x["inst"] == "piano" and not 50 <= x["midi"] <= 70]
        self.assertTrue(outside)
        self.assertEqual(e["render"]["transposed_from_nearest_bank_pitch"], len(outside))
        bank = vr.Bank(self.bank)
        for x in ev:                                             # every scheduled note gets audio
            y, on_s, g = bank.note(x["inst"], x["midi"], x["vel"])
            self.assertGreater(len(y), 0)
            self.assertGreater(g, 0)

    def test_scheduling_puts_the_onset_on_time(self):
        bank = vr.Bank(self.bank)
        ev = [{"inst": "piano", "role": "piano_rh", "midi": 60, "t": 0.5, "end": 0.9, "vel": 84, "k": 0,
               "release": None}]
        y, _ = vr.synth_backing(ev, bank, int(1.5 * BSR))
        first = int(np.flatnonzero(np.abs(y) > 1e-6)[0])
        self.assertLessEqual(abs(first - int(0.5 * BSR)), 1)
        # velocity: a quieter note is scaled by the bank's curve from the nearest layer
        y40, _ = vr.synth_backing([dict(ev[0], vel=40)], bank, int(1.5 * BSR))     # layer 40 as it is
        y2, _ = vr.synth_backing([dict(ev[0], vel=60)], bank, int(1.5 * BSR))      # nearest layer 40, scaled
        want = 10 ** ((bank.level_db("piano", 60) - bank.level_db("piano", 40)) / 20)
        self.assertAlmostEqual(float(np.max(np.abs(y2)) / np.max(np.abs(y40))), want, delta=0.01)
        # pedal lift: the note is damped at its release time
        y3, _ = vr.synth_backing([dict(ev[0], release=0.8)], bank, int(1.5 * BSR))
        self.assertLess(float(np.max(np.abs(y3[int(0.95 * BSR):]))), 1e-6)

    def test_reverb_option(self):
        bank = make_bank(Path(self.tmp.name) / "bank_ir", piano=(48, 72))
        ir = np.zeros((BSR // 2, 2), np.float32)
        ir[0] = 0.5
        ir[200:] = (0.02 * np.random.default_rng(0).standard_normal((BSR // 2 - 200, 2))).astype(np.float32)
        sf.write(str(bank / "ir.flac"), ir, BSR, subtype="PCM_16", format="FLAC")
        meta = json.loads((bank / "notebank.json").read_text())
        meta["after_fluidsynth_in_piano_cello"] = {"reverb": {"impulse_response": "ir.flac (stereo)",
                                                              "ir_scale_to_unity": 0.5}}
        (bank / "notebank.json").write_text(json.dumps(meta))
        out = Path(self.tmp.name) / "rec_rv"
        e = vr.render_recorded(take(C_TUNE[:6]), out_dir=out, bank_dir=bank, reverb=True)
        self.assertTrue(e["render"]["reverb"]["reverb"])
        self.check_sane(e, out)
        e2, out2 = self.render(take(C_TUNE[:6]))
        self.assertFalse(e2["render"]["reverb"]["reverb"])       # off unless asked


class TestRealBank(unittest.TestCase):
    def test_real_bank_index_and_20s_take(self):
        nb = vr.find_bank()
        if nb is None:
            print("SKIPPED: no notebank in songs/bundle/*/")
            return
        bank = vr.Bank(nb)
        self.assertEqual(bank.sr, 44100)
        for inst, lo, hi in (("piano", 38, 82), ("cello", 36, 55)):          # what the arranger can emit
            ps = set(bank.pitches(inst))
            self.assertTrue(set(range(lo, hi + 1)) <= ps, f"{inst} bank misses {set(range(lo, hi + 1)) - ps}")
            for m in (lo, hi):
                for v in bank.index[inst][m]:
                    self.assertTrue((nb / bank.index[inst][m][v]["file"]).is_file())
        y, on_s, g = bank.note("piano", 60, 60)
        self.assertAlmostEqual(len(y) / bank.sr, 3.0, delta=0.01)
        self.assertAlmostEqual(on_s, 0.001, delta=1e-6)
        mel = [62, 62, 69, 69, 64, 65, 64, 62, 69, 72, 74, 72, 69, 71, 67, 69, 62, 62, 69, 69, 64, 65, 64, 62,
               69, 67, 65, 64, 62, 62]
        notes, t = [], 0.6
        for i, m in enumerate(mel):
            d = 0.6 if i % 4 != 3 else 0.9
            notes.append({"midi": m, "on_ms": int(t * 1000), "off_ms": int((t + 0.9 * d) * 1000)})
            t += d
        with tempfile.TemporaryDirectory() as d:
            t0 = time.perf_counter()
            e = vr.render_recorded(notes, out_dir=Path(d) / "rec", bank_dir=nb)
            dt = time.perf_counter() - t0
            b, err, _ = product_bundle.validate(Path(d) / "rec")
            self.assertEqual(err, [])
            print(f"\n  real bank: 20 s take ({t:.1f} s of notes, {len(notes)} notes) rendered in {dt:.2f} s, "
                  f"{e['render']['events']} events, key {e['key']}, {e['bpm']} bpm, chords {' '.join(e['chords'])}, "
                  f"melody {e['render']['melody_lufs']} LUFS, piano_cello {e['render']['piano_cello_lufs']} LUFS, "
                  f"sum peak {e['render']['sum_peak_dbfs']} dBFS")
            self.assertLess(dt, 5.0)
            self.assertEqual(e["render"]["transposed_from_nearest_bank_pitch"], 0)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=1, exit=True)
