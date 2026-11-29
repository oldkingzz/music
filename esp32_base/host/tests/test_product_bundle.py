"""Tests of the product bundle loader (product_bundle) and tools/sync_bundle.py. Plain unittest, no network.

    cd host && $PY tests/test_product_bundle.py            (prints OK)

Everything is written to a temporary folder: small synthetic bundles (8 kHz, 1 s) made by make_bundle() below
(also used by test_product_api.py). The real songs/bundle_local/ is only read (validated), never written.
"""
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
ROOT = HOST.parent
sys.path.insert(0, str(HOST))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from duet_host import product_bundle  # noqa: E402

SR = 8000
N = 8000


def _write(path, y):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y.astype(np.float32), SR, subtype="PCM_16", format=path.suffix[1:].upper())


def make_bundle(folder, revision=1, frames=N, night=True, done=True, source="colab"):
    """A small valid bundle: song test_song, timebases orig (+ night), vocals orig + voice_a, backings orig,
    piano_cello and an unaligned ambient_musicgen, rain layer (shorter: tiled by the mixer), analysis."""
    folder = Path(folder)
    t = np.arange(frames) / SR
    a = "audio/test_song/orig"
    v1 = 0.3 * np.sin(2 * np.pi * 440 * t)
    _write(folder / a / "vocal_orig.flac", v1)
    _write(folder / a / "vocal_voice_a.flac", 0.3 * np.sin(2 * np.pi * 330 * t))
    st = np.stack([0.3 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1)
    _write(folder / a / "acc_orig.flac", st)
    _write(folder / a / "acc_piano_cello.flac", st * 0.5)
    _write(folder / a / "acc_ambient_musicgen.flac", np.zeros((frames // 2, 2)))
    _write(folder / a / "layer_rain.flac", np.full((frames // 3, 2), 0.05))
    tbs = [{
        "id": "orig", "label_zh": "原速原调", "label_en": "Original", "tempo_ratio": 1.0, "semitones": 0,
        "frames": frames, "duration_s": frames / SR, "gain_db": 0.0,
        "vocals": [{"id": "orig", "kind": "original", "label_zh": "原唱", "label_en": "Original singer",
                    "file": f"{a}/vocal_orig.flac"},
                   {"id": "voice_a", "kind": "converted", "label_zh": "A", "label_en": "A", "file": f"{a}/vocal_voice_a.flac",
                    "model": "seed-vc", "ref": "voice_a", "octave_shift": 12, "metrics": {}}],
        "accompaniments": [{"id": "orig", "kind": "original", "aligned": True, "label_zh": "原", "label_en": "o",
                            "file": f"{a}/acc_orig.flac"},
                           {"id": "piano_cello", "kind": "rendered", "aligned": True, "label_zh": "琴", "label_en": "p",
                            "file": f"{a}/acc_piano_cello.flac"},
                           {"id": "ambient_musicgen", "kind": "generated", "aligned": False, "duration_s": 0.5,
                            "label_zh": "氛", "label_en": "amb", "file": f"{a}/acc_ambient_musicgen.flac"}],
        "layers": [{"id": "rain", "label_zh": "雨", "label_en": "Rain", "file": f"{a}/layer_rain.flac", "loop": True}],
    }]
    if night:
        n2 = int(frames / 0.88)
        b = "audio/test_song/night"
        t2 = np.arange(n2) / SR
        _write(folder / b / "vocal_orig.flac", 0.3 * np.sin(2 * np.pi * 392 * t2))
        _write(folder / b / "acc_piano_cello.flac", np.stack([0.2 * np.sin(2 * np.pi * 196 * t2)] * 2, axis=1))
        tbs.append({"id": "night", "label_zh": "深夜", "label_en": "Night", "tempo_ratio": 0.88, "semitones": -2,
                    "frames": n2, "duration_s": n2 / SR, "gain_db": 0.0,
                    "vocals": [{"id": "orig", "kind": "original", "label_zh": "原唱", "label_en": "o",
                                "file": f"{b}/vocal_orig.flac"}],
                    "accompaniments": [{"id": "piano_cello", "kind": "rendered", "aligned": True, "label_zh": "琴",
                                        "label_en": "p", "file": f"{b}/acc_piano_cello.flac"}]})
    bundle = {"schema": 1, "revision": revision, "created": "2026-11-28T18:00:00-05:00", "source": source, "sr": SR,
              "songs": [{"id": "test_song", "title": "Test", "title_ascii": "Test song", "artist": "nobody",
                         "origin": "cc", "license": "CC BY 4.0", "license_url": "", "source_url": "", "attribution": "",
                         "bpm": 120.0, "key": "A major", "timebases": tbs,
                         "analysis": {"beats": [0, 0.5], "melody": [{"t": i * 0.2, "dur": 0.2, "midi": 69 + i}
                                                                    for i in range(5)], "chorus": [0.2, 0.8]}}],
              "refs": [], "models": [{"id": "demucs", "name": "htdemucs_ft"}], "notes_zh": [], "notes_en": []}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "bundle.json").write_text(json.dumps(bundle), encoding="utf-8")
    if done:
        (folder / "DONE").write_text("ok\n")
    return bundle


def make_tar(folder, tar_path, extra=None):
    """Pack folder as export_for_mac/... ; extra(tf) may add hostile members."""
    with tarfile.open(tar_path, "w") as tf:
        tf.add(str(folder), arcname="export_for_mac")
        if extra:
            extra(tf)


class TestBundle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_valid_and_public_view(self):
        make_bundle(self.d / "b")
        b, errs, warns = product_bundle.validate(self.d / "b")
        self.assertEqual(errs, [])
        ld = product_bundle.Loaded(self.d / "b", "20261128_180000_r1", b, warns, "colab")
        pub = product_bundle.public_bundle(ld)
        s = pub["songs"][0]
        self.assertNotIn("analysis", s)
        self.assertTrue(s["has_analysis"])
        for tb in s["timebases"]:
            for key in product_bundle.FILE_LISTS:
                for it in tb.get(key, []):
                    self.assertNotIn("file", it)
                    self.assertTrue(it["url"].startswith("/product/audio/20261128_180000_r1/audio/"))
        self.assertIn("analysis", b["songs"][0])         # the loaded bundle itself is not modified

    def test_r_unaligned_extra_at_another_rate_is_a_warning_and_extra_fields_pass(self):
        """R: one generated backing at another sample rate must not throw away a whole new revision; unknown
        extra fields (in chords, items, timebases) are allowed."""
        bundle = make_bundle(self.d / "b")
        f = self.d / "b" / "audio/test_song/orig/acc_ambient_musicgen.flac"
        sf.write(str(f), np.zeros((16000, 2), dtype=np.float32), 32000, subtype="PCM_16", format="FLAC")
        bundle["songs"][0]["analysis"]["chords"] = [{"t": 0, "dur": 1, "name": "A", "z": 3, "p": 0.9, "k0": 0}]
        bundle["songs"][0]["timebases"][0]["checks"] = {"frames_equal": True}
        (self.d / "b" / "bundle.json").write_text(json.dumps(bundle))
        b, errs, warns = product_bundle.validate(self.d / "b")
        self.assertEqual(errs, [])
        self.assertTrue(any("32000" in w for w in warns), warns)

    def test_r_cover_timebase_without_orig_vocal(self):
        """R: a third timebase whose vocals hold ONLY a converted voice (no 'orig') and one backing: valid, suggested
        recipes stay inside it, the server mix and the device frame work with it."""
        import datetime as dt
        from duet_host import product_audio, product_context, product_device
        bundle = make_bundle(self.d / "b")
        f = self.d / "b" / "audio/test_song/cover_b"
        t = np.arange(N) / SR
        _write(f / "vocal_voice_b.flac", 0.3 * np.sin(2 * np.pi * 294 * t))
        _write(f / "acc_piano_cello.flac", np.stack([0.2 * np.sin(2 * np.pi * 147 * t)] * 2, axis=1))
        song = bundle["songs"][0]
        song["timebases"].append({"id": "cover_b", "label_zh": "B 调翻唱", "label_en": "Cover in B's key", "tempo_ratio": 1.0,
                                  "semitones": -5, "frames": N, "duration_s": N / SR,
                                  "vocals": [{"id": "voice_b", "kind": "converted", "label_zh": "B", "label_en": "B",
                                              "file": "audio/test_song/cover_b/vocal_voice_b.flac"}],
                                  "accompaniments": [{"id": "piano_cello", "kind": "rendered", "aligned": True,
                                                      "label_zh": "琴", "label_en": "p",
                                                      "file": "audio/test_song/cover_b/acc_piano_cello.flac"}]})
        (self.d / "b" / "bundle.json").write_text(json.dumps(bundle))
        b, errs, warns = product_bundle.validate(self.d / "b")
        self.assertEqual(errs, [])
        s = b["songs"][0]
        self.assertTrue(product_context.recipe_exists(s, {"timebase": "cover_b", "vocal": "voice_b", "accompaniment": "piano_cello"}))
        self.assertFalse(product_context.recipe_exists(s, {"timebase": "cover_b", "vocal": "orig", "accompaniment": "piano_cello"}))
        # feedback that prefers the cover: the learned suggestion must use a vocal and backing that exist there
        ctx = {"time_band": "day", "is_dark": False, "weather": {"ok": True, "raining": False, "snowing": False}}
        key = list(product_context.context_key(ctx))
        fb = [{"song": "test_song", "ctx_key": key, "verdict": "good",
               "recipe": {"timebase": "cover_b", "vocal": "voice_b", "accompaniment": "piano_cello", "rain": False}}] * 5
        sg = product_context.suggest(s, ctx, fb)
        self.assertTrue(product_context.recipe_exists(s, sg), sg)
        sg2 = product_context.suggest(s, ctx, fb, avoid=sg)
        self.assertTrue(product_context.recipe_exists(s, sg2), sg2)
        ld = product_bundle.Loaded(self.d / "b", "20261128_180000_r1", b, warns, "colab")
        kind, data = product_audio.mix(self.d / "songs", ld, "test_song", "cover_b", "voice_b", "piano_cello", False)
        self.assertEqual(kind, "path")
        info = sf.info(str(data))
        self.assertEqual(info.frames, N)
        with self.assertRaises(product_audio.NotFound):
            product_audio.mix(self.d / "songs", ld, "test_song", "cover_b", "orig", "piano_cello", False)
        fr = product_device.frame(s, {"timebase": "cover_b", "vocal": "voice_b", "accompaniment": "piano_cello"},
                                  dt.datetime(2026, 11, 28, 13, 0), "clear", 9, {"kind": "playing"})
        self.assertEqual(fr["oled"][1], "voice_b/piano_ce cove")
        self.assertTrue(all(len(x) <= 21 and x.isascii() for x in fr["oled"]))

    def test_invalid_cases(self):
        def broken(mut, needle):
            f = self.d / f"x{len(list(self.d.iterdir()))}"
            bj = make_bundle(f)
            mut(bj, f)
            (f / "bundle.json").write_text(json.dumps(bj))
            b, errs, _ = product_bundle.validate(f)
            self.assertIsNone(b)
            self.assertTrue(any(needle in e for e in errs), (needle, errs))

        tb = lambda bj: bj["songs"][0]["timebases"][0]  # noqa: E731
        broken(lambda bj, f: (f / "DONE").rename(f / "notdone"), "DONE")
        broken(lambda bj, f: bj.update(schema=2), "schema")
        broken(lambda bj, f: bj["songs"][0].update(id="Bad-Id"), "does not match")
        broken(lambda bj, f: bj["songs"][0]["timebases"].reverse(), "first timebase")
        broken(lambda bj, f: tb(bj)["vocals"].reverse(), "first vocal")
        broken(lambda bj, f: tb(bj).update(accompaniments=[]), "accompaniments")
        broken(lambda bj, f: tb(bj).update(frames=N + 1), "frames")
        broken(lambda bj, f: tb(bj)["vocals"][1].update(file="/etc/passwd"), "safe relative path")
        broken(lambda bj, f: tb(bj)["vocals"][1].update(file="audio/../bundle.json"), "safe relative path")
        broken(lambda bj, f: tb(bj)["vocals"][1].update(file="audio/test_song/orig/missing.flac"), "missing")

        def link(bj, f):
            os.symlink(f / "audio/test_song/orig/vocal_orig.flac", f / "audio/test_song/orig/link.flac")
            tb(bj)["vocals"][1]["file"] = "audio/test_song/orig/link.flac"
        broken(link, "safe relative path")

    def test_missing_lists_are_allowed(self):
        bj = make_bundle(self.d / "b", night=False)
        t = bj["songs"][0]["timebases"][0]
        t["vocals"] = t["vocals"][:1]
        del t["layers"]
        del bj["refs"], bj["models"]
        del bj["songs"][0]["analysis"]
        (self.d / "b" / "bundle.json").write_text(json.dumps(bj))
        b, errs, _ = product_bundle.validate(self.d / "b")
        self.assertEqual(errs, [])

    def test_find_bundle_order(self):
        songs = self.d / "songs"
        self.assertIsNone(product_bundle.find_bundle(songs))
        make_bundle(songs / "bundle_local", revision=4, source="local-fallback")
        ld = product_bundle.find_bundle(songs)
        self.assertEqual((ld.kind, ld.token), ("local", "local_r4"))
        make_bundle(songs / "bundle" / "20261128_170000_r1")
        make_bundle(songs / "bundle" / "20261128_180000_r2")
        make_bundle(songs / "bundle" / "20261128_190000_r3", done=False)      # newest but not DONE: skipped
        (songs / "bundle" / "not_a_stamp").mkdir()
        ld = product_bundle.find_bundle(songs)
        self.assertEqual((ld.kind, ld.token), ("colab", "20261128_180000_r2"))
        probs = product_bundle.problems(songs)
        self.assertTrue(any("20261128_190000_r3" in p["folder"] for p in probs))

    def test_resolve_file_safety(self):
        songs = self.d / "songs"
        make_bundle(songs / "bundle" / "20261128_180000_r2")
        make_bundle(songs / "bundle_local", revision=1)
        (songs / "secret.flac").write_bytes(b"x")
        ok = product_bundle.resolve_file(songs, "20261128_180000_r2", "audio/test_song/orig/vocal_orig.flac")
        self.assertTrue(ok and ok.is_file())
        self.assertTrue(product_bundle.resolve_file(songs, "local_r9", "audio/test_song/orig/vocal_orig.flac"))
        os.symlink(songs / "secret.flac", songs / "bundle_local" / "audio" / "ln.flac")
        for tok, rel in [("..", "secret.flac"), ("20261128_180000_r2", "../../secret.flac"),
                         ("20261128_180000_r2", "/etc/hosts"), ("bundle", "x.flac"), ("local_r1", "audio/ln.flac"),
                         ("local_r1", "bundle.json"), ("local_r1", "audio//test_song/orig/vocal_orig.flac"),
                         ("local_r1", "audio/./test_song/orig/vocal_orig.flac"), ("20261128_180000_r2/..", "x")]:
            self.assertIsNone(product_bundle.resolve_file(songs, tok, rel), (tok, rel))

    def test_real_local_bundle_is_valid(self):
        local = ROOT / "songs" / "bundle_local"
        if not local.is_dir():
            print("SKIPPED: songs/bundle_local not built (run tools/make_local_bundle.py)")
            return
        b, errs, _ = product_bundle.validate(local)
        self.assertEqual(errs, [])
        self.assertEqual(b["source"], "local-fallback")
        for tb in b["songs"][0]["timebases"]:
            for v in tb["vocals"]:
                self.assertEqual(v["kind"], "synth")             # no human voice, labelled
                self.assertIn("no human voice", v["label_en"])


class TestSync(unittest.TestCase):
    def setUp(self):
        import sync_bundle
        self.sync = sync_bundle
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.songs = self.d / "songs"
        make_bundle(self.d / "src" / "export_for_mac", revision=5)

    def tearDown(self):
        self.tmp.cleanup()

    def run_sync(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = self.sync.main(list(args) + ["--songs", str(self.songs)])
        return code, buf.getvalue()

    def test_tar_and_folder(self):
        make_tar(self.d / "src" / "export_for_mac", self.d / "e.tar")
        code, out = self.run_sync("--from", str(self.d / "e.tar"))
        self.assertEqual(code, 0, out)
        stamps = [p.name for p in product_bundle.bundle_folders(self.songs)]
        self.assertEqual(len(stamps), 1)
        self.assertTrue(stamps[0].endswith("_r5"), stamps)
        self.assertTrue(product_bundle.STAMP_RE.match(stamps[0]))
        self.assertIn("revision 5", out)
        ld = product_bundle.find_bundle(self.songs)
        self.assertEqual(ld.token, stamps[0])
        # same bundle again (from the folder this time): nothing new
        code, out = self.run_sync("--from", str(self.d / "src"))
        self.assertEqual(code, 0, out)
        self.assertIn("already have", out)
        self.assertEqual(len(product_bundle.bundle_folders(self.songs)), 1)
        # a new revision: a new folder, the old one untouched
        make_bundle(self.d / "src2", revision=6)
        code, out = self.run_sync("--from", str(self.d / "src2"))
        self.assertEqual(code, 0, out)
        self.assertEqual(len(product_bundle.bundle_folders(self.songs)), 2)
        self.assertTrue(product_bundle.find_bundle(self.songs).token.endswith("_r6"))

    def test_hostile_tars_refused(self):
        def member(name, data=b"x", kind=tarfile.REGTYPE, link=""):
            def add(tf):
                ti = tarfile.TarInfo(name)
                ti.type = kind
                ti.linkname = link
                ti.size = len(data) if kind == tarfile.REGTYPE else 0
                tf.addfile(ti, io.BytesIO(data) if kind == tarfile.REGTYPE else None)
            return add

        cases = {"abs": member("/tmp/evil.txt"), "dotdot": member("export_for_mac/../evil.txt"),
                 "outside": member("other/evil.txt"),
                 "symlink": member("export_for_mac/audio/l.flac", kind=tarfile.SYMTYPE, link="/etc/passwd"),
                 "hardlink": member("export_for_mac/audio/h.flac", kind=tarfile.LNKTYPE, link="export_for_mac/DONE"),
                 "fifo": member("export_for_mac/fifo", kind=tarfile.FIFOTYPE)}
        for name, extra in cases.items():
            tp = self.d / f"{name}.tar"
            make_tar(self.d / "src" / "export_for_mac", tp, extra)
            code, out = self.run_sync("--from", str(tp))
            self.assertEqual(code, 2, (name, out))
            self.assertIn("sync failed", out)
            self.assertFalse((self.d / "evil.txt").exists())
        self.assertEqual(product_bundle.bundle_folders(self.songs), [])
        inc = self.songs / "_incoming"
        self.assertEqual([p for p in inc.iterdir()] if inc.exists() else [], [])   # nothing was unpacked

    def test_invalid_bundle_not_installed(self):
        (self.d / "src" / "export_for_mac" / "DONE").rename(self.d / "src" / "export_for_mac" / "nope")
        code, out = self.run_sync("--from", str(self.d / "src"))
        self.assertEqual(code, 1, out)
        self.assertIn("INVALID", out)
        self.assertEqual(product_bundle.bundle_folders(self.songs), [])

    def test_folder_with_link_refused(self):
        os.symlink("/etc/hosts", self.d / "src" / "export_for_mac" / "hosts.flac")
        code, out = self.run_sync("--from", str(self.d / "src"))
        self.assertEqual(code, 2, out)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=1, exit=True)
