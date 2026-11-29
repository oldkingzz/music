"""Make library songs for /verify from POP909 MIDI transcriptions (instrumental: no singing).

    $PY tools/make_midi_song.py --list 明月            search the index by name or artist (prints id, name, artist,
                                                       whether it is already in songs/library/)
    $PY tools/make_midi_song.py 501                    render one song -> songs/library/pop909_501/
    $PY tools/make_midi_song.py 501 12 330             batch: one after the other; a song already there is skipped
    options: --no-night (orig timebase only), --excerpt 58.2 144.5 (seconds in the source; default: chosen),
             --id NAME (another folder name, e.g. to keep a second excerpt), --pop909 DIR, --songs DIR

Each song is about 16 MB (orig + night, four stems each, FLAC 44.1 kHz) and takes a few seconds. Nothing is ever
overwritten or deleted; the folder gets DONE last. See host/duet_host/verify_render.py (render_midi_song).
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "host"))

from duet_host import verify_render as vr  # noqa: E402

POP909 = ROOT.parent / "duet_v0" / "data" / "external" / "pop909" / "POP909"
MIN_FREE_GB = 1.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="POP909 song ids (e.g. 501)")
    ap.add_argument("--list", metavar="TEXT", help="search the index by name or artist")
    ap.add_argument("--pop909", default=str(POP909))
    ap.add_argument("--songs", default=str(ROOT / "songs"))
    ap.add_argument("--no-night", action="store_true")
    ap.add_argument("--excerpt", nargs=2, type=float, metavar=("START_S", "END_S"))
    ap.add_argument("--id", dest="entry_id", help="folder / song id to use instead of pop909_<id> (one song only)")
    a = ap.parse_args(argv)
    idx = vr.pop909_index(a.pop909)
    lib = Path(a.songs) / "library"
    if a.list is not None:
        q = a.list.strip().lower()
        hits = [r for r in idx if q in r["name"].lower() or q in r["artist"].lower() or q == r["song_id"]]
        for r in hits:
            have = (lib / f"pop909_{r['song_id']}" / "DONE").is_file()
            print(f"{r['song_id']}  {r['name']}  —  {r['artist']}" + ("   [in library]" if have else ""))
        print(f"{len(hits)} of {len(idx)} songs match {a.list!r}")
        return 0
    if not a.ids:
        ap.print_help()
        return 2
    if a.entry_id and len(a.ids) > 1:
        print("--id works with one song only")
        return 2
    bad = 0
    for sid in a.ids:
        free = shutil.disk_usage(str(Path(a.songs))).free / 1e9
        if free < MIN_FREE_GB:
            print(f"stopping: only {free:.1f} GB free on the songs disk")
            return 1
        eid = a.entry_id or f"pop909_{int(sid):03d}"
        out = lib / eid
        if out.exists() and any(out.iterdir()):
            print(f"{sid}: {out} already exists, skipped (never overwritten; --id NAME for another copy)")
            continue
        t0 = time.time()
        try:
            e = vr.render_midi_song(a.pop909, sid, out_dir=out, night=not a.no_night, index=idx, entry_id=eid,
                                    excerpt=a.excerpt, songs_dir=a.songs)
        except Exception as ex:                  # noqa: BLE001 - one bad song must not stop the batch
            print(f"{sid}: FAILED {type(ex).__name__}: {ex}")
            bad += 1
            continue
        s = e["analysis"]["hmm_vs_annotation"]
        pct = (lambda v: "?" if v is None else f"{100 * v:.1f} %")
        print(f"{sid} {e['title']} — {e['artist']}: {out}")
        print(f"   excerpt {e['excerpt_in_source'][0]:.1f}..{e['excerpt_in_source'][1]:.1f} s: "
              f"{e['analysis']['excerpt_choice']['how']}")
        print(f"   {e['bpm']} bpm, key ours {s['key_ours']} / annotation {s['key_annotation']} "
              f"(same {s['key_same']}, same signature {s['key_same_signature']})")
        print(f"   HMM vs annotation over {s['beats_scored']} beats: same root {pct(s['same_root'])}, "
              f"same root and quality {pct(s['same_root_and_quality'])} "
              f"(always-tonic baseline {pct(s['baseline_always_tonic_root'])}; annotated chords that are diatonic "
              f"triads {pct(s['annotation_diatonic_triad_share'])})")
        print(f"   {', '.join(t['id'] + ' ' + str(t['duration_s']) + ' s' for t in e['timebases'])}; "
              f"{e['render']['bytes'] / 1e6:.1f} MB; {time.time() - t0:.1f} s")
        print("   " + json.dumps({t["id"]: t["loudness"] for t in e["timebases"]}))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
