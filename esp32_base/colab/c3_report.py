"""Write R/status/night/c3_report.md from R/library/index.json and the stage files (numbers first). Prints it too."""
import json
import os
import time

R = "/content/drive/MyDrive/duet_colab_run"
L = f"{R}/library"
idx = json.load(open(f"{L}/index.json"))
hb = json.load(open(f"{R}/status/night/c3.json"))


def du(p):
    return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(p) for f in fs) / 1e6


out = ["# C3 overnight report (duet3, CPU)", "",
       f"Written {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}. Driver heartbeat state: {hb.get('state')}, "
       f"failed items: {hb.get('failed')}.", ""]
built = {k: v for k, v in idx["songs"].items() if v.get("status") != "excluded"}
excl = {k: v for k, v in idx["songs"].items() if v.get("status") == "excluded"}
total = du(L)
out += [f"**Library: {len(built)} songs built, {len(excl)} excluded, {total:.0f} MB on Drive under R/library/.**", "",
        "Where to click: Google Drive > duet_colab_run > library > <song> > preview > *.m4a (AAC 128 kbit/s). "
        "01 = original voice + original backing (or + piano when unaccompanied), 02/03 = converted voice A/B + piano "
        "(or + original backing when no piano), 04 = night version, voice A + piano, 10 = full length.", "",
        "| song | origin / lang | key | bpm | tuning st | drift c | root agree | root+quality | thirds clear / unclear | piano | voices | size MB | previews |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for sid, e in built.items():
    g = (e.get("c3_gates") or {}).get("numbers") or {}
    ag = g.get("agreement") or {}
    te = g.get("third_evidence") or {}
    root = g.get("same_root", ag.get("same_root"))
    rq = g.get("same_root_and_quality", ag.get("same_root_and_quality"))
    clear = (g.get("third_clear_major", te.get("clear_major", 0)) or 0) + (g.get("third_clear_minor", te.get("clear_minor", 0)) or 0)
    unclear = g.get("third_unclear_share")
    if unclear is None and te:
        unclear = round((te.get("unclear", 0) + te.get("conflict_chroma_vs_vocal", 0)) / max(1, te.get("chords", 1)), 2)
    dr = g.get("drift_cents", (g.get("tuning_drift") or {}).get("drift_cents"))
    voices = sorted({v for tb in (e.get("timebases") or {}).values() for v in tb.get("vocals", [])} - {"orig"})
    out.append(f"| {e.get('title')} ({sid}) | {e.get('origin')} / {e.get('language') or '-'} | {e.get('key')} | {e.get('bpm')} | "
               f"{g.get('tuning_semitones')} | {dr} | {root} | {rq} | {clear} / {unclear} | {'yes' if e.get('piano_shipped') else 'NO'} | "
               f"{', '.join(voices) or 'original only'} | {e.get('size_mb')} | {len(e.get('previews', []))}"
               f"{' + full' if e.get('full') else ''} |")
out.append("")
for sid, e in built.items():
    if e.get("full"):
        f = e["full"]
        out.append(f"- full length {sid}: {f.get('duration_s')} s, key {f.get('key')}, {f.get('bpm')} bpm, tuning {f.get('tuning_semitones')}, "
                   f"drift {f.get('drift_cents')} c, root agree {f.get('same_root')}, piano {f.get('piano_shipped')}, "
                   f"voices {f.get('vocals')}, {f.get('size_mb')} MB")
    if e.get("borderline"):
        out.append(f"- {sid} is BORDERLINE (screen numbers in index.json), not in the first-choice list")
    for n in (e.get("c3_gates") or {}).get("notes") or []:
        out.append(f"- {sid}: {n}")
    c2 = e.get("c2") or {}
    if c2.get("original_voice_only"):
        rv = c2.get("rejected_voices") or []
        why = "; ".join(f"{v.get('voice_id')}: {', '.join(v.get('gate_failures') or [])}" for v in rv if isinstance(v, dict))
        out.append(f"- {sid}: C2 rejected every converted voice ({why or len(rv)}), original voice only")
out.append("")
if excl:
    out.append("Excluded:")
    for sid, e in excl.items():
        out.append(f"- {sid}: {e.get('why')}")
    out.append("")
out += ["Nobody has listened to any library song, preview, piano render or full-length version. Every number above is "
        "measured by the pipeline (method in each bundle.json / analysis), not by ear.",
        "export_for_mac stays at revision 23 (r19 songs + mason + woodward), no build after the overnight stop.", ""]
txt = "\n".join(out)
open(f"{R}/status/night/c3_report.md", "w").write(txt)
print(txt)
