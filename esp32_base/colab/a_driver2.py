"""Agent A, second overnight driver on duet3 (replaces a_driver.py's render loop; one process, nice 19):

  1 guard    decide the third-evidence guard for the BiGRU's chords on the held-out songs, by melody clash measured
             on the RENDERED notes -> R/pop909/gru_guard.json
  2 backing  add the third aligned backing gru_piano_cello (+ preview 03_melody_gru_piano.m4a) to every library song:
             明月天涯 first, then held-out songs of the best-known artists, then other held-out, then the rest;
             interleaved with the remaining new renders of a_driver's queue (each new song gets all three backings)
  3 numbers  R/pop909/gru_metrics.json (per song and pooled over held-out songs), experiment.md "Listen for
             yourself", R/status/night/a_report.md
Heartbeats: a_gru_render.json (and a_pop909.json for the new renders). Resumable: a song whose song.json already has
gru_piano_cello in every timebase is skipped; index.json is replaced in one step after every song.
"""
import fcntl
import json
import os
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("A_CODE", HERE)
import numpy as np  # noqa: E402

import a_driver as D  # noqa: E402
import a_gru as G  # noqa: E402
import a_lib as L  # noqa: E402
from duet_host import product_bundle, verify_render as vr  # noqa: E402

OUT, LIB = D.OUT, D.LIB
OPTIONS = [("none", 0.0), ("always", 0.0)] + [("lowconf", t) for t in G.LOWCONF_THR]
GRU_PER_RENDER = 2
D.state["a_gru_render"] = {"state": "running", "done": 0, "queued": 0, "failed": 0, "note": "starting"}
D.state["a_train"] = {"state": "done", "done": 17, "queued": 0, "failed": 0, "note": "sequence model done and scored"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def song_excerpt(sid, s_full):
    tr = vr.midi_tracks(os.path.join(D.POP_ROOT, sid, f"{sid}.mid"))
    beats, down = vr.read_beats(os.path.join(D.POP_ROOT, sid, "beat_midi.txt"))
    t0, t1, _ = vr.choose_excerpt(tr["MELODY"]["notes"], beats, down)
    return G.excerpt(s_full, t0, t1, D.POP_ROOT)


def phase_guard(data, held, net, probs_of):
    path = os.path.join(OUT, "gru_guard.json")
    if os.path.isfile(path):
        return json.load(open(path))
    rows = []
    hs = sorted(x for x in held if x in data["songs"])
    for i, sid in enumerate(hs):
        s = data["songs"][sid]
        try:
            ex = song_excerpt(sid, s)
            pr = probs_of(sid)[ex["k0"]:ex["k0"] + ex["K"]]
            t_end = ex["bt"][-1] + vr.LIB_TAIL_S
            hev, _hs, _z, tension, _t = G.hmm_events(ex)
            row = {"sid": sid,
                   "hmm": G.rendered_metrics(ex["mel"], G.sounding(hev), ex["bt"], ex["ann"], t_end),
                   "dataset_piano": G.rendered_metrics(ex["mel"], G.piano_sounding(ex["pno"]), ex["bt"], ex["ann"],
                                                       t_end)}
            for g, thr in OPTIONS:
                ev, _segs, _st = G.gru_events(ex, pr, int(s["tonic_est"]), tension, g, thr)
                row[f"gru_{g}_{thr}"] = G.rendered_metrics(ex["mel"], G.sounding(ev), ex["bt"], ex["ann"], t_end)
            rows.append(row)
        except Exception as e:                       # noqa: BLE001
            log("guard: skip", sid, type(e).__name__, e)
        if i % 10 == 0:
            D.beat("a_gru_render", note=f"guard decision: song {i}/{len(hs)}")
    table = {k: G.pooled(rows, k) for k in ["hmm", "dataset_piano"] + [f"gru_{g}_{t}" for g, t in OPTIONS]}
    opts = [(table[f"gru_{g}_{t}"]["clash"], g, t) for g, t in OPTIONS]
    best = min(opts)
    simplest = table["gru_none_0.0"]["clash"]
    choice = ("none", 0.0) if simplest - best[0] <= 0.002 else (best[1], best[2])
    doc = {"what": "melody clash on the RENDERED notes (share of melody time while a sounding backing note is a "
                   "semitone from it) and bass on the annotated root, pooled over the held-out songs' excerpts",
           "options": {"none": "play the BiGRU's own quality", "always": "c3 rule: the third only where the melody "
                       "sings it, else root + fifth", "lowconf": "the c3 rule only where the BiGRU's mean "
                       "probability over the chord is below the threshold"},
           "table": table, "chosen": {"guard": choice[0], "threshold": choice[1],
                                      "why": "lowest pooled clash (the simplest option, 'none', wins ties within "
                                             "0.2 points)"},
           "songs": rows}
    L.atomic_json(path, doc)
    log("guard chosen", choice, {k: v["clash"] for k, v in table.items()})
    return doc


def order_entries(entries, held):
    key_art = D.PRIORITY + D.LIKE

    def rank(e):
        if e["pop909_id"] == "501":
            return (0, 0, 0)
        h = e["pop909_id"] in held
        a = next((i for i, x in enumerate(key_art) if x in (e.get("artist") or "")), None)
        if h and a is not None:
            return (1, a, 0)
        if h:
            return (2, 0, 0)
        return (3, 0 if a is not None else 1, a or 0)
    return sorted(entries, key=rank)


def has_gru(folder):
    try:
        e = json.load(open(os.path.join(folder, "song.json"), encoding="utf-8"))
        return all(any(a["id"] == G.GRU_ID for a in tb["accompaniments"]) for tb in e["timebases"]) and \
            os.path.isfile(os.path.join(folder, "preview", "03_melody_gru_piano.m4a"))
    except (OSError, ValueError, KeyError):
        return False


def write_metrics(entries, held):
    rows = [e for e in entries if e.get("gru_numbers")]
    hrows = [e["gru_numbers"] for e in rows if e["pop909_id"] in held]
    doc = {"what": G.__doc__.strip().split("\n")[0],
           "rendered_notes_held_out": {k: G.pooled(hrows, k) for k in ("hmm", "gru", "dataset_piano")} if hrows
           else None,
           "chord_root_agreement_held_out": {
               m: round(float(np.mean([r["chord_root_agreement"][m] for r in hrows
                                       if r["chord_root_agreement"][m] is not None])), 4)
               for m in ("hmm", "gru")} if hrows else None,
           "per_song": {e["id"]: dict(e["gru_numbers"], title=e["title"], artist=e["artist"],
                                      bigru_split=e["gru_split"]) for e in rows}}
    L.atomic_json(os.path.join(OUT, "gru_metrics.json"), doc)
    return doc


def listen_section(entries, held, metrics, guard):
    top = [e for e in order_entries(entries, held) if e.get("gru_numbers") and e["pop909_id"] in held][:10]
    lines = ["", "## Listen for yourself", "",
             "Open any song folder under `R/pop909/library/<id>/preview/` in Google Drive (it plays in the browser). "
             "Each holds three previews of the same excerpt, the same synth melody (the board-like voice) on top:",
             "", "- `01_melody_our_piano.m4a`: piano + cello on the SHIPPED HMM's chords (what the product does now)",
             "- `02_melody_dataset_piano.m4a`: the dataset's own human-made piano arrangement",
             "- `03_melody_gru_piano.m4a`: the same piano + cello arranger on the EXPERIMENTAL BiGRU's chords "
             "(not wired into the product)", "",
             "Ten well-known songs the BiGRU never trained on (held out), all three previews present:", ""]
    for e in top:
        n = e["gru_numbers"]
        lines.append(f"- {e['title']} — {e['artist']} (`{e['folder']}/preview/`): clash on the rendered notes "
                     f"HMM {D.pct(n['hmm']['clash'])}, BiGRU {D.pct(n['gru']['clash'])}, dataset piano "
                     f"{D.pct(n['dataset_piano']['clash'])}")
    rn = (metrics or {}).get("rendered_notes_held_out")
    if rn:
        lines += ["", f"Over the {rn['gru']['songs']} held-out library songs done so far (rendered notes): melody clash "
                  f"HMM {D.pct(rn['hmm']['clash'])}, BiGRU {D.pct(rn['gru']['clash'])}, dataset piano "
                  f"{D.pct(rn['dataset_piano']['clash'])}; bass on the annotated root HMM "
                  f"{D.pct(rn['hmm']['bass_root'])}, BiGRU {D.pct(rn['gru']['bass_root'])}, dataset piano "
                  f"{D.pct(rn['dataset_piano']['bass_root'])}."]
    lines += ["", f"Third guard for the BiGRU: {guard['chosen']['guard']}"
              + (f" (threshold {guard['chosen']['threshold']})" if guard['chosen']['guard'] == 'lowconf' else "")
              + " — " + guard["chosen"]["why"] + "; table in R/pop909/gru_guard.json.", "",
              "What to listen for: does the backing change chord where the tune turns (phrase ends, the chorus "
              "entry); does a minor or major colour feel right under the tune; are there moments where the piano "
              "rubs against the melody (a semitone apart); is 03 closer to 02 (a human's choices) than 01 is. "
              "Training songs flatter the BiGRU: each song's `bigru_split` in index.json says which part it was in."]
    return "\n".join(lines) + "\n"


def write_docs(entries, held, guard):
    metrics = write_metrics(entries, held)
    exp = json.load(open(os.path.join(OUT, "experiment.json")))
    exp["listen_rendered_notes"] = metrics.get("rendered_notes_held_out")
    exp["gru_guard"] = guard["chosen"]
    L.atomic_json(os.path.join(OUT, "experiment.json"), exp)
    D.write_experiment_md(exp)
    sec = listen_section(entries, held, metrics, guard)
    p = os.path.join(OUT, "experiment.md")
    txt = open(p).read() + sec
    open(p + ".tmp", "w").write(txt)
    os.replace(p + ".tmp", p)
    return metrics, sec


def main():
    lk = open(os.path.join(D.LOCAL, "driver.lock"), "w")      # the same lock as a_driver: never both at once
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another driver holds the lock: exiting")
        return
    threading.Thread(target=D.heart, daemon=True).start()
    D.beat("a_gru_render", note="loading songs and the BiGRU")
    index = vr.pop909_index(D.POP_ROOT)
    bench = D.bench_ids()
    data = D.load_all(index)
    split = json.load(open(os.path.join(OUT, "split.json")))
    held = set(split["held_out"])
    net = G.load_net(os.path.join(OUT, "models", "seq_bigru_best.pt"))
    bank = vr.Bank(D.BANK)
    cache = {}

    def probs_of(sid):
        if sid not in cache:
            cache[sid] = G.gru_probs(net, data["songs"][sid])
        return cache[sid]
    guard = phase_guard(data, held, net, probs_of)
    g, thr = guard["chosen"]["guard"], guard["chosen"]["threshold"]
    idx_path = os.path.join(OUT, "index.json")
    idx = json.load(open(idx_path))
    entries, failed = idx["songs"], dict(idx.get("skipped_or_failed", {}))
    have = {e["pop909_id"] for e in entries}
    todo = [e for e in order_entries(entries, held) if not e.get("gru_numbers")]
    queue = [sid for sid in D.render_queue(index, data, held) if sid not in have and sid not in data["skipped"]]
    gfail = 0

    def save():
        L.atomic_json(idx_path, {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "songs": entries,
                                 "skipped_or_failed": failed})

    def do_gru(e):
        nonlocal gfail
        sid = e["pop909_id"]
        folder = os.path.join(LIB, e["id"])
        lab = "held-out" if sid in held else "train"
        try:
            nums = G.add_gru_backing(folder, data["songs"][sid], probs_of(sid), D.POP_ROOT, bank, g, thr, lab,
                                     write_preview=True)
            _b, err, _w = product_bundle.validate(folder)
            if err:
                raise RuntimeError("validate: " + "; ".join(err)[:300])
            e["gru_numbers"] = nums
            e["gru_split"] = lab
            e["previews"]["03_melody_gru_piano"] = "preview/03_melody_gru_piano.m4a"
            e["gru_label"] = "EXPERIMENTAL BiGRU chords (not the shipped model)"
            save()
            log("gru", sid, e["title"], lab, nums["hmm"]["clash"], nums["gru"]["clash"])
        except Exception as ex:                      # noqa: BLE001
            gfail += 1
            e["gru_error"] = f"{type(ex).__name__}: {ex}"[:300]
            save()
            log("GRU FAILED", sid, traceback.format_exc()[-800:])
    n_done = sum(1 for e in entries if e.get("gru_numbers"))
    stop_renders = False
    k = 0
    while todo or (queue and not stop_renders):
        for _ in range(GRU_PER_RENDER):
            if todo:
                e = todo.pop(0)
                D.beat("a_gru_render", note=f"third backing for {e['pop909_id']}", done=n_done, queued=len(todo),
                       failed=gfail)
                do_gru(e)
                n_done += 1 if e.get("gru_numbers") else 0
                k += 1
                if k % 5 == 0:
                    write_docs(entries, held, guard)
        if queue and not stop_renders:
            if len(entries) >= D.MAX_RENDERS or D.drive_free_gb() < D.MIN_DRIVE_FREE_GB:
                stop_renders = True
                log("renders stopped: cap or Drive space", len(entries))
                continue
            sid = queue.pop(0)
            D.beat("a_pop909", state="running", note=f"rendering {sid}", done=len(entries), queued=len(queue))
            try:
                st, ent = D.render_one(sid, index, held, bench)
                if ent:
                    entries.append(ent)
                    save()
                    log("rendered", sid, ent["title"])
                    do_gru(ent)
                    n_done += 1 if ent.get("gru_numbers") else 0
            except Exception as ex:                  # noqa: BLE001
                failed[sid] = f"{type(ex).__name__}: {ex}"
                save()
                log("FAILED", sid, traceback.format_exc()[-600:])
            D.beat("a_pop909", done=len(entries), queued=len(queue), failed=len(failed))
    metrics, sec = write_docs(entries, held, guard)
    D.final_report(entries, failed)
    rp = os.path.join(D.STATUS, "a_report.md")
    txt = open(rp).read() + "\n## The experimental BiGRU, audible\n" + sec
    open(rp + ".tmp", "w").write(txt)
    os.replace(rp + ".tmp", rp)
    D.beat("a_pop909", state="done", note=f"{len(entries)} songs rendered", queued=0)
    D.beat("a_gru_render", state="done", note=f"{n_done} songs have the third backing", done=n_done, queued=0,
           failed=gfail)


if __name__ == "__main__":
    try:
        main()
    except Exception:                                # noqa: BLE001
        traceback.print_exc()
        D.beat("a_gru_render", state="error", note=traceback.format_exc().strip().split("\n")[-1][:80])
        raise
