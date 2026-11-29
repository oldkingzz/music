"""C3 poller (runs detached on duet3): picks up songs as stems / voices / MusicGen appear, runs the stages, rebuilds
the export bundle whenever an input changed.

  python3 /content/duet/c3/c3_run.py --R /content/drive/MyDrive/duet_colab_run --minutes 90
  python3 /content/duet/c3/c3_run.py --R ... --once        # one pass over every song + one export, then exit
Status: /content/duet/c3/status.json and R/status/c3.json; log: R/logs/c3_run.log (copied each pass).
"""
import argparse
import json
import os
import shutil
import sys
import time
import traceback

sys.path.insert(0, "/content/duet/c3")
import c3_lib as L  # noqa: E402
import c3_export as X  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--R", default="/content/drive/MyDrive/duet_colab_run")
ap.add_argument("--minutes", type=float, default=90.0)
ap.add_argument("--once", action="store_true")
ap.add_argument("--poll", type=float, default=30.0)
ap.add_argument("--no-night", action="store_true")
ap.add_argument("--b2", action="store_true", help="batch-2 mode: r19 songs frozen, slim batch-2 songs, build_bundle_b2")
a = ap.parse_args()
R = a.R
STATE = "/content/duet/c3/state.json" if R.startswith("/content/drive") else f"{R}/c3_state.json"
state = X._json(STATE, {}) or {}
state.setdefault("revision", 0)
state.setdefault("exported_sig", None)
state.setdefault("errors", {})
t_start = time.time()


def save_status(extra):
    st = {"time": L.now_iso(), "pid": os.getpid(), "R": R, "minutes_elapsed": round((time.time() - t_start) / 60, 1),
          **state, **extra}
    L.atomic_json(STATE, state)
    L.atomic_json("/content/duet/c3/status.json" if R.startswith("/content/drive") else f"{R}/c3_status.json", st)
    if R.startswith("/content/drive"):
        os.makedirs(f"{R}/status", exist_ok=True)
        L.atomic_json(f"{R}/status/c3.json", st)


def songs_with_stems():
    d = f"{R}/stems"
    if not os.path.isdir(d):
        return []
    man = X._json(f"{d}/manifest.json", {}) or {}
    order = {s["id"]: i for i, s in enumerate(man.get("songs", []))}
    listed = {x["id"] for x in man.get("songs", [])}
    ids = [s for s in os.listdir(d) if os.path.exists(f"{d}/{s}/DONE") and s in listed
           and not any(os.path.exists(f"{R}/{k}/{s}/REJECTED") for k in ("stems", "vocals_vc", "accompaniment"))]
    return sorted(ids, key=lambda s: (not s.startswith("user_"), order.get(s, 99), s))


def signature(ids):
    return json.dumps({s: X.song_inputs(R, s) for s in ids}, sort_keys=True)


def b2_sig():
    st = X.b2_state(R)
    return json.dumps({k: [v["status"], v.get("sig"), v.get("piano")] for k, v in st.items()
                       if v["status"] in ("complete", "excluded")}, sort_keys=True, default=str)


def next_task_b2(ids):
    ids = [s for s in ids if s not in X.FROZEN_IDS]
    have = {s: X.song_inputs(R, s) for s in ids}
    for s in ids:
        if not have[s]["piano_cello"] and state["errors"].get(f"acc:{s}", 0) < 2:
            return "acc", s
    night_task = None
    for s in ids:
        h = have[s]
        if not h["piano_cello"] or state["errors"].get(f"night:{s}", 0) >= 2:
            continue
        inc, piano, _, _ = X.gates(R, s)
        if inc and piano and (not h["night"] or sorted(h["voices"]) != sorted(h["night_voices"])):
            night_task = ("night", s)
            break
    if b2_sig() != state.get("exported_sig_b2"):
        return "export", None
    return night_task


def next_task(ids):
    """The single most urgent piece of work: (kind, sid) or None."""
    if a.b2:
        return next_task_b2(ids)
    have = {s: X.song_inputs(R, s) for s in ids}
    for s in ids:                                  # accompaniment first for every song (enables an export)
        if not have[s]["piano_cello"] and state["errors"].get(f"acc:{s}", 0) < 2:
            return "acc", s
    night_task = None
    if not a.no_night:
        for s in ids:
            h = have[s]
            if h["piano_cello"] and state["errors"].get(f"night:{s}", 0) < 2:
                if not h["night"] or sorted(h["voices"]) != sorted(h["night_voices"]):
                    night_task = ("night", s)
                    break
    if night_task is None:
        for s in ids:
            if have[s]["piano_cello"] and have[s].get("cover") == "pending" and state["errors"].get(f"cover:{s}", 0) < 2:
                night_task = ("cover", s)
                break
    want_export = ids and signature(ids) != state["exported_sig"] and any(h["piano_cello"] for h in have.values())
    # inputs change every minute while C2 works: an export younger than 150 s yields to pending night work
    recent = time.time() - state.get("last_export_ts", 0) < 150
    if want_export and not (recent and night_task):
        return "export", None
    return night_task


def complete(ids):
    if a.b2:
        return False                               # batch 2: runs until --minutes
    man = X._json(f"{R}/stems/manifest.json", {}) or {}
    want = [s["id"] for s in man.get("songs", [])]
    if len(want) < 2 or any(w not in ids for w in want):
        return False
    for s in ids:
        h = X.song_inputs(R, s)
        if h.get("cover") == "pending":
            return False
        if not (h["piano_cello"] and h["vc_done"] and h["musicgen"] != "pending" and h["night"]
                and sorted(h["voices"]) == sorted(h["night_voices"])):
            return False
    return state["exported_sig"] == signature(ids)


L.log("c3_run start", R)
while True:
    ids = songs_with_stems()
    try:
        task = next_task(ids)
    except Exception as e:  # noqa: BLE001
        task = None
        L.log("next_task failed", e)
    if task:
        kind, sid = task
        save_status({"doing": f"{kind}:{sid}", "songs": ids})
        t0 = time.time()
        try:
            if kind == "acc":
                an, met = L.accompaniment_stage(R, sid)
                L.log("acc", sid, "key", an["key"], "bpm", an["bpm"], json.dumps(an["chord_agreement_with_baseline"]))
            elif kind == "night":
                m = L.night_stage(R, sid)
                L.log("night", sid, m["voices"], m["seconds_this_pass"])
            elif kind == "cover":
                m = L.cover_stage(R, sid)
                L.log("cover", sid, json.dumps({k: m.get(k) for k in ("semitones", "piano_time_within_2_semitones_of_vocal", "lag_vs_bass_plus_other_ms")}) if m else None)
            elif kind == "export":
                sig = signature(ids)
                sig_b2 = b2_sig() if a.b2 else None
                rev = state["revision"] + 1
                if a.b2:
                    res = X.build_bundle_b2(R, rev)
                    res["contents"] = {"songs": res["songs"], "sizes_mb": res["sizes_mb"]}
                    state["exported_sig_b2"] = sig_b2
                else:
                    res = X.build_bundle(R, rev, local_root="/content/duet/c3/export" if R.startswith("/content/drive") else f"{R}/_export_stage")
                state["revision"] = rev
                state["last_export_ts"] = time.time()
                state["exported_sig"] = sig
                have = {s: X.song_inputs(R, s) for s in ids}
                man = X._json(f"{R}/stems/manifest.json", {}) or {}
                missing = []
                for s in [x["id"] for x in man.get("songs", [])] or ids:
                    h = have.get(s) or X.song_inputs(R, s)
                    for k, ok in (("stems", h["stems"]), ("piano_cello", h["piano_cello"]),
                                  ("converted voices (vocals_vc DONE)", h["vc_done"]),
                                  ("musicgen marker", h["musicgen"] != "pending"), ("night", h["night"])):
                        if not ok:
                            missing.append(f"{s}: {k}")
                    if h["night"] and sorted(h["voices"]) != sorted(h["night_voices"]):
                        missing.append(f"{s}: night for voices {sorted(set(h['voices']) - set(h['night_voices']))}")
                if len(man.get("songs", [])) < 2:
                    missing.append(f"manifest lists {len(man.get('songs', []))} song(s); 2 expected")
                if a.b2:
                    missing = [f"{k}: {v['status']} ({v.get('why', '')})" for k, v in res["batch2"].items() if v["status"] != "complete"]
                exp = {"revision": rev, "time": L.now_iso(), "tar_bytes": res["tar_bytes"],
                       "tar_mb": round(res["tar_bytes"] / 1e6, 1), "contents": res["contents"], "missing": missing}
                if a.b2:
                    exp.update({"songs": res["songs"], "sizes_mb": res["sizes_mb"], "batch2": res["batch2"],
                                "loudness_target_lufs": res["loudness_target_lufs"],
                                "excluded": {k: v.get("why") for k, v in res["batch2"].items() if v["status"] == "excluded"},
                                "piano_left_out": {k: v.get("reasons") for k, v in res["batch2"].items()
                                                   if v["status"] == "complete" and not v.get("piano")}})
                L.atomic_json(f"{R}/status/export.json" if R.startswith("/content/drive") else f"{R}/export_status.json", exp)
                state.setdefault("exports", []).append({k: exp[k] for k in ("revision", "time", "tar_mb", "missing")})
                L.log("export rev", rev, exp["tar_mb"], "MB", json.dumps(res["contents"]))
            state["errors"].pop(f"{kind}:{sid}", None)
        except Exception as e:  # noqa: BLE001
            k = f"{kind}:{sid}"
            state["errors"][k] = state["errors"].get(k, 0) + 1
            state.setdefault("last_errors", {})[k] = traceback.format_exc()[-1500:]
            L.log("FAILED", k, traceback.format_exc())
            if kind == "export":
                fail = {"revision": state["revision"], "last_good_revision": state["revision"], "time": L.now_iso(),
                        "error": f"export of revision {state['revision'] + 1} failed: {e}", "attempt": state["errors"][k]}
                prev = X._json(f"{R}/status/export.json", {}) if R.startswith("/content/drive") else {}
                L.atomic_json(f"{R}/status/export.json" if R.startswith("/content/drive") else f"{R}/export_status.json",
                              {**(prev or {}), **fail})
                state["exported_sig"] = signature(ids) if state["errors"][k] >= 3 else state["exported_sig"]
                if a.b2 and state["errors"][k] >= 3:
                    state["exported_sig_b2"] = b2_sig()
        L.log(f"{kind}:{sid} took {time.time() - t0:.0f} s")
        save_status({"doing": None, "songs": ids})
        if R.startswith("/content/drive"):
            try:
                shutil.copyfile("/content/duet/c3/logs/c3_run.log", f"{R}/logs/c3_run.log")
            except Exception:
                pass
        continue
    if a.once or complete(ids):
        save_status({"doing": None, "songs": ids, "finished": "complete" if complete(ids) else "once"})
        L.log("finished")
        break
    if time.time() - t_start > a.minutes * 60:
        save_status({"doing": None, "songs": ids, "finished": "time limit"})
        L.log("time limit reached")
        break
    save_status({"doing": "waiting", "songs": ids})
    time.sleep(a.poll)
