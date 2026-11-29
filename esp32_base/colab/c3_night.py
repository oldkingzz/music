"""C3 overnight driver (OVERNIGHT_CONTRACT.md): detached, resumable, heartbeat. Builds the per-song library on Drive.

  nohup python3 /content/duet/c3/c3_night.py > /content/duet/c3/logs/night.log 2>&1 &

Per song (owner songs first, then manifest order): stage work (analysis, piano_cello, rain, night) with c3_lib,
gates (c3_export.gates), then R/library/<id>/ = one-song bundle + preview/*.m4a + DONE last; R/library/index.json
rewritten atomically after every song. Full length when C2's FULL_DONE exists (vocals_vc/<id>/ or vocals_vc/<id>/full/): R/library/<id>/full/.
The two r19 songs are copied from R/c3_frozen_r19. Starting it twice is harmless (a lock file with the pid).
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback

import numpy as np
import soundfile as sf

sys.path.insert(0, "/content/duet/c3")
import c3_lib as L  # noqa: E402
import c3_export as X  # noqa: E402

R = "/content/drive/MyDrive/duet_colab_run"
LIB = f"{R}/library"
HB = f"{R}/status/night/c3.json"
LOCK = "/content/duet/c3/night.lock"
WORK = "/content/duet/c3/library_build"
FZ = f"{R}/{X.FROZEN_DIR}"
TARGET = -16.56
os.makedirs(LIB, exist_ok=True)
os.makedirs(os.path.dirname(HB), exist_ok=True)
os.makedirs(WORK, exist_ok=True)

if os.path.exists(LOCK):
    try:
        pid = int(open(LOCK).read().strip())
        os.kill(pid, 0)
        print("already running as", pid)
        sys.exit(0)
    except (OSError, ValueError):
        pass
open(LOCK, "w").write(str(os.getpid()))

HBS = {"state": "running", "done": 0, "queued": 0, "failed": 0, "note": "starting"}
FAILS = {}


def heartbeat(**k):
    HBS.update(k)
    try:
        L.atomic_json(HB, {"heartbeat": int(time.time()), **HBS})
    except Exception:
        pass


def hb_thread():
    while True:
        heartbeat()
        time.sleep(60)


threading.Thread(target=hb_thread, daemon=True).start()


def log(*a):
    L.log(*a)


def _j(p, d=None):
    return X._json(p, d)


def manifest():
    return _j(f"{R}/stems/manifest.json", {}) or {}


def rejected(sid):
    return any(os.path.exists(f"{R}/{d}/{sid}/REJECTED") for d in ("stems", "vocals_vc", "accompaniment"))


def song_order():
    m = manifest().get("songs", [])
    ids = [s["id"] for s in m if not rejected(s["id"])]
    for f in X.FROZEN_IDS:
        if f not in ids:
            ids.append(f)
    origin = {s["id"]: s.get("origin") for s in m}
    return sorted(ids, key=lambda s: (origin.get(s) != "user", ids.index(s)))


def lib_sig(sid):
    h = X.song_inputs(R, sid)
    return json.dumps([h.get("acc_done_mtime"), h.get("night_done_mtime"), h.get("vc_done_mtime"), h.get("voices"),
                       h.get("voice_mtimes"), h.get("manifest_entry")], sort_keys=True, default=str)


def publish_dir(local, dst):
    """local folder -> Drive dst (temp copy, DONE written last, then swapped in)."""
    tmp = dst + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    shutil.copytree(local, tmp, ignore=shutil.ignore_patterns("DONE"))
    if os.path.isdir(f"{dst}/full") and not os.path.exists(f"{tmp}/full"):
        os.rename(f"{dst}/full", f"{tmp}/full")          # keep a finished full-length version across rebuilds
    L.atomic_json(f"{tmp}/DONE", {"time": L.now_iso()})
    if os.path.exists(dst):
        old = f"{LIB}/_old"
        os.makedirs(old, exist_ok=True)
        os.rename(dst, f"{old}/{os.path.basename(dst)}_{int(time.time())}")
        for d in sorted(os.listdir(old))[:-4]:
            shutil.rmtree(f"{old}/{d}", ignore_errors=True)
    os.rename(tmp, dst)


def m4a(out, parts):
    """parts: list of (file, ...) FLAC paths summed at unity -> AAC 128 kbit/s."""
    ys = [L.stereo(sf.read(p, dtype="float32", always_2d=True)[0]) for p in parts]
    n = min(len(y) for y in ys)
    y = sum(y[:n] for y in ys)
    pk = float(np.max(np.abs(y)))
    if pk > 0.95:
        y = y * (0.95 / pk)
    wav = out + ".tmp.wav"
    sf.write(wav, y, L.SR, subtype="PCM_16")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-c:a", "aac", "-b:a", "128k", out],
                       capture_output=True, text=True, timeout=300)
    os.remove(wav)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg: " + r.stderr[-300:])
    return round(20 * np.log10(pk + 1e-12), 2)


def previews(folder, song, full=False):
    """Preview files from the bundle's own FLACs (timebase gain already applied)."""
    os.makedirs(f"{folder}/preview", exist_ok=True)
    out = []
    tbs = {tb["id"]: tb for tb in song["timebases"]}

    def f(tb, group, i):
        for e in (tb or {}).get(group, []):
            if e["id"] == i:
                return f"{folder}/{e['file']}"
        return None
    if full:
        tb = tbs.get("orig")
        acc_id = "piano" if f(tb, "accompaniments", "piano_cello") else "original"
        acc = f(tb, "accompaniments", "piano_cello") or f(tb, "accompaniments", "orig")
        for vid in ("voice_a", "voice_b", "orig"):
            v = f(tb, "vocals", vid)
            if v and acc:
                name = f"10_full_{'original' if vid == 'orig' else vid}_{acc_id}.m4a"
                m4a(f"{folder}/preview/{name}", [v, acc])
                out.append(name)
                break
        return out
    o = tbs.get("orig")
    back = f(o, "accompaniments", "orig") or f(o, "accompaniments", "piano_cello")
    if back and f(o, "vocals", "orig"):
        m4a(f"{folder}/preview/01_original.m4a", [f(o, "vocals", "orig"), back])
        out.append("01_original.m4a")
    piano = f(o, "accompaniments", "piano_cello")
    for n, vid in (("02", "voice_a"), ("03", "voice_b")):
        v = f(o, "vocals", vid)
        if v and piano:
            m4a(f"{folder}/preview/{n}_{vid}_piano.m4a", [v, piano])
            out.append(f"{n}_{vid}_piano.m4a")
        elif v and back:
            m4a(f"{folder}/preview/{n}_{vid}_original.m4a", [v, back])
            out.append(f"{n}_{vid}_original.m4a")
    nt = tbs.get("night")
    v, p = f(nt, "vocals", "voice_a"), f(nt, "accompaniments", "piano_cello")
    if v and p:
        m4a(f"{folder}/preview/04_night_voice_a_piano.m4a", [v, p])
        out.append("04_night_voice_a_piano.m4a")
    return out


def write_one_song_bundle(folder, song, fb_extra):
    bundle = X.strip_none({"schema": 1, "revision": 1, "created": L.now_iso(), "source": "colab-library", "sr": L.SR,
                           "songs": [song], **fb_extra})
    L.atomic_json(f"{folder}/bundle.json", bundle)
    refs = _j(f"{R}/refs/refs.json") or []
    with open(f"{folder}/LICENSES.md", "w") as fh:
        fh.write(X._licenses_md([song], refs, bundle.get("models", [])))
    with open(f"{folder}/DONE", "w") as fh:          # validate_folder needs DONE locally; publish rewrites it last
        fh.write("{}")
    X.validate_folder(folder)
    os.remove(f"{folder}/DONE")


def size_mb(folder):
    return round(sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(folder) for f in fs) / 1e6, 2)


INDEX = f"{LIB}/index.json"


def index_update(sid, entry):
    idx = _j(INDEX, {"schema": 1, "songs": {}}) or {"schema": 1, "songs": {}}
    idx["songs"][sid] = entry
    idx["updated"] = L.now_iso()
    idx["writer"] = "C3 (c3_night.py)"
    L.atomic_json(INDEX, idx)


def c2_numbers(sid):
    m = next((s for s in manifest().get("songs", []) if s.get("id") == sid), {}) or {}
    vc = _j(f"{R}/vocals_vc/{sid}/vc.json", {}) or {}
    voices = {}
    for v in vc.get("voices", []) if isinstance(vc, dict) else []:
        fd = v.get("f0_detail") or {}
        voices[v.get("voice_id")] = {"f0_within_50c_ratio": v.get("f0_within_50c_ratio"),
                                     "f0_median_abs_cents": v.get("f0_median_abs_cents"),
                                     "octave_error_ratio": fd.get("octave_error_ratio"),
                                     "speaker_similarity": v.get("speaker_similarity"),
                                     "passed": v.get("passed", v.get("pass", v.get("status")))}
    return {"vocal_clarity": m.get("vocal_clarity"), "screen": m.get("screen"), "voices": voices,
            "gates": vc.get("gates") if isinstance(vc, dict) else None,
            "rejected_voices": vc.get("rejected_voices") if isinstance(vc, dict) else None,
            "original_voice_only": vc.get("original_voice_only") if isinstance(vc, dict) else None}


def build_library(sid):
    man = manifest()
    ms = next((s for s in man.get("songs", []) if s.get("id") == sid), {}) or {}
    folder = f"{WORK}/{sid}_{int(time.time())}"
    os.makedirs(folder, exist_ok=True)
    fb = _j(f"{FZ}/bundle.json")
    extra = {k: fb.get(k) for k in ("refs", "models")} if fb else {}
    if sid in X.FROZEN_IDS:
        song = next(s for s in fb["songs"] if s["id"] == sid)
        shutil.copytree(f"{FZ}/audio/{sid}", f"{folder}/audio/{sid}")
        a_ = song.get("analysis") or {}
        gates = {"source": "r19 (frozen)", "numbers": {"key": song.get("key"), "bpm": song.get("bpm"),
                 "tuning_semitones": a_.get("tuning_semitones"), "tuning_drift": a_.get("tuning_drift"),
                 "agreement": a_.get("chord_agreement_with_baseline"), "third_evidence": {k: v for k, v in (a_.get("third_evidence") or {}).items() if k != "rule"},
                 "chord_confidence": a_.get("chord_confidence"), "scale_fit": (a_.get("scale_fit") or {}).get("best_scale_parent_major")}}
        piano = True
    else:
        inc, piano, reasons, nums = X.gates(R, sid)
        if not inc:
            return {"status": "excluded", "why": reasons, "numbers": nums}
        song = X.build_song(R, sid, ms, folder, include_extra=False, include_night=True, global_target=TARGET,
                            slim=False, piano=piano, musicgen=False, cover=False)
        song["gates"] = {"numbers": nums, "notes": reasons}
        if ms.get("origin") == "user":
            song["license"] = "user-supplied commercial recording, private use only"
            song["attribution"] = (song.get("attribution") or "") + " — supplied by the owner; private use only, not to be published"
        gates = {"numbers": nums, "notes": reasons}
        zh, en = X._notes([song], False, set(), [sid])
        extra["notes_zh"], extra["notes_en"] = zh, en
        if not piano:
            extra["notes_zh"].append("和弦太不确定，钢琴没有放进来。")
            extra["notes_en"].append("Chords too uncertain to defend: no piano, original backing only.")
    write_one_song_bundle(folder, song, extra)
    pv = previews(folder, song)
    sz = size_mb(folder)
    publish_dir(folder, f"{LIB}/{sid}")
    shutil.rmtree(folder, ignore_errors=True)
    L.atomic_json(f"{LIB}/{sid}/c3_sig.json", {"sig": lib_sig(sid) if sid not in X.FROZEN_IDS else "frozen"})
    entry = {"id": sid, "title": song.get("title"), "artist": song.get("artist"), "language": ms.get("language", song.get("language")),
             "origin": song.get("origin"), "license": song.get("license"), "license_url": song.get("license_url"),
             "attribution": song.get("attribution"), "borderline": bool(ms.get("borderline")),
             "first_choice": not bool(ms.get("borderline")), "key": song.get("key"), "bpm": song.get("bpm"),
             "piano_shipped": piano, "c3_gates": gates, "c2": c2_numbers(sid),
             "timebases": {tb["id"]: {"vocals": [v["id"] for v in tb["vocals"]],
                                      "accompaniments": [a["id"] for a in tb["accompaniments"]],
                                      "gain_db": tb["gain_db"]} for tb in song["timebases"]},
             "size_mb": sz, "folder": f"library/{sid}/", "previews": [f"library/{sid}/preview/{p}" for p in pv],
             "built": L.now_iso()}
    old = (_j(INDEX, {}) or {}).get("songs", {}).get(sid, {})
    if old.get("full"):
        entry["full"] = old["full"]
    index_update(sid, entry)
    return {"status": "built", "size_mb": sz, "previews": pv}


def full_marker(sid):
    """C2's FULL_DONE in vocals_vc/<id>/ or vocals_vc/<id>/full/ (the contract did not pin the place)."""
    for p in (f"{R}/vocals_vc/{sid}/FULL_DONE", f"{R}/vocals_vc/{sid}/full/FULL_DONE"):
        if os.path.exists(p):
            return p
    return None


def full_vc_json(sid):
    for p in (f"{R}/vocals_vc/{sid}/vc_full.json", f"{R}/vocals_vc/{sid}/full/vc_full.json"):
        if os.path.exists(p):
            return _j(p, {}) or {}
    return {}


def full_voices(sid):
    """Full-length converted voices C2 shipped (vc_full.json voices, shipped true, gates, current reference sha1)."""
    vc = full_vc_json(sid)
    out = {}
    for v in vc.get("voices", []) if isinstance(vc, dict) else []:
        if v.get("shipped") is False or not v.get("file"):
            continue
        rf = f"{R}/refs/{v.get('ref', v.get('voice_id'))}.wav"
        if v.get("ref_sha1") and os.path.exists(rf) and L._sha1(rf) != v["ref_sha1"]:
            continue
        fd = v.get("f0_detail") or {}
        w50 = v.get("f0_within_50c_ratio", fd.get("f0_within_50c_ratio"))
        oe = fd.get("octave_error_ratio")
        p = f"{R}/vocals_vc/{sid}/{v.get('file', '')}"
        if not os.path.exists(p) or "stale" in p:
            continue
        if (isinstance(w50, (int, float)) and w50 < 0.9) or (isinstance(oe, (int, float)) and oe > 0.02):
            continue
        out[v["voice_id"]] = (p, v)
    return out


def align_checks(vocals, accs, an, N):
    """Onset-envelope lags (ms) in the first and the last 30 s: every converted voice vs the original vocal, the
    piano vs the original backing (accompanied) or vs the beat grid (unaccompanied: share of piano onsets on the grid)."""
    out = {}
    w = int(30 * L.SR)
    segs = {"first_30s": slice(0, min(N, w)), "last_30s": slice(max(0, N - w), N)}
    v0 = vocals[0][2]
    for vid, _, y in vocals[1:]:
        out[vid] = {k: L.xcorr_lag_ms(L.stereo(v0[s]), L.stereo(y[s])) for k, s in segs.items()}
    a = dict((i, y) for i, _, y, _ in accs)
    if "piano_cello" in a and "orig" in a:
        out["piano_vs_original_backing"] = {k: L.xcorr_lag_ms(a["orig"][s], a["piano_cello"][s]) for k, s in segs.items()}
    if "piano_cello" in a:
        import librosa
        bt = np.array(an["beats"] + [an["beat_end"]])
        grid = np.sort(np.concatenate([bt, 0.5 * (bt[:-1] + bt[1:])]))
        for k, s in segs.items():
            y22 = L.to22(a["piano_cello"][s])
            ons = librosa.onset.onset_detect(y=y22, sr=L.SR22, hop_length=256, units="time") + s.start / L.SR
            dist = np.array([np.min(np.abs(grid - o)) for o in ons]) if len(ons) else np.zeros(0)
            out.setdefault("piano_onsets_on_eighth_grid_35ms", {})[k] = round(float(np.mean(dist <= 0.035)), 3) if len(dist) else None
            out.setdefault("piano_onset_grid_median_ms", {})[k] = round(1000 * float(np.median(dist)), 1) if len(dist) else None
    return out


def build_full(sid):
    """R/library/<sid>/full/: one-song bundle, timebase full_orig (vocals orig + full voices; acc orig + piano)."""
    an = _j(f"{R}/accompaniment/{sid}/full/analysis.json")
    inc, piano, reasons, nums = X.gates(R, sid) if sid not in X.FROZEN_IDS else (True, True, [], {})
    dr = (an.get("tuning_drift") or {}).get("drift_cents")
    if an.get("unaccompanied") and not piano:
        return {"status": "excluded", "why": "unaccompanied and piano not defensible"}
    st = {k: L.read(f"{R}/stems/{sid}/{k}.wav") for k in ("vocals", "drums", "bass", "other")}
    N = len(st["vocals"])                                  # the full song: every aligned file must have this count
    for k, v in st.items():
        if len(v) != N:
            raise RuntimeError(f"{sid}: full stem {k} has {len(v)} frames, vocals {N}")
    if an.get("frames") != N or abs(float(an.get("beat_end", 0)) - N / L.SR) > 2.0:
        # the analysis is not of this full song (it happened: an excerpt analysis had been written into full/):
        # move it aside and let the stage run again
        d = f"{R}/accompaniment/{sid}/full"
        os.replace(f"{d}/analysis.json", f"{d}/analysis_not_full_{int(time.time())}.json")
        for f in ("DONE",):
            if os.path.exists(f"{d}/{f}"):
                os.remove(f"{d}/{f}")
        raise RuntimeError(f"{sid}: full analysis has {an.get('frames')} frames / beat_end {an.get('beat_end')}, song has {N}: redo")
    if sf.info(f"{R}/accompaniment/{sid}/full/piano_cello.wav").frames != N:
        raise RuntimeError(f"{sid}: full piano_cello length differs from the song")
    vocals = [("orig", {"kind": "original", "label_zh": "原唱", "label_en": "Original singer"}, L.mono(st["vocals"]))]
    for vid, (p, v) in full_voices(sid).items():
        y = L.mono(L.read(p))
        if len(y) != N:
            continue
        letter = vid.split("_")[-1].upper()
        vocals.append((vid, {"kind": "converted", "label_zh": f"转换声线 {letter}", "label_en": f"Converted voice {letter}",
                             "model": "seed-vc", "ref": v.get("ref", vid), "octave_shift": v.get("octave_shift"),
                             "metrics": {k: v[k] for k in ("f0_median_abs_cents", "f0_within_50c_ratio", "rms_diff_db") if k in v}}, y))
    accs = []
    if not an.get("unaccompanied"):
        accs.append(("orig", {"kind": "original", "label_zh": "原曲伴奏", "label_en": "Original backing"},
                     st["drums"] + st["bass"] + st["other"], True))
    if piano:
        accs.append(("piano_cello", {"kind": "rendered", "label_zh": "深夜真钢琴", "label_en": "Piano and cello",
                                     "model": "duet-hmm chords + fluidsynth"}, L.read(f"{R}/accompaniment/{sid}/full/piano_cello.wav"), True))
    folder = f"{WORK}/{sid}_full_{int(time.time())}"
    os.makedirs(folder, exist_ok=True)
    files = {"vocals": vocals, "accompaniments": accs, "layers": [], "stems_extra": []}
    # the one-song bundle's first timebase must be "orig" (bundle contract + the Mac validator); it is the full
    # song at the original tempo and key, marked full_length on the song and on the timebase
    meta = {"label_zh": "完整版 原速原调", "label_en": "Full length, original tempo and key", "tempo_ratio": 1.0,
            "semitones": 0, "full_length": True, "full_id": "full_orig"}
    d = X.build_timebase("orig", files, N, folder, f"audio/{sid}/full_orig", meta, dry=True)
    tb = X.build_timebase("orig", files, N, folder, f"audio/{sid}/full_orig", meta,
                          force_gain_db=d["gain_db"] + min(0.0, TARGET - d["ref_mix_lufs"]))
    tb["checks"]["alignment"] = align_checks(vocals, accs, an, N)
    ms = next((s for s in manifest().get("songs", []) if s.get("id") == sid), {}) or {}
    song = {"id": sid, "title": ms.get("title", sid), "title_ascii": ms.get("title_ascii", sid[:21]), "artist": ms.get("artist", ""),
            "origin": ms.get("origin", "cc"), "license": ms.get("license", ""), "license_url": ms.get("license_url", ""),
            "source_url": ms.get("source_url", ""), "attribution": ms.get("attribution", ""), "bpm": an["bpm"], "key": an["key"],
            "meter_assumed": "4/4", "full_length": True, "timebases": [tb],
            "analysis": {k: an.get(k) for k in ("beats", "downbeats", "chords", "chord_method", "chord_agreement_with_baseline",
                                                "tension", "melody", "phrases", "chorus", "key", "key_confidence", "warnings",
                                                "third_evidence", "tuning_semitones", "tuning_drift", "chord_confidence", "scale_fit")}}
    write_one_song_bundle(folder, song, {})
    pv = previews(folder, song, full=True)
    sz = size_mb(folder)
    publish_dir(folder, f"{LIB}/{sid}/full")
    shutil.rmtree(folder, ignore_errors=True)
    te = an.get("third_evidence") or {}
    ag = an.get("chord_agreement_with_baseline") or {}
    idx = _j(INDEX, {"songs": {}}) or {"songs": {}}
    e = idx.get("songs", {}).get(sid, {"id": sid})
    e["full"] = {"duration_s": round(N / L.SR, 1), "key": an["key"], "bpm": an["bpm"], "tuning_semitones": an.get("tuning_semitones"),
                 "drift_cents": dr, "same_root": ag.get("same_root"), "same_root_and_quality": ag.get("same_root_and_quality"),
                 "third_clear": (te.get("clear_major", 0) + te.get("clear_minor", 0)), "third_unclear": te.get("unclear"),
                 "piano_shipped": piano, "vocals": [v[0] for v in vocals], "size_mb": sz,
                 "previews": [f"library/{sid}/full/preview/{p}" for p in pv]}
    index_update(sid, e)
    return {"status": "built", "size_mb": sz}


def stage_work(sid):
    """One unit of stage work for a song, or None when nothing is left. Returns a label."""
    full_ready = (full_marker(sid) is not None and os.path.exists(f"{R}/stems/{sid}/mix.wav")
                  and not os.path.exists(f"{R}/accompaniment/{sid}/full/DONE"))
    if sid in X.FROZEN_IDS:
        if full_ready:
            L.accompaniment_stage(R, sid, full=True)
            return "full_acc"
        return None
    h = X.song_inputs(R, sid)
    if not h["stems"]:
        return None
    if not h["piano_cello"]:
        L.accompaniment_stage(R, sid)
        return "acc"
    inc, piano, _, _ = X.gates(R, sid)
    if not inc:
        return None
    unacc = bool((_j(f"{R}/accompaniment/{sid}/analysis.json", {}) or {}).get("unaccompanied"))
    if (piano or not unacc) and (not h["night"] or sorted(h["voices"]) != sorted(h["night_voices"])):
        L.night_stage(R, sid)
        return "night"
    if full_marker(sid) and os.path.exists(f"{R}/stems/{sid}/mix.wav") \
            and not os.path.exists(f"{R}/accompaniment/{sid}/full/DONE"):
        L.accompaniment_stage(R, sid, full=True)
        return "full_acc"
    return None


def ready_for_library(sid):
    if sid in X.FROZEN_IDS:
        return True
    h = X.song_inputs(R, sid)
    if not (h["stems"] and h["piano_cello"]):
        return False
    inc, piano, _, _ = X.gates(R, sid)
    if not inc:
        return True                       # recorded as excluded in the index
    if not h["vc_done"]:
        return False
    unacc = bool((_j(f"{R}/accompaniment/{sid}/analysis.json", {}) or {}).get("unaccompanied"))
    if (piano or not unacc) and (not h["night"] or sorted(h["voices"]) != sorted(h["night_voices"])):
        return False
    return True


log("c3_night start")
try:                                       # refresh C2's numbers in existing index entries (cheap, no rebuild)
    _idx = _j(INDEX, {}) or {}
    for _sid in list((_idx.get("songs") or {})):
        _e = _idx["songs"][_sid]
        _e["c2"] = c2_numbers(_sid)
        index_update(_sid, _e)
except Exception:
    log("index refresh failed", traceback.format_exc()[-500:])
done_count = 0
while True:
    try:
        ids = song_order()
        worked = False
        queued = 0
        for sid in ids:
            key = f"stage:{sid}"
            if FAILS.get(key, 0) >= 2:
                continue
            try:
                heartbeat(note=f"stage {sid}"[:80])
                w = stage_work(sid)
            except Exception:
                FAILS[key] = FAILS.get(key, 0) + 1
                log("FAILED", key, traceback.format_exc()[-1500:])
                heartbeat(failed=sum(1 for v in FAILS.values() if v >= 2))
                w = "failed"
            if w:
                log("stage", sid, w)
                worked = True
                break
            # library entry
            key = f"lib:{sid}"
            if FAILS.get(key, 0) >= 2 or not ready_for_library(sid):
                queued += 1
                continue
            sigp = _j(f"{LIB}/{sid}/c3_sig.json", {}) or {}
            want = "frozen" if sid in X.FROZEN_IDS else lib_sig(sid)
            idx = (_j(INDEX, {}) or {}).get("songs", {})
            if os.path.exists(f"{LIB}/{sid}/DONE") and sigp.get("sig") == want and sid in idx:
                pass
            elif sid not in X.FROZEN_IDS and not X.gates(R, sid)[0]:
                if idx.get(sid, {}).get("status") != "excluded":
                    inc, piano, reasons, nums = X.gates(R, sid)
                    index_update(sid, {"id": sid, "status": "excluded", "why": reasons, "c3_gates": nums, "c2": c2_numbers(sid)})
                    log("excluded", sid, reasons)
                continue
            else:
                try:
                    heartbeat(note=f"library {sid}"[:80])
                    r = build_library(sid)
                    log("library", sid, json.dumps(r))
                    done_count += 1
                except Exception:
                    FAILS[key] = FAILS.get(key, 0) + 1
                    log("FAILED", key, traceback.format_exc()[-2000:])
                worked = True
                break
            # full-length library entry
            key = f"full:{sid}"
            fdone = f"{R}/accompaniment/{sid}/full/DONE"
            if os.path.exists(fdone) and FAILS.get(key, 0) < 2:
                fs = _j(f"{LIB}/{sid}/full/c3_sig.json", {}) or {}
                fsig = json.dumps([os.path.getmtime(fdone), os.path.getmtime(full_marker(sid) or fdone)])
                if fs.get("sig") != fsig:
                    try:
                        heartbeat(note=f"full {sid}"[:80])
                        r = build_full(sid)
                        L.atomic_json(f"{LIB}/{sid}/full/c3_sig.json", {"sig": fsig})
                        log("full", sid, json.dumps(r))
                    except Exception:
                        FAILS[key] = FAILS.get(key, 0) + 1
                        log("FAILED", key, traceback.format_exc()[-2000:])
                    worked = True
                    break
        idx = (_j(INDEX, {}) or {}).get("songs", {})
        heartbeat(state="running" if worked else "idle", done=sum(1 for v in idx.values() if v.get("status") != "excluded"),
                  queued=queued, failed=sum(1 for v in FAILS.values() if v >= 2),
                  note=("working" if worked else "waiting for C2 / manifest")[:80])
        if not worked:
            time.sleep(60)
    except Exception:
        log("loop error", traceback.format_exc()[-1500:])
        heartbeat(state="error", note="loop error, retrying in 60 s")
        time.sleep(60)
