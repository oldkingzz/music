"""C3 export: build R/export_for_mac/ and R/export_for_mac.tar (PRODUCT_CONTRACT.md section 4).

Hard checks (raise ExportError, nothing published): inside a timebase every aligned file has exactly `frames`
samples at 44.1 kHz; vocals RMS within 1 dB of each other; accompaniments within 0.5 LU; every vocal + every
accompaniment (+ rain) summed at unity gain peaks below -1 dBFS (else the whole timebase is scaled, gain_db).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import time

import numpy as np
import soundfile as sf

from c3_lib import (cover_voice, NIGHT_ST, NIGHT_TEMPO, SR, atomic_json, db, fit, log, lufs, mono, now_iso, peak_db, read, rms_db,
                    stereo, voices_available)

MAX_BYTES = 200 * 1000 * 1000
LIM_MAX_DB, LIM_MAX_SHARE = 1.5, 0.02


class ExportError(RuntimeError):
    pass


def _json(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return default


def song_inputs(R, sid):
    """What exists for one song (paths only)."""
    acc = f"{R}/accompaniment/{sid}"
    d = {"stems": os.path.exists(f"{R}/stems/{sid}/DONE"),
         "analysis": os.path.exists(f"{acc}/analysis.json"),
         "piano_cello": os.path.exists(f"{acc}/DONE") and os.path.exists(f"{acc}/piano_cello.wav"),
         "voices": sorted(voices_available(R, sid)),
         "vc_done": os.path.exists(f"{R}/vocals_vc/{sid}/DONE"),
         "vc_stale": os.path.exists(f"{R}/vocals_vc/{sid}/DONE.stale"),
         "cover": cover_state(R, sid),
         "voice_mtimes": {v: os.path.getmtime(p) for v, p in voices_available(R, sid).items()},
         "musicgen": ("done" if os.path.exists(f"{acc}/MUSICGEN_DONE") and os.path.exists(f"{acc}/ambient_musicgen.wav")
                      else "skipped" if os.path.exists(f"{acc}/MUSICGEN_SKIPPED") else "pending"),
         "night": os.path.exists(f"{acc}/night/DONE"),
         "night_voices": fresh_night_voices(R, sid),
         "manifest_entry": next((x for x in (_json(f"{R}/stems/manifest.json", {}) or {}).get("songs", []) if x.get("id") == sid), None),
         "refs_mtime": os.path.getmtime(f"{R}/refs/refs.json") if os.path.exists(f"{R}/refs/refs.json") else None,
         "acc_done_mtime": os.path.getmtime(f"{acc}/DONE") if os.path.exists(f"{acc}/DONE") else None,
         "night_done_mtime": os.path.getmtime(f"{acc}/night/DONE") if os.path.exists(f"{acc}/night/DONE") else None,
         "vc_done_mtime": os.path.getmtime(f"{R}/vocals_vc/{sid}/DONE") if os.path.exists(f"{R}/vocals_vc/{sid}/DONE") else None,
         "vc_json_mtime": os.path.getmtime(f"{R}/vocals_vc/{sid}/vc.json") if os.path.exists(f"{R}/vocals_vc/{sid}/vc.json") else None}
    return d


def cover_state(R, sid):
    """None (no cover voice), "pending" (voice there, render missing or older than the voice), or "done"."""
    cv = cover_voice(R, sid)
    if cv is None:
        return None
    c, p, _ = cv
    d = _json(f"{R}/accompaniment/{sid}/{c['id']}/DONE", {}) or {}
    return "done" if abs((d.get("voice_mtime") or 0) - os.path.getmtime(p)) <= 1 else "pending"


def fresh_night_voices(R, sid):
    """Night vocals whose recorded source mtime matches the converted vocal that would ship now."""
    nm = _json(f"{R}/accompaniment/{sid}/night/night.json", {}) or {}
    files = nm.get("files") or {}
    out = []
    for vid, p in voices_available(R, sid).items():
        f = files.get(f"vocal_{vid}") or {}
        if f.get("src_mtime") and abs(f["src_mtime"] - os.path.getmtime(p)) <= 1:
            out.append(vid)
    return sorted(out)


def strip_none(o):
    """The contract allows a missing key, not null: drop None dict values recursively."""
    if isinstance(o, dict):
        return {k: strip_none(v) for k, v in o.items() if v is not None}
    if isinstance(o, (list, tuple)):
        return [strip_none(v) for v in o]
    return o


SF_LICENCE = {"MuseScore_General_Full.sf3": "MIT (MuseScore General SoundFont, S. Christian Collins; Debian copyright file)",
              "FluidR3_GM.sf2": "MIT (FluidR3 GM, Frank Wen; Debian copyright file)"}


def _vocal_meta(vc, vid):
    if not vc:
        return {}
    items = vc.get("voices") if isinstance(vc, dict) else vc
    if isinstance(items, dict):
        items = [dict(v, voice_id=k) for k, v in items.items()]
    for v in items or []:
        if isinstance(v, dict) and v.get("voice_id") == vid:
            return v
    return {}


def peak_limit(x, thr, look_ms=5.0, rel_ms=60.0):
    """Look-ahead peak limiter for a mono signal: |out| <= thr (up to float rounding)."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    x = np.asarray(x, dtype=np.float64)
    need = np.minimum(1.0, thr / (np.abs(x) + 1e-12))
    la = max(1, int(SR * look_ms / 1000))
    g = minimum_filter1d(need, size=2 * la + 1)
    rel = max(1, int(SR * rel_ms / 1000))
    g = np.minimum(g, minimum_filter1d(need, size=rel, origin=-(rel // 2) + 0))
    g = uniform_filter1d(g, size=la)
    g = np.minimum(g, need)
    return (x * g).astype(np.float32)


def _flac(path, y):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, np.clip(y, -1.0, 1.0), SR, format="FLAC", subtype="PCM_16")


def build_timebase(tb_id, files, frames, out_dir, rel_dir, extra_meta, force_gain_db=None, dry=False):
    """files: {'vocals': [(id, meta, array)], 'accompaniments': [(id, meta, array, aligned)], 'layers': [...],
    'stems_extra': [...]}. Loudness-match, peak-check, write FLACs. Returns the timebase dict."""
    vocals = [(i, m, mono(a)) for i, m, a in files["vocals"]]
    accs = [(i, m, stereo(a), al) for i, m, a, al in files["accompaniments"]]
    layers = [(i, m, stereo(a)) for i, m, a in files.get("layers", [])]
    extra = [(i, m, stereo(a)) for i, m, a in files.get("stems_extra", [])]
    checks = {}
    # 1. equal frame counts (hard)
    for group, items in (("vocals", vocals), ("accompaniments", [(i, m, a) for i, m, a, al in accs if al]),
                         ("layers", layers), ("stems_extra", extra)):
        for i, _, a in items:
            if len(a) != frames:
                raise ExportError(f"{tb_id}/{group}/{i}: {len(a)} frames, expected {frames}")
    # 2. vocals: RMS-match to the first (original) vocal
    ref_v = rms_db(vocals[0][2])
    vocals = [(i, m, (a * db(ref_v - rms_db(a))).astype(np.float32) if k else a) for k, (i, m, a) in enumerate(vocals)]
    # 3. accompaniments: integrated-loudness match to `nodrums` (bass + other) if present, else the first
    ref_id = "nodrums" if any(i == "nodrums" for i, *_ in accs) else accs[0][0]
    ref_l = lufs([a for i, m, a, al in accs if i == ref_id][0])
    accs2 = []
    for i, m, a, al in accs:
        g = ref_l - lufs(a)
        accs2.append((i, m, (a * db(g)).astype(np.float32), al))
        m.setdefault("_gain_to_match_db", round(g, 2))
    accs = accs2
    # verify the matches (hard)
    vr = [rms_db(a) for _, _, a in vocals]
    al_ = [lufs(a) for _, _, a, _ in accs]
    if max(vr) - min(vr) > 1.0:
        raise ExportError(f"{tb_id}: vocal RMS spread {max(vr) - min(vr):.2f} dB > 1")
    if max(al_) - min(al_) > 0.5:
        raise ExportError(f"{tb_id}: accompaniment loudness spread {max(al_) - min(al_):.2f} LU > 0.5")
    # 4. pair peaks: every vocal + every accompaniment (+ every layer), unity gain
    def worst_peak(vs):
        worst, worst_pair = -200.0, None
        for vi, _, v in vs:
            for ai, _, a, al in accs:
                n = min(len(a), len(v))
                s_ = a[:n] + v[:n, None]
                for li, _, l in [(None, None, None)] + layers:
                    p = peak_db(s_ if l is None else s_ + l[:n])
                    if p > worst:
                        worst, worst_pair = p, [vi, ai, li or "none"]
        return worst, worst_pair
    worst0, pair0 = worst_peak(vocals)
    worst, worst_pair = worst0, pair0
    # isolated vocal peaks only (VERIFY_CONTRACT 6.2): the vocal of the worst pair gets 0.5 dB more limiting at a time,
    # at most LIM_MAX_DB of gain reduction and at most LIM_MAX_SHARE of its samples touched, so its crest factor stays
    # within 1.5 dB of the source file; then the timebase gain falls as far as the -1 dBFS pair rule requires
    base = {i: a for i, m, a in vocals}
    crest0 = {i: peak_db(a) - rms_db(a) for i, a in base.items()}
    xs = {i: 0.0 for i in base}
    frozen = set()
    lim_info = {i: {"limit_db": 0.0, "gain_reduction_max_db": 0.0, "samples_touched": 0, "share_touched": 0.0,
                    "crest_source_db": round(crest0[i], 2), "crest_after_db": round(crest0[i], 2)} for i in base}
    while worst > -3.0:
        vi = worst_pair[0]
        if vi in frozen:
            break
        x_new = xs[vi] + 0.5
        a0 = base[vi]
        thr = float(np.max(np.abs(a0))) * db(-x_new)
        b1 = peak_limit(a0, thr)
        ratio = np.abs(b1) / (np.abs(a0) + 1e-12)
        touched = int(np.sum(ratio < 0.999))                          # samples where the limiter gain < 0.999
        gr = float(-20 * np.log10(max(1e-6, float(np.min(ratio[np.abs(a0) > 1e-4])) if np.any(np.abs(a0) > 1e-4) else 1.0)))
        cr = peak_db(b1) - rms_db(b1)
        if x_new > LIM_MAX_DB or touched / len(a0) > LIM_MAX_SHARE or gr > LIM_MAX_DB + 0.5 or crest0[vi] - cr > 1.5:
            frozen.add(vi)
            continue
        xs[vi] = x_new
        lim_info[vi] = {"limit_db": x_new, "gain_reduction_max_db": round(gr, 2), "samples_touched": touched,
                        "share_touched": round(touched / len(a0), 4), "crest_source_db": round(crest0[vi], 2),
                        "crest_after_db": round(cr, 2), "rms_change_db": round(rms_db(b1) - rms_db(a0), 2)}
        vocals = [(i, m, b1 if i == vi else a) for i, m, a in vocals]
        worst, worst_pair = worst_peak(vocals)
    x = max(xs.values()) if xs else 0
    vocals = [(i, dict(m, peak_limiter=lim_info[i]), a) for i, m, a in vocals]
    vr = [rms_db(a) for _, _, a in vocals]
    if max(vr) - min(vr) > 1.0:
        raise ExportError(f"{tb_id}: vocal RMS spread {max(vr) - min(vr):.2f} dB > 1 after limiting")
    # peak-safe gain (may be positive, at most +12 dB): worst pair lands at -1.2 dBFS
    gain_db = round(min(12.0, -1.0 - worst - 0.2), 2)
    mix_id = "piano_cello" if any(i == "piano_cello" for i, *_ in accs) else ref_id
    ref_acc = [a for i, m, a, al in accs if i == mix_id][0]
    mix_lufs = lufs(ref_acc + vocals[0][2][:, None]) + gain_db
    if dry:
        return {"gain_db": gain_db, "ref_mix_lufs": mix_lufs}
    if force_gain_db is not None:
        if force_gain_db > gain_db + 1e-6:
            raise ExportError(f"{tb_id}: forced gain {force_gain_db} above the peak-safe {gain_db}")
        mix_lufs += force_gain_db - gain_db
        gain_db = round(float(force_gain_db), 2)
    g = db(gain_db)
    tb_files = {}

    def emit(role, i, a):
        rel = f"{rel_dir}/{role}_{i}.flac"
        _flac(f"{out_dir}/{rel}", a * g)
        return rel
    tb = {"id": tb_id, **extra_meta, "frames": int(frames), "duration_s": round(frames / SR, 3), "gain_db": gain_db,
          "vocals": [], "accompaniments": [], "layers": [], "stems_extra": []}
    for i, m, a in vocals:
        tb["vocals"].append({**{k: v for k, v in m.items() if not k.startswith("_")}, "id": i, "file": emit("vocal", i, a)})
    for i, m, a, al in accs:
        e = {**{k: v for k, v in m.items() if not k.startswith("_")}, "id": i, "aligned": bool(al), "file": emit("acc", i, a)}
        if not al:
            e["duration_s"] = round(len(a) / SR, 3)
        tb["accompaniments"].append(e)
    for i, m, a in layers:
        tb["layers"].append({**m, "id": i, "file": emit("layer", i, a)})
    for i, m, a in extra:
        tb["stems_extra"].append({**m, "id": i, "file": emit("stem", i, a)})
    # re-read and verify what was written (hard)
    for group in ("vocals", "accompaniments", "layers", "stems_extra"):
        for e in tb[group]:
            info = sf.info(f"{out_dir}/{e['file']}")
            if info.samplerate != SR:
                raise ExportError(f"{e['file']}: sr {info.samplerate}")
            if (group != "accompaniments" or e["aligned"]) and info.frames != frames:
                raise ExportError(f"{e['file']}: {info.frames} frames written, expected {frames}")
            want_ch = 1 if group == "vocals" else 2
            if info.channels != want_ch:
                raise ExportError(f"{e['file']}: {info.channels} channels, expected {want_ch}")
    checks.update({"frames_equal": True, "vocal_rms_db": [round(v, 2) for v in vr],
                   "accompaniment_lufs": [round(v, 2) for v in al_], "loudness_reference": ref_id,
                   "worst_pair_peak_dbfs_unlimited": round(worst0, 2), "worst_pair_unlimited": pair0,
                   "vocal_peak_limit_db": x, "orig_vocal_plus_piano_cello_lufs": round(mix_lufs, 2),
                   "loudness_rule": "every timebase of every song: (original vocal + piano_cello) brought to the quietest peak-safe integrated loudness",
                   "worst_pair_peak_dbfs_before_gain": round(worst, 2), "worst_pair": worst_pair,
                   "worst_pair_peak_dbfs_after_gain": round(worst + gain_db, 2)})
    tb["checks"] = checks
    return tb


def build_song(R, sid, man_song, out_dir, include_extra=True, include_night=True, dry_only=False, global_target=None,
               slim=False, piano=True, musicgen=True, cover=True):
    acc = f"{R}/accompaniment/{sid}"
    ex = f"{R}/stems/{sid}/excerpt"
    an = _json(f"{acc}/analysis.json")
    rend = _json(f"{acc}/render.json", {})
    vc = _json(f"{R}/vocals_vc/{sid}/vc.json", {})
    N = an["frames"]
    st = {k: read(f"{ex}/{k}.wav") for k in ("vocals", "drums", "bass", "other")}
    for k, v in st.items():
        if len(v) != N:
            raise ExportError(f"{sid}: excerpt {k} has {len(v)} frames, analysis says {N}")
    nod = st["bass"] + st["other"]
    vocals = [("orig", {"kind": "original", "label_zh": "原唱", "label_en": "Original singer"}, mono(st["vocals"]))]
    for vid, p in voices_available(R, sid).items():
        y = mono(read(p))
        if len(y) != N:
            raise ExportError(f"{sid}: converted vocal {vid} has {len(y)} frames, expected {N}")
        m = _vocal_meta(vc, vid)
        letter = vid.split("_")[-1].upper()
        vocals.append((vid, {"kind": "converted", "label_zh": f"转换声线 {letter}", "label_en": f"Converted voice {letter}",
                             "model": "seed-vc", "ref": m.get("ref", vid), "octave_shift": m.get("octave_shift"),
                             "metrics": {k: m[k] for k in ("f0_median_abs_cents", "f0_within_50c_ratio", "rms_diff_db",
                                                            "speaker_similarity", "offset_ms_corrected") if k in m}},
                       y))
    unacc = bool(an.get("unaccompanied"))
    accs = ([] if unacc else
            [("orig", {"kind": "original", "label_zh": "原曲伴奏", "label_en": "Original backing"}, st["drums"] + nod, True)]
            + ([] if slim else [("nodrums", {"kind": "original", "label_zh": "去鼓纯净", "label_en": "No drums"}, nod, True)])) + ([
            ("piano_cello", {"kind": "rendered", "label_zh": "深夜真钢琴", "label_en": "Piano and cello",
                             "model": "duet-hmm chords + fluidsynth", "soundfont": rend.get("soundfont")},
             read(f"{acc}/piano_cello.wav"), True)] if piano else [])
    if not accs:
        raise ExportError(f"{sid}: no accompaniment to ship")
    if musicgen and not slim and os.path.exists(f"{acc}/MUSICGEN_DONE") and os.path.exists(f"{acc}/ambient_musicgen.wav"):
        mg = _json(f"{acc}/ambient_musicgen.json", {})
        accs.append(("ambient_musicgen", {"kind": "generated", "label_zh": "氛围重编", "label_en": "Ambient re-imagining",
                                          "model": mg.get("model", "musicgen-melody"), "prompt": mg.get("prompt"),
                                          "license": mg.get("license")},
                     read(f"{acc}/ambient_musicgen.wav"), False))
    files = {"vocals": vocals, "accompaniments": accs,
             "layers": [] if slim else [("rain", {"label_zh": "雨声", "label_en": "Rain", "loop": True, "synthesized": True},
                                             read(f"{acc}/rain.wav"))],
             "stems_extra": ([("drums", {"label_zh": "鼓", "label_en": "Drums"}, st["drums"]),
                              ("bass", {"label_zh": "贝斯", "label_en": "Bass"}, st["bass"]),
                              ("other", {"label_zh": "其他乐器", "label_en": "Other instruments"}, st["other"])]
                             if include_extra and not unacc and not slim else [])}
    orig_meta = {"label_zh": "原速原调", "label_en": "Original tempo and key", "tempo_ratio": 1.0, "semitones": 0}
    plan = [("orig", files, N, orig_meta)]
    am_o = {i: m for i, m, *_ in accs}
    night_dir = f"{acc}/night"
    if include_night and os.path.exists(f"{night_dir}/DONE") and (piano or not slim) and (piano or not unacc):
        nm = _json(f"{night_dir}/night.json", {})
        am = {i: m for i, m, *_ in accs}
        N2 = nm["frames"]
        nv = [("orig", vocals[0][1], read(f"{night_dir}/vocal_orig.wav"))]
        for vid, m, _ in vocals[1:]:
            p = f"{night_dir}/vocal_{vid}.wav"
            nf = (nm.get("files") or {}).get(f"vocal_{vid}") or {}
            fresh = abs((nf.get("src_mtime") or 0) - os.path.getmtime(voices_available(R, sid)[vid])) <= 1
            if os.path.exists(p) and fresh:
                nv.append((vid, dict(m), read(p)))
        nfiles = {"vocals": nv,
                  "accompaniments": ([] if (unacc or slim) else [("nodrums", dict(am["nodrums"]), read(f"{night_dir}/nodrums.wav"), True)])
                                    + ([("piano_cello", dict(am["piano_cello"]), read(f"{night_dir}/piano_cello.wav"), True)] if piano else []),
                  "layers": [] if slim else [("rain", dict(files["layers"][0][1]), read(f"{night_dir}/rain.wav"))]}
        plan.append(("night", nfiles, N2, {"label_zh": "深夜慢版", "label_en": "Night, slower and lower",
                                           "tempo_ratio": NIGHT_TEMPO, "semitones": NIGHT_ST, "method": nm.get("method")}))
    cv = None if (slim or not cover) else cover_voice(R, sid)
    if cv is not None and cover_state(R, sid) == "done":
        c, p, cm = cv
        cdir = f"{acc}/{c['id']}"
        yv = mono(read(p))
        if len(yv) != N:
            raise ExportError(f"{sid}: cover voice has {len(yv)} frames, expected {N}")
        vm = {"kind": "converted", "label_zh": "转换声线 B", "label_en": "Converted voice B", "model": "seed-vc",
              "ref": c["voice"], "transposed_semitones": c["semitones"],
              "metrics": {k: cm[k] for k in ("f0_median_abs_cents", "f0_within_50c_ratio", "f0_detail", "checks") if k in cm}}
        cfiles = {"vocals": [(c["voice"], vm, yv)],
                  "accompaniments": [("piano_cello", dict(am_o["piano_cello"]), read(f"{cdir}/piano_cello.wav"), True)],
                  "layers": [("rain", dict(files["layers"][0][1]), read(f"{acc}/rain.wav"))]}
        plan.append((c["id"], cfiles, N, {"label_zh": "男声翻唱调（低 5 个半音）", "label_en": "Cover key for voice B (5 semitones lower)",
                                          "tempo_ratio": 1.0, "semitones": c["semitones"]}))
    # same voice + backing at the same integrated loudness in every timebase: aim every timebase's
    # (original vocal + nodrums) loudness at the quietest one, never above its own peak-safe gain
    dry = {t: build_timebase(t, f, n, out_dir, f"audio/{sid}/{t}", m, dry=True) for t, f, n, m in plan}
    target = min(d["ref_mix_lufs"] for d in dry.values())
    if dry_only:
        return target
    if global_target is not None:
        target = min(target, global_target)
    tbs = [build_timebase(t, f, n, out_dir, f"audio/{sid}/{t}", m,
                          force_gain_db=dry[t]["gain_db"] + min(0.0, target - dry[t]["ref_mix_lufs"])) for t, f, n, m in plan]
    ms = man_song or {}
    song = {"id": sid, "title": ms.get("title", sid), "title_ascii": ms.get("title_ascii", sid[:21]),
            "artist": ms.get("artist", ""), "origin": ms.get("origin", "cc"), "license": ms.get("license", ""),
            "license_url": ms.get("license_url", ""), "source_url": ms.get("source_url", ""),
            "attribution": ms.get("attribution", ""), "bpm": an["bpm"], "key": an["key"],
            "meter_assumed": "4/4", "excerpt_in_source": ms.get("excerpt"), "unaccompanied": unacc or None,
            "language": ms.get("language"), "batch": ms.get("batch"), "slim": slim or None,
            "private_use_only": True if ms.get("origin") == "user" else None,
            "piano_shipped": (piano if slim else None),
            "timebases": tbs,
            "analysis": {k: an.get(k) for k in ("beats", "downbeats", "chords", "chord_method", "chord_agreement_with_baseline",
                                                "tension", "melody", "phrases", "chorus", "chorus_method", "key",
                                                "key_confidence", "pickup_beats", "warnings", "third_evidence",
                                                "tuning_semitones", "tuning_drift", "chord_confidence", "unaccompanied", "scale_fit")},
            "render": {k: rend.get(k) for k in ("soundfont", "arrangement", "loudness_lufs", "target_lufs", "peak_dbfs",
                                                "onsets_within_35ms_of_eighth_grid", "midi_notes_outside_beat_chord",
                                                "rendered_chroma_matches_beat_chord", "piano_time_within_2_semitones_of_vocal", "third_check", "lag_vs_bass_plus_other_ms", "beat_chroma_cosine_vs_bass_plus_other", "beat_chroma_cosine_chance_level_fourth_shift", "sung_time_semitone_off_chord_and_out_of_key", "tuning_render_semitones", "tuning_target_semitones", "eq_toward_bass_plus_other_db",
                                                "spectral_balance_db")}}
    return song


def _models(R, songs):
    sfs = sorted({a.get("soundfont") for s in songs for tb in s["timebases"] for a in tb["accompaniments"] if a.get("soundfont")})
    sfn = ", ".join(sfs) or "SoundFont"
    m = [{"id": "demucs", "name": "htdemucs_ft", "license": "MIT", "ran_on": "Colab T4",
          "role_zh": "把原曲分成人声、鼓、贝斯、其他四轨", "role_en": "Separates the song into vocals, drums, bass, other"},
         {"id": "duet_hmm", "name": "Duet v1 HMM chord model (project's own)", "license": "project code",
          "ran_on": "Colab CPU", "role_zh": "从去鼓去人声的音轨里逐拍判断和弦、算紧张度",
          "role_en": "Chord per beat and tension from the drum-less, vocal-less stems"},
         {"id": "fluidsynth", "name": f"FluidSynth 2.3.4 + {sfn}", "license": f"LGPL-2.1 (FluidSynth); {SF_LICENCE.get(sfn, 'see LICENSES.md')}",
          "ran_on": "Colab CPU", "role_zh": "把编好的钢琴和大提琴乐谱用真乐器采样渲染成声音",
          "role_en": "Renders the piano and cello arrangement with sampled instruments"},
         {"id": "rubberband", "name": "Rubber Band 3.3 (R3 engine)", "license": "GPL-2.0-or-later", "ran_on": "Colab CPU",
          "role_zh": "深夜慢版：放慢 0.88 倍、降 2 个半音，人声保留共振峰",
          "role_en": "Night version: 0.88x tempo, 2 semitones down, formants kept on vocals"}]
    if any(v["kind"] == "converted" for s in songs for tb in s["timebases"] for v in tb["vocals"]):
        m.append({"id": "seed_vc", "name": "Seed-VC (singing voice conversion, 44.1 kHz F0-conditioned)",
                  "license": "see R/vocals_vc/*/vc.json and the Plachtaa/seed-vc repository", "ran_on": "Colab T4",
                  "role_zh": "把原唱的声音换成参考声线，旋律和时间不变",
                  "role_en": "Converts the original singer to a reference voice, same melody and timing"})
    if any(a["id"] == "ambient_musicgen" for s in songs for tb in s["timebases"] for a in tb["accompaniments"]):
        m.append({"id": "musicgen", "name": "MusicGen-melody (facebook/musicgen-melody)", "license": "CC BY-NC 4.0 (weights)",
                  "ran_on": "Colab T4", "role_zh": "按原曲旋律生成一段不对齐的氛围重编",
                  "role_en": "Generates an unaligned ambient re-imagining from the song's melody"})
    return m


def _licenses_md(songs, refs, models):
    L = ["# Licences and attribution", "", "## Songs", ""]
    for s in songs:
        if s.get("origin") == "user":
            L.append(f"- **{s['title']}** by {s['artist']}: USER-SUPPLIED COMMERCIAL RECORDING, PRIVATE USE ONLY. Supplied by "
                     f"the owner from a purchased copy; not to be published, shared, uploaded or pushed anywhere (no git, no "
                     f"public page). All files under audio/{s['id']}/ are derivatives of it and carry the same restriction.")
            continue
        L.append(f"- **{s['title']}** by {s['artist']} ({s['origin']}): {s['license']} {s['license_url']} — source {s['source_url']}. "
                 f"Attribution: {s['attribution']}. Excerpt {s.get('excerpt_in_source')} s. All audio files under "
                 f"audio/{s['id']}/ are derivatives of this recording (separated, converted, re-arranged, re-timed).")
    L += ["", "## Reference voices", ""]
    for r in refs:
        L.append(f"- {r.get('id')}: {r.get('license')} {r.get('license_url', '')} — {r.get('source_url')}. Attribution: {r.get('attribution')}")
    L += ["", "## Models and tools", ""]
    for m in models:
        L.append(f"- {m['name']}: {m['license']} (ran on {m['ran_on']})")
    L += ["", "The rain layer is synthesized noise (project code v1_synth.ambience), no recording.", ""]
    return "\n".join(L)


def build_bundle(R, revision, local_root="/content/duet/c3/export", publish=True):
    man = _json(f"{R}/stems/manifest.json", {"songs": [], "refs": []}) or {"songs": [], "refs": []}
    refs = _json(f"{R}/refs/refs.json") or man.get("refs", []) or []
    mans = {s["id"]: s for s in man.get("songs", [])}
    sids = sorted({d for d in os.listdir(f"{R}/stems") if os.path.isdir(f"{R}/stems/{d}")}
                  if os.path.isdir(f"{R}/stems") else [])
    listed = {x["id"] for x in man.get("songs", [])}
    rejected = sorted(s for s in sids if any(os.path.exists(f"{R}/{d}/{s}/REJECTED") for d in ("stems", "vocals_vc", "accompaniment"))
                      or os.path.exists(f"{R}/stems/{s}/REJECTED"))
    ready = [s for s in sids if s in listed and s not in rejected
             and song_inputs(R, s)["stems"] and song_inputs(R, s)["piano_cello"]]
    order = {s["id"]: i for i, s in enumerate(man.get("songs", []))}
    ready.sort(key=lambda s: (not s.startswith("user_"), order.get(s, 99), s))
    if not ready:
        raise ExportError("no song has stems + analysis + piano_cello yet")
    attempts = [(True, set(ready)), (False, set(ready)), (False, set(ready[:1]))]
    for include_extra, night_set in attempts:
        stage = f"{local_root}/rev{revision}_{int(time.time())}"
        out = f"{stage}/export_for_mac"
        os.makedirs(out, exist_ok=True)
        # every song's (original vocal + piano_cello) mix at one integrated loudness: the quietest peak-safe one
        gt = min(build_song(R, s, mans.get(s), out, include_extra, s in night_set, dry_only=True) for s in ready)
        songs = [build_song(R, s, mans.get(s), out, include_extra, s in night_set, global_target=gt) for s in ready]
        size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(out) for f in fs)
        if size <= MAX_BYTES - 2_000_000:
            break
        log(f"bundle {size / 1e6:.1f} MB > 200 MB with stems_extra={include_extra}; dropping more")
    else:
        raise ExportError(f"bundle still {size / 1e6:.1f} MB after dropping stems_extra and second night")
    nb_src = f"{R}/notebank"
    if os.path.exists(f"{nb_src}/DONE") and os.path.exists(f"{nb_src}/notebank.json"):
        shutil.copytree(nb_src, f"{out}/notebank", ignore=shutil.ignore_patterns("DONE"))
        nbj = _json(f"{nb_src}/notebank.json", {})
        nb_meta = {"file": "notebank/notebank.json", "files": len(nbj.get("notes", [])), "sr": nbj.get("sr"),
                   "bytes": nbj.get("total_bytes"), "license": nbj.get("license")}
    else:
        nb_meta = None
    models = _models(R, songs)
    notes_zh, notes_en = _notes(songs, include_extra, night_set, ready)
    bundle = {"schema": 1, "revision": int(revision), "created": now_iso(), "source": "colab", "sr": SR,
              "songs": songs,
              "refs": [{k: r.get(k) for k in ("id", "description_zh", "description_en", "source_url", "license",
                                              "license_url", "attribution", "gender_guess", "median_f0_hz")} for r in refs],
              "models": models, "notes_zh": notes_zh, "notes_en": notes_en, "notebank": nb_meta}
    bundle = strip_none(bundle)
    atomic_json(f"{out}/bundle.json", bundle)
    with open(f"{out}/LICENSES.md", "w") as f:
        f.write(_licenses_md(songs, refs, models))
    # a last validation of the folder against section 4 before DONE
    validate_folder(out)
    with open(f"{out}/DONE", "w") as f:
        json.dump({"revision": revision, "time": now_iso()}, f)
    tar_local = f"{stage}/export_for_mac.tar"
    with tarfile.open(tar_local, "w") as t:
        t.add(out, arcname="export_for_mac")
    size = os.path.getsize(tar_local)
    contents_nb = nb_meta
    contents = {s["id"]: {tb["id"]: {"vocals": [v["id"] for v in tb["vocals"]],
                                     "accompaniments": [a["id"] for a in tb["accompaniments"]],
                                     "layers": [l["id"] for l in tb["layers"]],
                                     "stems_extra": [e["id"] for e in tb["stems_extra"]], "gain_db": tb["gain_db"]}
                          for tb in s["timebases"]} for s in songs}
    if publish:
        _publish(R, stage, out, tar_local, revision)
    if contents_nb:
        contents["notebank"] = contents_nb
    return {"revision": revision, "tar_bytes": size, "contents": contents, "stage": stage}


def _notes(songs, include_extra, night_set, ready):
    zh = ["和弦来自本项目自己的 HMM 和弦模型；它以前只在三首合成示例上测过准确率，这是第一次用在真实录音上。",
          "节拍按 4/4 拍假设（没有检测拍号），强拍位置由低频起音和和弦变化推断。",
          "钢琴和大提琴是按分析出的节拍与和弦编配、用 FluidSynth 真乐器采样渲染的，不是录音。",
          "雨声是合成的噪声，不是录音。",
          "同一时间基里伴奏按「去鼓」（贝斯+其他）的综合响度对齐，所以「原曲伴奏」比原混音里略轻。"]
    en = ["Chords come from the project's own HMM chord model; its earlier accuracy numbers came from three synthetic "
          "demos only, and this is its first use on real recordings.",
          "Metre is assumed 4/4 (not detected); the downbeat phase is inferred from low-band onsets and chord changes.",
          "Piano and cello are arranged from the analysed beats and chords and rendered with FluidSynth sampled "
          "instruments; they are not a recording.",
          "The rain layer is synthesized noise, not a recording.",
          "Inside a timebase the accompaniments are loudness-matched to 'No drums' (bass + other), so 'Original backing' "
          "is a little quieter than in the original mix."]
    for s in songs:
        ag = (s["analysis"].get("chord_agreement_with_baseline") or {})
        a = ag.get("same_root_and_quality")
        if a is not None:
            zh.append(f"{s['title_ascii']}：HMM 和弦与简单模板解码逐拍一致率 {a:.0%}（同根音 {ag.get('same_root', 0):.0%}）。")
            en.append(f"{s['title_ascii']}: HMM chords agree with a plain template decode on {a:.0%} of beats "
                      f"(same root {ag.get('same_root', 0):.0%}).")
        if s.get("unaccompanied"):
            zh.append(f"{s['title_ascii']}：原录音是无伴奏清唱，没有原曲伴奏可选；和弦是 HMM 按旋律配出来的（模型的本来用法），不是录音里听到的。")
            en.append(f"{s['title_ascii']}: the recording is unaccompanied, so there is no original backing; the chords are the "
                      "HMM's harmonisation of the sung melody (the model's native use), not chords heard in the recording.")
            dr = (s["analysis"].get("tuning_drift") or {})
            if dr and abs(dr.get("drift_cents", 0)) > 20:
                zh.append(f"{s['title_ascii']}：清唱音高在片段里漂了 {dr['drift_cents']:+.0f} 音分，钢琴按平均音高调准，头尾可能略不准。")
                en.append(f"{s['title_ascii']}: the singer drifts {dr['drift_cents']:+.0f} cents over the excerpt; the piano follows the average tuning.")
        te = s["analysis"].get("third_evidence") or {}
        if te:
            zh.append(f"{s['title_ascii']}：{te['chords']} 个和弦里，三音（大三/小三）有明确证据的 {te['clear_major'] + te['clear_minor']} 个"
                      f"（大 {te['clear_major']}、小 {te['clear_minor']}），其中 {te['clear_and_contradicting_hmm']} 个和 HMM 判的大小调相反、按证据改了；"
                      f"{te['played_without_third']} 个证据不清，钢琴只弹根音和五音。")
            en.append(f"{s['title_ascii']}: of {te['chords']} chords, {te['clear_major'] + te['clear_minor']} have clear evidence for the third "
                      f"({te['clear_major']} major, {te['clear_minor']} minor); {te['clear_and_contradicting_hmm']} of those contradict the HMM's "
                      f"quality and are played as the evidence says; {te['played_without_third']} are unclear and played without a third.")
        for w in s["analysis"].get("warnings") or []:
            en.append(f"{s['title_ascii']}: {w}")
            zh.append(f"{s['title_ascii']}：注意，和弦判断在这首录音上不确定（见英文说明）。")
        if any(tb["id"] == "cover_b" for tb in s["timebases"]):
            zh.append(f"{s['title_ascii']}：「男声翻唱调」里的声线 B 是模型直接在低 5 个半音上转换出来的，钢琴按低 5 个半音重新渲染，事后没有做任何变调处理。")
            en.append(f"{s['title_ascii']}: in the 'cover key' the voice B was converted directly at the lower pitch by the model, "
                      "the piano was re-rendered in the lower key, and nothing was pitch-shifted afterwards.")
        if not any(v["kind"] == "converted" for v in s["timebases"][0]["vocals"]):
            zh.append(f"{s['title_ascii']}：转换声线还没做好，这一版只有原唱。")
            en.append(f"{s['title_ascii']}: no converted voices yet in this revision, only the original singer.")
        if len(s["timebases"]) == 1:
            zh.append(f"{s['title_ascii']}：深夜慢版还没有。")
            en.append(f"{s['title_ascii']}: no night version in this revision.")
    if not include_extra:
        zh.append("为了不超过 200 MB，这一版去掉了单独的鼓/贝斯/其他分轨。")
        en.append("To stay under 200 MB this revision leaves out the separate drums / bass / other stems.")
    return zh, en


def validate_folder(out):
    b = _json(f"{out}/bundle.json")
    assert b and b["schema"] == 1 and b["sr"] == SR and b["songs"], "bundle.json invalid"
    for s in b["songs"]:
        assert s["timebases"][0]["id"] == "orig", "first timebase must be orig"
        for ti, tb in enumerate(s["timebases"]):
            assert tb["vocals"], "vocals empty"
            if ti == 0:
                assert tb["vocals"][0]["id"] == "orig", "first vocal of the first timebase must be orig"
            assert tb["accompaniments"], "accompaniments empty"
            for group in ("vocals", "accompaniments", "layers", "stems_extra"):
                for e in tb.get(group, []):
                    p = f"{out}/{e['file']}"
                    assert os.path.exists(p), p
                    info = sf.info(p)
                    if group != "accompaniments" or e.get("aligned", True):
                        if info.frames != tb["frames"]:
                            raise ExportError(f"validate: {e['file']} {info.frames} != {tb['frames']}")
                    if info.subtype != "PCM_16":
                        raise ExportError(f"validate: {e['file']} subtype {info.subtype}")


def _publish(R, stage, out, tar_local, revision):
    """Folder: copy to a temp name on Drive with DONE last, then swap names. Tar: copy to temp, os.replace."""
    final = f"{R}/export_for_mac"
    tmp = f"{R}/export_for_mac.tmp_r{revision}"
    old = f"{R}/_old_exports"
    os.makedirs(old, exist_ok=True)
    shutil.copytree(out, tmp, ignore=shutil.ignore_patterns("DONE"))
    shutil.copyfile(f"{out}/DONE", f"{tmp}/DONE")
    if os.path.exists(final):
        gone = f"{old}/export_for_mac_before_r{revision}_{int(time.time())}"
        os.rename(final, gone)
    os.rename(tmp, final)
    # every revision is also kept on the VM under /content/duet/c3/export/; on Drive keep only the newest old copy
    for d in sorted(os.listdir(old))[:-1]:
        shutil.rmtree(f"{old}/{d}", ignore_errors=True)
    shutil.copyfile(tar_local, f"{R}/export_for_mac.tar.tmp")
    os.replace(f"{R}/export_for_mac.tar.tmp", f"{R}/export_for_mac.tar")


# ---------------------------------------------------------------------------------------------------- batch 2
FROZEN_DIR = "c3_frozen_r19/export_for_mac"          # under R: r19 exactly as published
FROZEN_IDS = ("frost_dreamers", "makemi_scarborough_fair")
MAX_B2_BYTES = 400 * 1000 * 1000
DRIFT_MAX_CENTS = 40.0


def gates(R, sid):
    """Inclusion gates for a batch-2 song: (include, piano, reasons, numbers). origin "user" songs are never excluded
    (the owner asked for them by name): a failed gate becomes a note instead."""
    inc, piano, reasons, nums = _gates(R, sid)
    man = _json(f"{R}/stems/manifest.json", {}) or {}
    ms = next((x for x in man.get("songs", []) if x.get("id") == sid), {})
    nums["origin"] = ms.get("origin")
    if ms.get("origin") == "user" and not inc:
        nums["gate_failed_but_user_song"] = reasons
        reasons = [r + " (user song: kept, see notes)" for r in reasons]
        return True, (True if nums.get("unaccompanied") else piano), reasons, nums
    return inc, piano, reasons, nums


def _gates(R, sid):
    an = _json(f"{R}/accompaniment/{sid}/analysis.json", {}) or {}
    ag = an.get("chord_agreement_with_baseline") or {}
    te = an.get("third_evidence") or {}
    cc = an.get("chord_confidence") or {}
    dr = (an.get("tuning_drift") or {}).get("drift_cents")
    unacc = bool(an.get("unaccompanied"))
    n = max(1, te.get("chords", 0))
    unclear = (te.get("unclear", 0) + te.get("conflict_chroma_vs_vocal", 0)) / n
    nums = {"key": an.get("key"), "bpm": an.get("bpm"), "tuning_semitones": an.get("tuning_semitones"), "drift_cents": dr,
            "same_root_and_quality": ag.get("same_root_and_quality"), "same_root": ag.get("same_root"),
            "chord_confidence_mean_posterior": cc.get("mean_posterior_on_beats_with_melody") if unacc else
            (round(float(np.mean([c.get("p", 0) for c in an.get("chords", [])])), 3) if an.get("chords") else None),
            "third_clear_major": te.get("clear_major"), "third_clear_minor": te.get("clear_minor"),
            "third_unclear_share": round(unclear, 3), "third_overrides_hmm": te.get("clear_and_contradicting_hmm"),
            "unaccompanied": unacc, "scale_fit": (an.get("scale_fit") or {}).get("best_scale_parent_major")}
    reasons = []
    if dr is not None and abs(dr) > DRIFT_MAX_CENTS:
        return False, False, [f"tuning drifts {dr:+.0f} cents over the excerpt (> {DRIFT_MAX_CENTS:.0f})"], nums
    # piano defensible? accompanied: root agreement < 50 % AND most thirds unclear -> no piano.
    # unaccompanied: the melody-only harmonisation needs some confidence: mean posterior < 0.30 or > 75 % unclear -> out
    if unacc:
        p = nums["chord_confidence_mean_posterior"] or 0.0
        if p < 0.30 or unclear > 0.75:
            return False, False, [f"unaccompanied and the harmonisation is not defensible (mean posterior {p:.2f}, "
                                  f"unclear thirds {unclear:.0%})"], nums
        return True, True, reasons, nums
    sr_ = ag.get("same_root") or 0.0
    if sr_ < 0.5 and unclear > 0.5:
        reasons.append(f"piano left out: root agreement with the baseline {sr_:.0%} and {unclear:.0%} of chords without a clear third")
        return True, False, reasons, nums
    return True, True, reasons, nums


def b2_state(R):
    """Per batch-2 manifest song: status (complete | pending: why | excluded: why) and its signature."""
    man = _json(f"{R}/stems/manifest.json", {}) or {}
    out = {}
    for m in man.get("songs", []):
        sid = m["id"]
        if m.get("batch") != 2 or sid in FROZEN_IDS:
            continue
        if any(os.path.exists(f"{R}/{d}/{sid}/REJECTED") for d in ("stems", "vocals_vc", "accompaniment")):
            out[sid] = {"status": "excluded", "why": "REJECTED marker"}
            continue
        h = song_inputs(R, sid)
        if not h["stems"]:
            out[sid] = {"status": "pending", "why": "stems"}
            continue
        if not h["piano_cello"]:
            out[sid] = {"status": "pending", "why": "analysis / piano_cello"}
            continue
        inc, piano, reasons, nums = gates(R, sid)
        if not inc:
            out[sid] = {"status": "excluded", "why": "; ".join(reasons), "numbers": nums}
            continue
        if not h["vc_done"]:
            out[sid] = {"status": "pending", "why": "converted voices (vocals_vc DONE)", "numbers": nums}
            continue
        if piano and (not h["night"] or sorted(h["voices"]) != sorted(h["night_voices"])):
            out[sid] = {"status": "pending", "why": "night version", "numbers": nums}
            continue
        out[sid] = {"status": "complete", "piano": piano, "reasons": reasons, "numbers": nums,
                    "sig": [h["acc_done_mtime"], h["night_done_mtime"], h["vc_done_mtime"], h["voices"], h["voice_mtimes"]]}
    return out


def build_bundle_b2(R, revision, local_root="/content/duet/c3/export", publish=True):
    """r19 songs copied byte for byte + every complete batch-2 song in the slim configuration + the note bank."""
    fz = f"{R}/{FROZEN_DIR}"
    fb = _json(f"{fz}/bundle.json")
    if not fb:
        raise ExportError("frozen r19 bundle missing")
    frozen_songs = [s for s in fb["songs"] if s["id"] in FROZEN_IDS]
    target = min(tb["checks"]["orig_vocal_plus_piano_cello_lufs"] for s in frozen_songs for tb in s["timebases"])
    st = b2_state(R)
    man = _json(f"{R}/stems/manifest.json", {}) or {}
    mans = {s["id"]: s for s in man.get("songs", [])}
    stage = f"{local_root}/rev{revision}_{int(time.time())}"
    out = f"{stage}/export_for_mac"
    os.makedirs(out, exist_ok=True)
    for s in frozen_songs:
        shutil.copytree(f"{fz}/audio/{s['id']}", f"{out}/audio/{s['id']}")
    new_songs, sizes = [], {}
    for sid, info in sorted(st.items(), key=lambda kv: (mans.get(kv[0], {}).get("origin") != "user", list(mans).index(kv[0]))):
        if info["status"] != "complete":
            continue
        song = build_song(R, sid, mans.get(sid), out, include_extra=False, include_night=True, global_target=target,
                          slim=True, piano=info["piano"])
        song["gates"] = {"numbers": info["numbers"], "notes": info["reasons"]}
        new_songs.append(song)
    # size: over 420 MB -> drop the night timebase of the lowest-ranked C1 songs first (never a user song)
    def _total():
        return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(out) for f in fs)
    dropped_night = []
    c1 = sorted([s for s in new_songs if s.get("origin") != "user"],
                key=lambda s: -(mans.get(s["id"], {}).get("rank") or list(mans).index(s["id"])))
    for s in c1:
        if _total() + 25e6 <= 420e6:
            break
        tbs = [tb for tb in s["timebases"] if tb["id"] == "night"]
        if tbs:
            shutil.rmtree(f"{out}/audio/{s['id']}/night", ignore_errors=True)
            s["timebases"] = [tb for tb in s["timebases"] if tb["id"] != "night"]
            dropped_night.append(s["id"])
    for s in new_songs:
        if s.get("origin") == "user":
            s["license"] = "user-supplied commercial recording, private use only"
            s["license_url"] = ""
            s["attribution"] = ((s.get("attribution") or (s.get("title", "") + " - " + s.get("artist", ""))) +
                                " — supplied by the owner from a purchased copy; private use only, not to be published or pushed anywhere")
    for s in frozen_songs + new_songs:
        d = f"{out}/audio/{s['id']}"
        sizes[s["id"]] = round(sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(d) for f in fs) / 1e6, 2)
    nb_src = f"{fz}/notebank"
    shutil.copytree(nb_src, f"{out}/notebank")
    songs = frozen_songs + new_songs
    nzh, nen = list(fb.get("notes_zh", [])), list(fb.get("notes_en", []))
    if new_songs:
        zh2, en2 = _notes(new_songs, False, set(), [s["id"] for s in new_songs])
        nzh += zh2[5:]
        nen += en2[5:]
        nzh.append("第二批歌曲是精简版：只有原速和深夜两个时间基，没有翻唱调、MusicGen、分轨和雨声；原曲伴奏只有一个文件（鼓+贝斯+其他）。")
        nen.append("Batch-2 songs are slim: orig and night timebases only, no cover key, MusicGen, stems or rain; the original "
                   "backing is one file (drums + bass + other).")
        for d in dropped_night:
            nzh.append(f"{d}：为了不超过 420 MB，这首没有深夜慢版。")
            nen.append(f"{d}: night version left out to stay under 420 MB.")
        for s in new_songs:
            if s.get("origin") == "user":
                g = (s.get("gates") or {}).get("numbers", {})
                ms = mans.get(s["id"], {})
                vs = (ms.get("vocal_clarity") or {}).get("vocal_energy_share")
                weak_zh, weak_en = [], []
                if isinstance(vs, (int, float)) and vs < 0.35:
                    weak_zh.append(f"人声占比低（{vs:.0%}），分离和转换可能带伴奏残留")
                    weak_en.append(f"low vocal share ({vs:.0%}): separation and conversion may carry backing bleed")
                kc = (s["analysis"] or {}).get("key_confidence")
                if isinstance(kc, (int, float)) and kc < 0.5:
                    weak_zh.append(f"调性不确定（置信 {kc:.2f}）")
                    weak_en.append(f"uncertain key (confidence {kc:.2f})")
                sr_ = g.get("same_root")
                if isinstance(sr_, (int, float)) and sr_ < 0.6:
                    weak_zh.append(f"和弦根音和简单解码只有 {sr_:.0%} 一致")
                    weak_en.append(f"chord roots agree with a plain decode on only {sr_:.0%} of beats")
                dr = g.get("drift_cents")
                if isinstance(dr, (int, float)) and abs(dr) > 20:
                    weak_zh.append(f"音高在片段里漂了 {dr:+.0f} 音分")
                    weak_en.append(f"pitch drifts {dr:+.0f} cents over the excerpt")
                if not s.get("piano_shipped", True):
                    weak_zh.append("和弦判断站不住，钢琴没有放进来")
                    weak_en.append("the chords could not be defended, so the piano is left out")
                for r in (s.get("gates") or {}).get("notes", []):
                    weak_en.append(r)
                nzh.append(f"{s['title_ascii']}（你自己的歌，仅供私人使用）：" + ("；".join(weak_zh) if weak_zh else "各项指标正常") + "。")
                nen.append(f"{s['title_ascii']} (your own song, private use only): " + ("; ".join(weak_en) if weak_en else "no weak numbers") + ".")
                continue
            if not s.get("piano_shipped", True):
                nzh.append(f"{s['title_ascii']}：和弦太不确定，钢琴没有放进来，只有原曲伴奏。")
                nen.append(f"{s['title_ascii']}: chords too uncertain to defend, so no piano; original backing only.")
    bundle = {**{k: v for k, v in fb.items() if k not in ("songs", "revision", "created", "notes_zh", "notes_en")},
              "schema": 1, "revision": int(revision), "created": now_iso(), "songs": songs,
              "notes_zh": nzh, "notes_en": nen,
              "loudness_target_lufs": round(target, 2)}
    bundle = strip_none(bundle)
    atomic_json(f"{out}/bundle.json", bundle)
    refs = _json(f"{R}/refs/refs.json") or []
    with open(f"{out}/LICENSES.md", "w") as f:
        f.write(_licenses_md(songs, refs, bundle.get("models", [])))
    validate_folder(out)
    total = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(out) for f in fs)
    if total > MAX_B2_BYTES:
        raise ExportError(f"bundle {total / 1e6:.1f} MB > 400 MB")
    with open(f"{out}/DONE", "w") as f:
        json.dump({"revision": revision, "time": now_iso()}, f)
    tar_local = f"{stage}/export_for_mac.tar"
    with tarfile.open(tar_local, "w") as t:
        t.add(out, arcname="export_for_mac")
    if publish:
        _publish(R, stage, out, tar_local, revision)
    return {"revision": revision, "tar_bytes": os.path.getsize(tar_local), "stage": stage, "songs": [s["id"] for s in songs],
            "sizes_mb": sizes, "loudness_target_lufs": round(target, 2), "dropped_night": dropped_night,
            "batch2": {k: {kk: vv for kk, vv in v.items() if kk != "sig"} for k, v in st.items()}}
