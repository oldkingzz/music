"""Build the Mac-made fallback bundle `songs/bundle_local/` (PRODUCT_CONTRACT.md section 4, last paragraph).

    $PY tools/make_local_bundle.py [--out songs/bundle_local]

Source: the Duet 1.0 `pop` demo (an original tune written for Duet, v1_demos.py), run through the real engine
(v1_engine.Engine.open_demo -> analysis, HMM chords, tension; Engine.render -> the Duet arrangement). There is NO
human voice anywhere in this bundle: the "vocals" are synthesizer melody lines (`kind: "synth"`), and the labels
say so.

One beat grid for everything. The demo was written at 96 bpm; the engine's beat tracker found about 95.7 bpm, so
its beats sit up to 26 ms off the written grid (measured on 2026-11-28; printed on every build).
To keep every file of a timebase sample-aligned, everything is synthesized here on the WRITTEN grid
(beat k at k * 60/96 / tempo_ratio seconds):
  - vocal `orig`         the demo's written melody, the demo's own lead sound (v1_demos._tone, same settings)
  - vocal `duet_lead`    the engine's melody events (the melody Duet heard, in beats) on Duet's lead synth
  - acc `orig`           the demo's own backing: pad + bass + drums (v1_demos._tone / _perc, same settings)
  - acc `nodrums`        the same without drums
  - acc `duet_arrangement`  the engine's arrangement (harmony + chords + bass events) on Duet's synths,
                          with the render's warmth filter and reverb
  - layer `rain`         v1_synth.ambience("rain") (synthesized, no recording)
Timebase `night`: tempo x0.88, 2 semitones lower: every part is re-synthesized natively at the new tempo and key
(the engine renders its arrangement with tempo 0.88 / transpose -2 / warmth 0.75), plus the same warmth filter.

Levels (measured, written into bundle.json and the summary): vocals RMS-matched to each other, accompaniments
loudness-matched (v1_synth.integrated_lufs), then one gain per timebase so that every vocal + accompaniment pair
summed at unity peaks at or below -1.5 dBFS (recorded as `gain_db`).

Writes a new folder next to the target, then moves an existing `bundle_local` aside to
`songs/_old/bundle_local_<time>` (never deleted) and renames the new folder into place. DONE is written last.
Audio: FLAC 16-bit, sr 22050, vocals mono, everything else stereo (the mono part on both channels).
"""
import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "host"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from duet_host import v1_demos, v1_engine, v1_state, v1_synth  # noqa: E402
from duet_host import product_bundle  # noqa: E402

SR = v1_demos.SR
DEMO = "pop"
SONG_ID = "duet_pop_demo"
FUNCTION = {0: "tonic", 2: "tonic", 5: "tonic", 1: "predominant", 3: "predominant", 4: "dominant", 6: "dominant"}
PAIR_PEAK_DB = -1.5
VOCAL_RMS_DB = -20.0
ACC_LUFS = -21.0
RAIN_BELOW_DB = 14.0          # rain layer this many dB under the accompaniment loudness


def _db(x):
    return 20.0 * np.log10(max(float(x), 1e-12))


def _rms(y):
    return float(np.sqrt(np.mean(np.asarray(y, dtype=np.float64) ** 2))) if len(y) else 0.0


def _fit(y, n, fade_s=0.3):
    y = np.asarray(y, dtype=np.float64)
    out = np.zeros(n)
    m = min(n, len(y))
    out[:m] = y[:m]
    f = int(fade_s * SR)
    out[n - f:] *= np.linspace(1.0, 0.0, f)
    return out


# ------------------------------------------------------------------------------------------------ demo parts
def demo_part_audio(parts, tempo, semis, n, which):
    """The demo's own parts synthesized exactly as v1_demos._render does, at another tempo and key."""
    spb = 60.0 / parts["bpm"] / tempo
    out = np.zeros(n)
    p = parts["parts"]
    if which == "melody":
        for on, d, m in p["melody"]:
            v1_demos._tone(out, on * spb, d * spb, m + semis, 0.30, v1_demos._LEAD, SR, attack=0.012, release=0.07,
                           vibrato=0.12, gate=0.9)
    elif which in ("backing", "nodrums"):
        for on, d, m in p["pad"]:
            v1_demos._tone(out, on * spb, d * spb, m + semis, 0.05, v1_demos._SOFT, SR, attack=0.08, release=0.25,
                           gate=0.97)
        for on, d, m in p["bass"]:
            v1_demos._tone(out, on * spb, d * spb, m + semis, 0.16, (1.0, 0.3, 0.08), SR, attack=0.008,
                           release=0.06, decay=0.5, sustain=0.6, gate=0.95)
        if which == "backing":
            rng = np.random.default_rng(1234)
            for b, kind, vel in parts["perc"]:
                v1_demos._perc(out, b * spb, kind, vel, SR, rng)
    return out


def duet_stems(eng, sid, settings, grid, n):
    """The engine's arrangement for these settings, synthesized on `grid` (written beat times)."""
    r = eng.render(sid, settings)
    s = r["settings"]
    arr = r["arrangement"]["stems"]
    out = {}
    for name in ("melody", "harmony", "chords", "bass"):
        y = v1_synth.render_stem(arr[name], list(grid), v1_synth.stem_instrument(name, s), s, n_samples=n)
        if name == "bass":
            y = y * v1_engine.BASS_GAIN
        y = v1_synth.warmth_filter(y, s["warmth"])
        out[name] = v1_synth.reverb(y, s["space"])
    out["melody_dry"] = v1_synth.render_stem(arr["melody"], list(grid), "lead", s, n_samples=n)
    return out, s, r


# ------------------------------------------------------------------------------------------------ analysis
def analysis_from(sess, parts):
    sk, harm = sess["skeleton"], sess["harmony"]
    spb = 60.0 / parts["bpm"]
    K = len(sk["beat_times"]) - 1
    n_beats = int(parts["n_beats"])
    beats = [round(k * spb, 4) for k in range(n_beats)]
    chords = []
    for c in harm["chords"][:n_beats]:
        k = int(c["k"])
        if chords and chords[-1]["name"] == c["name"] and chords[-1]["_z"] == c["z"]:
            chords[-1]["dur"] = round((k + 1) * spb - chords[-1]["t"], 4)
            continue
        chords.append({"t": round(k * spb, 4), "dur": round(spb, 4), "name": c["name"], "roman": c["roman"],
                       "function": FUNCTION.get(int(c["z"]), "other"), "_z": c["z"]})
    for c in chords:
        c.pop("_z")
    tension = [[round(k * spb + spb / 2, 4), round(float(v), 4)] for k, v in enumerate(harm["tension"][:n_beats])]
    melody = [{"t": round(on * spb, 4), "dur": round(d * spb, 4), "midi": int(m)} for on, d, m in parts["parts"]["melody"]]
    phrases, start = [], 0
    for i in range(1, len(melody) + 1):
        gap = (melody[i]["t"] - (melody[i - 1]["t"] + melody[i - 1]["dur"])) if i < len(melody) else 99
        if gap > 0.3:
            phrases.append({"t0": melody[start]["t"], "t1": round(melody[i - 1]["t"] + melody[i - 1]["dur"], 4),
                            "n0": start, "n1": i - 1})
            start = i
    bt = np.asarray(sk["beat_times"][:n_beats + 1])
    drift = float(np.max(np.abs(bt - np.arange(len(bt)) * spb)))
    return {"beats": beats, "downbeats": beats[::int(parts["M"])], "meter_assumed": "4/4 (written)",
            "key": sk["key_name"], "chords": chords,
            "chord_method": "Duet 1.0 HMM (v1_hmm.chords_from_obs on per-beat chroma of the demo audio), "
                            "beat k of the beat tracker mapped to written beat k",
            "tension": tension, "tension_method": "v1_tension, relative to this piece (5th pct -> 0.08, 95th -> 0.92)",
            "melody": melody, "melody_method": "the demo's written melody (what the synth voice `orig` plays)",
            "phrases": phrases,
            "beat_tracker": {"bpm_detected": round(float(sk["bpm"]), 3), "bpm_written": parts["bpm"],
                             "beats_detected": K, "max_offset_vs_written_s": round(drift, 4)}}


# ------------------------------------------------------------------------------------------------ build
def build_timebase(eng, sid, parts, tb_id, tempo, semis, warmth_extra, folder, rel_dir):
    spb = 60.0 / parts["bpm"] / tempo
    n_beats = int(parts["n_beats"])
    n = int(round((n_beats * 60.0 / parts["bpm"] + 2.0) / tempo * SR))
    K = len(eng.session(sid)["skeleton"]["beat_times"]) - 1
    grid = [k * spb for k in range(max(K, n_beats) + 1)]
    st = dict(v1_state.default_settings(), tempo=tempo, transpose=semis, source_level=0.0, air=0.0,
              texture="epiano", density=0.55, space=0.3, warmth=0.5 + warmth_extra)
    duet, used, _ = duet_stems(eng, sid, st, grid, n)
    raw = {
        ("vocals", "orig"): demo_part_audio(parts, tempo, semis, n, "melody"),
        ("vocals", "duet_lead"): duet["melody"],
        ("accompaniments", "orig"): demo_part_audio(parts, tempo, semis, n, "backing"),
        ("accompaniments", "nodrums"): demo_part_audio(parts, tempo, semis, n, "nodrums"),
        ("accompaniments", "duet_arrangement"): duet["harmony"] + duet["chords"] + duet["bass"],
        ("layers", "rain"): v1_synth.ambience("rain", n, 7),
    }
    if warmth_extra > 0:
        for k in list(raw):
            if k[1] in ("orig", "nodrums") or k == ("vocals", "orig"):
                raw[k] = v1_synth.warmth_filter(raw[k], 0.5 + warmth_extra)
    y = {k: _fit(v, n) for k, v in raw.items()}
    # loudness matching
    meas = {}
    for k, v in y.items():
        if k[0] == "vocals":
            g = 10 ** ((VOCAL_RMS_DB - _db(_rms(v))) / 20)
        elif k[0] == "accompaniments":
            g = 10 ** ((ACC_LUFS - v1_synth.integrated_lufs(v)) / 20)
        else:
            g = 10 ** ((ACC_LUFS - RAIN_BELOW_DB - v1_synth.integrated_lufs(v)) / 20)
        y[k] = v * g
    voc = [k for k in y if k[0] == "vocals"]
    acc = [k for k in y if k[0] == "accompaniments"]
    worst = max(float(np.max(np.abs(y[a] + y[b]))) for a in voc for b in acc)
    gain = min(1.0, 10 ** (PAIR_PEAK_DB / 20) / worst)
    for k in y:
        y[k] = y[k] * gain
    for k, v in y.items():
        meas[k] = {"rms_db": round(_db(_rms(v)), 2), "lufs": round(v1_synth.integrated_lufs(v), 2),
                   "peak_db": round(_db(np.max(np.abs(v))), 2)}
    pair_peak = max(_db(np.max(np.abs(y[a] + y[b]))) for a in voc for b in acc)
    # write
    (folder / rel_dir).mkdir(parents=True, exist_ok=True)
    files = {}
    prefix = {"vocals": "vocal", "accompaniments": "acc", "layers": "layer"}
    for (key, iid), v in y.items():
        rel = f"{rel_dir}/{prefix[key]}_{iid}.flac"
        data = v.astype(np.float32) if key == "vocals" else np.stack([v, v], axis=1).astype(np.float32)
        sf.write(str(folder / rel), data, SR, subtype="PCM_16", format="FLAC")
        files[(key, iid)] = rel
    lab_night = tb_id == "night"
    tb = {
        "id": tb_id,
        "label_zh": "深夜慢版" if lab_night else "原速原调",
        "label_en": "Night, slower and lower" if lab_night else "Original tempo and key",
        "tempo_ratio": tempo, "semitones": semis, "frames": n, "duration_s": round(n / SR, 3),
        "gain_db": round(_db(gain), 2),
        "vocals": [
            {"id": "orig", "kind": "synth", "label_zh": "演示旋律（合成音色，无人声）",
             "label_en": "Demo melody (synth, no human voice)", "file": files[("vocals", "orig")],
             "model": "v1_demos additive synth", "human_voice": False},
            {"id": "duet_lead", "kind": "synth", "label_zh": "Duet 听到的旋律（合成音色，无人声）",
             "label_en": "Melody as Duet heard it (synth, no human voice)", "file": files[("vocals", "duet_lead")],
             "model": "v1_analyze pyin melody + v1_synth lead", "human_voice": False},
        ],
        "accompaniments": [
            {"id": "orig", "kind": "original", "aligned": True, "label_zh": "演示原伴奏（合成）",
             "label_en": "Demo's own backing (synth)", "file": files[("accompaniments", "orig")]},
            {"id": "nodrums", "kind": "original", "aligned": True, "label_zh": "去鼓纯净（合成）",
             "label_en": "No drums (synth)", "file": files[("accompaniments", "nodrums")]},
            {"id": "duet_arrangement", "kind": "rendered", "aligned": True, "label_zh": "Duet 重新编配",
             "label_en": "Duet re-arrangement", "file": files[("accompaniments", "duet_arrangement")],
             "model": "duet-hmm chords + v1_arrange + v1_synth (epiano, bass)"},
        ],
        "layers": [{"id": "rain", "label_zh": "雨声（合成）", "label_en": "Rain (synthesized)",
                    "file": files[("layers", "rain")], "loop": True}],
        "levels_measured": {f"{k[0]}/{k[1]}": v for k, v in meas.items()},
        "pair_peak_dbfs_max": round(pair_peak, 2),
        "settings_duet": {k: used[k] for k in ("tempo", "transpose", "warmth", "density", "space", "texture")},
    }
    return tb


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "songs" / "bundle_local"))
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if ROOT / "songs" not in out.parents:
        sys.exit("refusing: --out must be inside songs/ (audio lives only there)")
    t0 = time.time()
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    work = out.parent / f"{out.name}.new_{stamp}"
    work.mkdir(parents=True, exist_ok=False)
    eng = v1_engine.Engine()
    sess = eng.open_demo(DEMO)
    sid = sess["session"]
    parts = v1_demos.demo_parts(DEMO)
    demo = next(d for d in v1_demos.list_demos() if d["id"] == DEMO)
    an = analysis_from(sess, parts)
    tbs = [build_timebase(eng, sid, parts, "orig", 1.0, 0, 0.0, work, f"audio/{SONG_ID}/orig"),
           build_timebase(eng, sid, parts, "night", 0.88, -2, 0.25, work, f"audio/{SONG_ID}/night")]
    old_rev = 0
    try:
        old_rev = int(json.loads((out / "bundle.json").read_text())["revision"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    drift = an["beat_tracker"]["max_offset_vs_written_s"]
    bundle = {
        "schema": 1, "revision": old_rev + 1, "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": "local-fallback", "sr": SR,
        "songs": [{
            "id": SONG_ID, "title": "Duet 流行小样（合成，无人声）", "title_en": "Duet pop demo (synth, no human voice)",
            "title_ascii": "Duet pop demo", "artist": "Duet project (original demo tune)", "origin": "builtin",
            "license": "Original work written for this project; synthesized on this Mac; no third-party audio",
            "license_url": "", "source_url": "host/duet_host/v1_demos.py (pop)", "attribution": "Duet project",
            "bpm": float(parts["bpm"]), "key": an["key"], "meter_assumed": "4/4",
            "excerpt_in_source": [0.0, round(parts["n_beats"] * 60.0 / parts["bpm"], 3)],
            "human_voice": False,
            "timebases": tbs, "analysis": an,
        }],
        "refs": [],
        "models": [
            {"id": "duet_hmm", "name": "Duet 1.0 chord HMM (v1_hmm)", "license": "project code; tables from bach, folk, pop909",
             "ran_on": "this Mac", "role_zh": "按拍子判断和弦，算张力", "role_en": "chords per beat and tension"},
            {"id": "v1_synth", "name": "Duet 1.0 synthesizers (v1_synth, v1_demos)", "license": "project code",
             "ran_on": "this Mac", "role_zh": "合成全部声音（这里没有真人声）", "role_en": "synthesizes every sound (no human voice here)"},
        ],
        "notes_zh": ["这是 Mac 本地的后备包：Colab 的结果还没同步过来。",
                     "里面没有任何真人歌声：所谓“人声”是合成器演奏的旋律。",
                     "雨声也是合成的，不是录音。",
                     f"所有文件都按谱面节拍（96 bpm）合成，彼此逐样本对齐；Duet 的节拍检测得到 {an['beat_tracker']['bpm_detected']} bpm，"
                     f"和谱面最大相差 {drift * 1000:.0f} ms。",
                     "这首小样没有副歌标记（chorus），页面会按“没有副歌”处理。"],
        "notes_en": ["This is the Mac's local fallback bundle: nothing from Colab has been synced yet.",
                     "There is no human singing in it: the 'vocals' are melody lines played by a synthesizer.",
                     "The rain is synthesized too, not a recording.",
                     f"Every file is synthesized on the written beat grid (96 bpm) and sample-aligned; Duet's beat "
                     f"tracker found {an['beat_tracker']['bpm_detected']} bpm, at most {drift * 1000:.0f} ms off the written grid.",
                     "This demo has no chorus marker; the page treats it as having none."],
    }
    (work / "bundle.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=1), encoding="utf-8")
    (work / "LICENSES.md").write_text(
        "# Licences of the local fallback bundle\n\nEverything here was synthesized on this Mac from the Duet 1.0 "
        "`pop` demo (an original tune written for the project, `host/duet_host/v1_demos.py`). No third-party audio, "
        "no samples, no human voice.\n", encoding="utf-8")
    (work / "DONE").write_text(bundle["created"] + "\n", encoding="utf-8")
    b, errs, warns = product_bundle.validate(work)
    if errs:
        print("VALIDATION FAILED (left in place for inspection):", work)
        for e in errs:
            print("  ", e)
        sys.exit(1)
    if out.exists():
        old = ROOT / "songs" / "_old" / f"{out.name}_{stamp}"
        old.parent.mkdir(parents=True, exist_ok=True)
        os.replace(out, old)
        print("previous bundle moved aside to", old)
    os.replace(work, out)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"bundle_local revision {bundle['revision']} written to {out} ({size / 1e6:.1f} MB, {time.time() - t0:.1f} s)")
    for tb in tbs:
        print(f"  timebase {tb['id']}: frames {tb['frames']} ({tb['duration_s']} s), gain {tb['gain_db']} dB, "
              f"worst vocal+acc peak {tb['pair_peak_dbfs_max']} dBFS")
        for k, v in tb["levels_measured"].items():
            print(f"    {k:32s} rms {v['rms_db']:7.2f} dB  lufs {v['lufs']:7.2f}  peak {v['peak_db']:6.2f} dB")
    print(f"  beat tracker {an['beat_tracker']}")
    print(f"  chords: {' '.join(c['name'] for c in an['chords'])}")
    if warns:
        print("  warnings:", warns)


if __name__ == "__main__":
    main()
