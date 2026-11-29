"""C3 stage library (runs on the duet3 Colab VM, CPU): analysis, piano + cello render, night version, export bundle.

Contract: PRODUCT_CONTRACT.md sections 3.3 and 4. The chord model is the project's own HMM (host/duet_host/v1_hmm.py,
decoded through v1_engine.Engine exactly as the /v1 page decodes an uploaded recording: v1_hmm.audio_loglik on the
per-beat chroma + bass rows, forward-backward + Viterbi with the trained transition tables, then v1_tension).

Layout on the VM:  /content/duet/duet_host/ (project modules, package import)  /content/duet/c3/ (this file, c3_run.py)
Every stage reads and writes under a root R (the Drive run root, or a local test root).
"""
from __future__ import annotations

import collections
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone

import numpy as np
import soundfile as sf

sys.path.insert(0, "/content/duet")
from duet_host import v1_analyze, v1_engine, v1_hmm, v1_synth  # noqa: E402
from duet_host.v1_theory import MAJOR, CT, chord_name, roman  # noqa: E402

SR = 44100
SR22 = 22050
SF_MAIN = "/usr/share/sounds/sf3/MuseScore_General_Full.sf3"
SF_FALLBACK = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
NIGHT_TEMPO, NIGHT_ST = 0.88, -2
FUNCTION = {0: "tonic", 1: "predominant", 2: "tonic", 3: "predominant", 4: "dominant", 5: "tonic", 6: "dominant"}
PC = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_ENGINE = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = v1_engine.Engine()
    return _ENGINE


# ---------------------------------------------------------------------------------------------------- audio io
def read(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        import librosa
        y = librosa.resample(y.T, orig_sr=sr, target_sr=SR).T.astype(np.float32)
    return y


def stereo(y):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        return np.stack([y, y], 1)
    if y.shape[1] == 1:
        return np.repeat(y, 2, 1)
    return y[:, :2]


def mono(y):
    y = np.asarray(y, dtype=np.float32)
    return y if y.ndim == 1 else y.mean(1)


def fit(y, n):
    """Pad with zeros / cut to exactly n frames."""
    if len(y) >= n:
        return y[:n]
    pad = np.zeros((n - len(y),) + y.shape[1:], dtype=y.dtype)
    return np.concatenate([y, pad], 0)


def fade(y, ms_in=0.0, ms_out=20.0):
    y = y.copy()
    for ms, head in ((ms_in, True), (ms_out, False)):
        m = int(SR * ms / 1000)
        if m <= 1 or m >= len(y):
            continue
        r = np.linspace(0, 1, m, dtype=np.float32)
        r = r[:, None] if y.ndim == 2 else r
        if head:
            y[:m] *= r
        else:
            y[-m:] *= r[::-1]
    return y


def write_wav(path, y):
    tmp = path + ".tmp.wav"
    sf.write(tmp, np.asarray(y, dtype=np.float32), SR, subtype="FLOAT")
    os.replace(tmp, path)


def to22(y):
    import librosa
    return librosa.resample(mono(y), orig_sr=SR, target_sr=SR22).astype(np.float32)


def lufs(y):
    import pyloudnorm
    y = stereo(y).astype(np.float64)
    v = pyloudnorm.Meter(SR).integrated_loudness(y)
    return float(v) if np.isfinite(v) else -70.0


def rms_db(y):
    y = np.asarray(y, dtype=np.float64)
    return float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12))


def peak_db(y):
    return float(20 * np.log10(np.max(np.abs(y)) + 1e-12))


def db(g):
    return 10 ** (g / 20.0)


# ---------------------------------------------------------------------------------------------------- analysis
def _triads24():
    T = np.zeros((24, 12))
    for r in range(12):
        for i in (0, 4, 7):
            T[r, (r + i) % 12] = 1
        for i in (0, 3, 7):
            T[12 + r, (r + i) % 12] = 1
    return T


def baseline_chords(rows_abs):
    """Plain chroma-template decode: per beat, cosine of the beat's chroma with 24 binary triads (12 major,
    12 minor), argmax. No key, no smoothing. -> list of (root_pc, quality) or None for silent beats."""
    T = _triads24()
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    out = []
    for r in rows_abs:
        n = np.linalg.norm(r)
        if n <= 0:
            out.append(None)
            continue
        j = int(np.argmax(T @ (r / n)))
        out.append((j % 12, "maj" if j < 12 else "min"))
    return out


def hmm_abs(z, tonic):
    root = (tonic + MAJOR[z]) % 12
    q = "maj" if z in (0, 3, 4) else ("min" if z in (1, 2, 5) else "dim")
    return root, q


def _onset_env_low(y22):
    import librosa
    S = np.abs(librosa.stft(y22, n_fft=2048, hop_length=512))
    freqs = librosa.fft_frequencies(sr=SR22, n_fft=2048)
    low = S[freqs < 200]
    env = np.maximum(0, np.diff(np.log1p(low.sum(0)), prepend=0))
    return env, librosa.frames_to_time(np.arange(len(env)), sr=SR22, hop_length=512)


def frame_rms_db(y, sr, hop=1024):
    y = mono(y).astype(np.float64)
    n = len(y) // hop
    if n == 0:
        return np.zeros(0), np.zeros(0)
    r = np.sqrt(np.mean(y[:n * hop].reshape(n, hop) ** 2, 1))
    return 20 * np.log10(r + 1e-9), (np.arange(n) + 0.5) * hop / sr


def analyse(R, sid, full=False):
    """Excerpt stems -> R/accompaniment/<sid>/analysis.json. Returns the analysis dict."""
    import librosa
    t0 = time.time()
    ex = f"{R}/stems/{sid}" if full else f"{R}/stems/{sid}/excerpt"
    mix, voc = read(f"{ex}/mix.wav"), read(f"{ex}/vocals.wav")
    bass, other = read(f"{ex}/bass.wav"), read(f"{ex}/other.wav")
    N = len(mix)
    assert len(voc) == len(bass) == len(other) == N, "excerpt stems differ in length"
    dur = N / SR
    y_mix, y_nod, y_voc = to22(mix), to22(bass + other), to22(voc)
    A = v1_analyze
    man = {}
    try:
        man = {s["id"]: s for s in json.load(open(f"{R}/stems/manifest.json")).get("songs", [])}.get(sid, {})
    except Exception:
        pass
    unacc = bool(man.get("unaccompanied")) or rms_db(bass + other) < rms_db(voc) - 30
    drift = None
    # beats from the full mix (drums help the tracker); chroma / bass from the drum-less, vocal-less stems
    beat_times, bpm = A._beat_grid(y_mix, SR22, len(y_mix) / SR22)
    # tuning: a recording off A440 (old tape demos often are) blurs every CQT bin the v1 modules use (their cqt calls
    # assume tuning 0). Measure it on the instrumental stems and pitch-shift the ANALYSIS copies onto the grid;
    # the render is later detuned by the same amount (pitch bend) so it sits in tune with the recording.
    tuning_voc = float(librosa.estimate_tuning(y=y_voc, sr=SR22))
    tuning = tuning_voc if unacc else float(librosa.estimate_tuning(y=y_nod, sr=SR22))
    if not unacc:
        # drift on the full mix: the bass+other estimate jumped across the +-50 cent wrap on a real song (0.43 vs -0.40
        # in neighbouring sixths) while the mix and the vocal agreed within 0.1 semitone
        n3 = len(y_mix) // 3
        a_, b_ = float(librosa.estimate_tuning(y=y_mix[:n3], sr=SR22)), float(librosa.estimate_tuning(y=y_mix[-n3:], sr=SR22))
        d_ = b_ - a_
        d_ = d_ - 1.0 if d_ > 0.5 else d_ + 1.0 if d_ < -0.5 else d_          # unwrap across +-50 cents
        drift = {"first_third_semitones": round(a_, 3), "last_third_semitones": round(b_, 3),
                 "drift_cents": round(100 * d_, 1),
                 "method": "librosa.estimate_tuning on the full mix, first vs last third of the excerpt (unwrapped at +-50 cents)"}
    if unacc:
        n3 = len(y_voc) // 3
        a_, b_ = float(librosa.estimate_tuning(y=y_voc[:n3], sr=SR22)), float(librosa.estimate_tuning(y=y_voc[-n3:], sr=SR22))
        d_ = b_ - a_
        d_ = d_ - 1.0 if d_ > 0.5 else d_ + 1.0 if d_ < -0.5 else d_          # unwrap across +-50 cents
        drift = {"first_third_semitones": round(a_, 3), "last_third_semitones": round(b_, 3),
                 "drift_cents": round(100 * d_, 1),
                 "method": "librosa.estimate_tuning on the vocal stem, first vs last third of the excerpt (wraps at +-50 cents)"}
    if abs(tuning) > 0.08:
        y_nod = librosa.effects.pitch_shift(y_nod, sr=SR22, n_steps=-tuning).astype(np.float32)
        y_voc = librosa.effects.pitch_shift(y_voc, sr=SR22, n_steps=-tuning).astype(np.float32)
    harm, perc = librosa.effects.hpss(y_nod)
    harm = harm.astype(np.float32)
    rows = A._beat_chroma(harm, SR22, beat_times)
    bass_rows, bass_ratio = A._beat_bass(harm, SR22, beat_times)
    # melody from the isolated vocal stem, gated by the vocal's own level (the tracker follows bleed in rests)
    mel = A._melody_from_audio(y_voc, SR22)
    vdb, vt = frame_rms_db(y_voc, SR22, 512)
    vthr = float(np.percentile(vdb, 95)) - 30.0 if len(vdb) else -60
    kept = []
    for n in mel:
        sel = (vt >= n["on"]) & (vt < n["off"])
        if sel.any() and float(np.median(vdb[sel])) > vthr:
            kept.append(n)
    mel = kept
    # octave sanity of the melody against C1's measured vocal median f0 (salience tracker starts at C3, biased up)
    octave_fix = 0
    f0m = man.get("vocal_median_f0_hz")
    if mel and isinstance(f0m, (int, float)) and f0m > 0:
        med = float(np.median([n["midi"] for n in mel]))
        diff = med - float(librosa.hz_to_midi(f0m))
        if abs(diff) > 8:
            octave_fix = -12 * int(round(diff / 12))
            mel = [dict(n, midi=n["midi"] + octave_fix) for n in mel]
    if unacc:
        rows = np.zeros_like(rows)        # bass + other are near-silent: no chroma evidence, melody only
        bass_rows, bass_ratio = np.zeros_like(bass_rows), np.zeros_like(bass_ratio)
    prof = rows.sum(0)
    prof = prof / prof.sum() if prof.sum() > 0 else prof
    mh = A._melody_hist(mel)
    if mh.sum() > 0:
        prof = prof + 0.5 * mh / mh.sum()
    tonic, mode, key_name, conf = A._key_from_profile(prof)
    scale_fit = None
    if unacc and mh.sum() > 0:
        tonic, mode, key_name, conf, scale_fit = modal_key(mel, mh)
    K = len(beat_times) - 1
    sk = {"id": A._hash(b"c3", y_nod.tobytes()), "source": {"kind": "audio", "name": sid, "note": "C3 stems"},
          "duration": round(dur, 4), "bpm": round(float(bpm), 3), "M": 4,
          "beat_times": [round(float(b), 5) for b in beat_times], "tonic": int(tonic), "mode": mode,
          "key_name": key_name, "key_confidence": round(conf, 4), "melody": A._finish_melody(mel, beat_times),
          "chroma": A._rel_rows(rows, tonic), "has_audio": True}
    sa = A.SkeletonAudio(audio=y_nod, harmonic=harm, percussive=perc.astype(np.float32), sr=SR22,
                         bass_chroma=bass_rows, bass_ratio=bass_ratio)
    E = engine()
    if unacc:
        # native mode of the model (V1 notes path, v1_engine.open_notes): melody time per beat and pc -> chords
        obs = v1_engine.NOTES_OBS_SCALE * v1_hmm.beat_obs([[n["b_on"], n["b_off"], (n["midi"] - tonic) % 12]
                                                            for n in sk["melody"]], K)
        ll = None
        rows_mel = np.roll(obs, tonic, axis=1)          # absolute pcs, for the baseline
    else:
        ll = E._audio_ll(sk, sa)
        obs = v1_engine.OBS_SCALE * np.asarray(sk["chroma"], dtype=float)
    # downbeat phase (4/4 assumed): low-band onset strength on the candidate downbeats + chord changes landing there
    env, et = _onset_env_low(y_mix) if not unacc else (
        librosa.onset.onset_strength(y=y_voc, sr=SR22, hop_length=512),
        librosa.frames_to_time(np.arange(len(librosa.onset.onset_strength(y=y_voc, sr=SR22, hop_length=512))), sr=SR22, hop_length=512))
    bt = np.asarray(beat_times)
    beat_on = np.array([env[(et >= bt[k] - 0.05) & (et < bt[k] + 0.07)].max(initial=0) for k in range(K)])
    scores, outs = {}, {}
    for p in range(4):
        out = E._finish_open(sk, None if unacc else sa, obs, p, 0.0, ll=ll)
        z = [c["z"] for c in out["harmony"]["chords"]]
        ch = np.array([k > 0 and z[k] != z[k - 1] for k in range(K)])
        pos = np.array([(k - p) % 4 for k in range(K)])
        on_db = beat_on[pos == 0].mean() / (beat_on.mean() + 1e-9) if (pos == 0).any() else 0
        chg = ch[pos == 0].sum() / max(1, ch.sum())
        scores[p] = float(on_db + 2.0 * chg)
        outs[p] = out
    pickup = max(scores, key=scores.get)
    harmony = outs[pickup]["harmony"]
    z = np.array([c["z"] for c in harmony["chords"]])
    pos = [(k - pickup) % 4 for k in range(K)]
    # baselines
    base = baseline_chords(rows_mel if unacc else rows)
    hm = [hmm_abs(int(v), tonic) for v in z]
    valid = [k for k in range(K) if base[k] is not None]
    agree = sum(1 for k in valid if base[k] == hm[k]) / max(1, len(valid))
    agree_root = sum(1 for k in valid if base[k][0] == hm[k][0]) / max(1, len(valid))
    em_ll = v1_hmm.obs_loglik(E.model, obs) if unacc else ll
    em_arg = em_ll.argmax(1)
    agree_em = float(np.mean(em_arg[obs.sum(1) > 0] == z[obs.sum(1) > 0])) if K and (obs.sum(1) > 0).any() else 0.0
    beats_with_melody = int((obs.sum(1) > 0).sum())
    # whole-pipeline check: v1_analyze.analyze_audio on the 44.1 kHz stereo full mix, as the /v1 page would do it
    sk_full, sa_full = A.analyze_audio(mix, SR, sid)
    full_x = E._finish_open(sk_full, sa_full, v1_engine.OBS_SCALE * np.asarray(sk_full["chroma"], dtype=float), 0, 0.0,
                          ll=E._audio_ll(sk_full, sa_full))
    bt_f = np.asarray(sk_full["beat_times"])
    zf = [c["z"] for c in full_x["harmony"]["chords"]]
    agree_full = []
    for k in range(K):
        mid = 0.5 * (bt[k] + bt[k + 1])
        j = int(np.clip(np.searchsorted(bt_f, mid) - 1, 0, len(zf) - 1)) if zf else 0
        if zf:
            agree_full.append(hmm_abs(zf[j], sk_full["tonic"]) == hm[k])
    # chord segments
    chords = []
    k = 0
    while k < K:
        j = k
        while j + 1 < K and z[j + 1] == z[k]:
            j += 1
        zz = int(z[k])
        chords.append({"t": round(float(bt[k]), 4), "dur": round(float(bt[j + 1] - bt[k]), 4), "name": chord_name(zz, tonic),
                       "roman": roman(zz), "function": FUNCTION[zz], "z": zz, "k0": k, "k1": j,
                       "p": round(float(np.mean([harmony["chords"][i]["p"] for i in range(k, j + 1)])), 3)})
        k = j + 1
    tension = [[round(float(bt[k]), 4), float(harmony["tension"][k])] for k in range(K)]
    melody = [{"t": n["on"], "dur": round(n["off"] - n["on"], 4), "midi": n["midi"]} for n in sk["melody"]]
    # phrases: split at rests longer than max(0.6 s, one beat)
    spb = 60.0 / bpm
    phrases, n0 = [], 0
    for i in range(1, len(melody) + 1):
        if i == len(melody) or melody[i]["t"] - (melody[i - 1]["t"] + melody[i - 1]["dur"]) > max(0.6, spb):
            if i - 1 >= n0:
                phrases.append({"t0": melody[n0]["t"], "t1": round(melody[i - 1]["t"] + melody[i - 1]["dur"], 4),
                                "n0": n0, "n1": i - 1})
            n0 = i
    downbeats = [round(float(bt[k]), 4) for k in range(K) if pos[k] == 0]
    chorus, chorus_score = choose_chorus(voc, mix, downbeats, dur, spb)
    an = {"schema": 1, "song_id": sid, "created": now_iso(), "frames": int(N), "sr": SR, "duration_s": round(dur, 4),
          "bpm": round(float(bpm), 2), "meter_assumed": "4/4 (assumed, not detected; downbeat phase chosen by low-band onsets + chord changes)",
          "pickup_beats": int(pickup), "downbeat_scores": scores,
          "key": key_name, "tonic_pc": int(tonic), "tonic_name": PC[tonic], "mode": mode,
          "key_confidence": round(conf, 4), "key_note": "minor keys are decoded in their relative major (V1 contract section 2)",
          "beats": [round(float(b), 4) for b in bt[:-1]], "beat_end": round(float(bt[-1]), 4), "downbeats": downbeats,
          "chords": chords,
          "chord_per_beat": [int(v) for v in z],
          "chord_method": ("duet v1_hmm (trained on bach+folk+pop909 tables) via v1_engine: audio_loglik chord-template "
                           "emission on per-beat chroma_cqt of HPSS-harmonic(bass+other) + bass-register rows, "
                           "forward-backward + Viterbi with the trained bar-position transitions; 7 diatonic triads only"),
          "chord_agreement_with_baseline": {
              "baseline": "plain chroma-template decode: per-beat cosine with 24 binary major/minor triads, argmax, no key, no smoothing",
              "beats_compared": len(valid), "same_root_and_quality": round(agree, 3), "same_root": round(agree_root, 3),
              "hmm_vs_own_emission_argmax": round(agree_em, 3),
              "hmm_on_stems_vs_v1_analyze_on_full_mix": round(float(np.mean(agree_full)), 3) if agree_full else None,
              "v1_analyze_full_mix_key": sk_full["key_name"], "v1_analyze_full_mix_bpm": sk_full["bpm"]},
          "tension": tension, "tension_method": "v1_tension.tension_curve, relative scale per song (v1_engine.relative_tension)",
          "melody": melody, "melody_method": "v1_analyze salience f0 on the isolated vocal stem, notes gated by the vocal stem level",
          "phrases": phrases, "phrases_note": "n1 is inclusive; split at rests > max(0.6 s, 1 beat)",
          "chorus": chorus, "chorus_method": chorus_score,
          "vocal_range_midi": [int(np.percentile([m["midi"] for m in melody], 5)), int(np.percentile([m["midi"] for m in melody], 95))] if melody else None,
          "seconds_to_analyse": round(time.time() - t0, 1)}
    an["unaccompanied"] = unacc
    if scale_fit:
        an["scale_fit"] = scale_fit
        an["key_note"] = ("modal key from the sung scale; chords are decoded in the parent major scale "
                          f"({scale_fit['best_scale_parent_major']}); roman numerals are relative to that parent major")
    if unacc:
        pz = [harmony["chords"][k]["p"] for k in range(K)]
        pm_ = [pz[k] for k in range(K) if obs[k].sum() > 0]
        an["chord_method"] = ("duet v1_hmm in its native mode (melody in, chords out; V1 notes path as v1_engine.open_notes): "
                              "per-beat melody time per pitch class from the vocal stem's notes (v1_hmm.beat_obs), the trained "
                              "melody emission table + bar-position transitions, forward-backward + Viterbi; key from the melody "
                              "alone; 7 diatonic triads only. The recording is unaccompanied: no chord was played, so these are "
                              "the model's harmonisation of the tune, not chords heard in the recording")
        an["chord_agreement_with_baseline"].update({
            "baseline": "plain melody-template decode: per beat, cosine of the sung pitch-class time with 24 binary major/minor triads, argmax, no key, no smoothing",
            "hmm_on_stems_vs_v1_analyze_on_full_mix": None,
            "note": "v1_analyze_full_mix_* = the /v1 audio path on the bare voice, for reference only"})
        an["chord_confidence"] = {"mean_posterior_of_chosen_chord_all_beats": round(float(np.mean(pz)), 3) if pz else None,
                                  "mean_posterior_on_beats_with_melody": round(float(np.mean(pm_)), 3) if pm_ else None,
                                  "share_beats_posterior_ge_0_6": round(float(np.mean(np.array(pz) >= 0.6)), 3) if pz else None,
                                  "beats_with_melody": beats_with_melody, "beats": K}
        an["tuning_method"] = "librosa.estimate_tuning on the vocal stem (unaccompanied); analysis copy pitch-shifted by -tuning; render pitch-bent by +tuning"
    an["tuning_drift"] = drift
    an["beat_chroma_abs"] = [[round(float(v), 5) for v in r] for r in rows]
    an["tuning_semitones"] = round(tuning, 3)
    an["tuning_vocals_semitones"] = round(tuning_voc, 3)
    an["tuning_method"] = an.get("tuning_method") or ("librosa.estimate_tuning on bass+other (and on vocals as a cross-check); analysis copies "
                           "pitch-shifted by -tuning when |tuning| > 0.08 semitone; renders pitch-bent by +tuning")
    seg_beats = [c["k1"] - c["k0"] + 1 for c in chords]
    an["chord_segment_beats_hist"] = {str(b): seg_beats.count(b) for b in sorted(set(seg_beats))}
    an["melody_octave_fix_semitones"] = octave_fix
    an["melody_octave_reference"] = ({"manifest_vocal_median_f0_hz": f0m,
                                      "melody_median_midi": float(np.median([m["midi"] for m in melody])) if melody else None}
                                     if f0m else "manifest has no vocal_median_f0_hz")
    warn = []
    mb = man.get("bpm")
    if isinstance(mb, (int, float)) and mb > 0:
        r = bpm / mb
        an["bpm_vs_manifest"] = round(r, 3)
        if abs(r - 2) < 0.15 or abs(r - 0.5) < 0.08:
            warn.append(f"beat tracker tempo {bpm:.1f} is an octave from C1's {mb:.1f} bpm")
    if drift and abs(drift["drift_cents"]) > 20:
        warn.append(f"the unaccompanied singer drifts {drift['drift_cents']:+.0f} cents from the first to the last third "
                    "of the excerpt; the piano is bent to the average tuning, so it is up to that far off at the ends")
    if agree < 0.5:
        warn.append(f"HMM chords and the plain template decode agree on only {agree:.0%} of beats (same root {agree_root:.0%}); "
                    "the chord sequence is uncertain on this recording")
    if not melody:
        warn.append("no vocal melody notes found")
    an["warnings"] = warn
    out_dir = f"{R}/accompaniment/{sid}/full" if full else f"{R}/accompaniment/{sid}"
    os.makedirs(out_dir, exist_ok=True)
    atomic_json(f"{out_dir}/analysis.json", an)
    return an


MODE_NAMES = ("Ionian (major)", "Dorian", "Phrygian", "Lydian", "Mixolydian", "Aeolian (minor)", "Locrian")


def modal_key(mel, mh):
    """Best seven-note diatonic scale for the sung pitch classes (duration-weighted, tuning-corrected): the share of
    sung time inside each of the 12 major-scale rotations; the HMM's tonic = that scale's major tonic (the model
    knows major keys only; any mode is decoded in its parent major, as V1 maps minor to relative major). The modal
    centre = the pitch class that ends the most phrases (duration-weighted last notes), tie -> most sung pc of the scale."""
    w = np.asarray(mh, dtype=float)
    w = w / w.sum()
    fits = []
    for t in range(12):
        fits.append(float(sum(w[(t + d) % 12] for d in MAJOR)))
    order = np.argsort(fits)[::-1]
    t = int(order[0])
    scale = [(t + d) % 12 for d in MAJOR]
    # phrase ends: notes followed by a rest > 0.6 s or the end
    ends = collections.Counter()
    for i, n in enumerate(mel):
        nxt = mel[i + 1]["on"] if i + 1 < len(mel) else 1e9
        if nxt - n["off"] > 0.6 and n["midi"] % 12 in scale:
            ends[n["midi"] % 12] += n["off"] - n["on"]
    tot_end = sum(ends.values()) or 1.0
    cscore = {p: float(w[p]) + ends.get(p, 0.0) / tot_end for p in scale}      # time share + phrase-end share
    ranked = sorted(cscore, key=cscore.get, reverse=True)
    centre = ranked[0]
    centre_clear = cscore[ranked[0]] >= 1.25 * cscore[ranked[1]]
    deg = scale.index(centre)
    if deg == 6:
        centre_clear = False          # a Locrian centre is almost never a real tonic: report the scale only
    mode_name = MODE_NAMES[deg]
    margin = fits[t] - fits[int(order[1])]
    if centre_clear:
        name = f"{PC[centre]} {mode_name.split(' ')[0] if deg not in (0, 5) else ('major' if deg == 0 else 'minor')}"
    else:
        name = f"{PC[t]} major scale (modal, centre unclear)"
    info = {"method": "share of duration-weighted sung pitch-class time inside each of the 12 diatonic (major-scale) "
                      "rotations; modal centre = pitch class ending the most phrases",
            "best_scale_parent_major": PC[t] + " major scale", "fit_share_in_scale": round(fits[t], 3),
            "runner_up": PC[int(order[1])] + " major scale", "runner_up_share": round(fits[int(order[1])], 3),
            "margin": round(margin, 3), "centre": PC[centre] if centre_clear else None, "centre_clear": centre_clear,
            "mode": mode_name if centre_clear else None,
            "centre_candidates": {PC[p]: round(cscore[p], 3) for p in ranked[:4]},
            "mode_if_centre": {PC[p]: MODE_NAMES[scale.index(p)] for p in ranked[:3]},
            "phrase_end_weights": {PC[k]: round(v, 2) for k, v in ends.most_common(5)},
            "pc_time_share": {PC[i]: round(float(w[i]), 3) for i in range(12)}}
    return t, ("minor" if (deg == 5 and centre_clear) else "major" if (deg == 0 and centre_clear) else "modal"), name, round(margin, 3), info


def choose_chorus(voc, mix, downbeats, dur, spb):
    """15..30 s window snapped to bars, maximising vocal level + mix level and the share of sung frames."""
    if len(downbeats) < 2:
        return None, "none: fewer than 2 bars"
    bar = 4 * spb
    nbars = int(np.clip(round(22.0 / bar), math.ceil(15.0 / bar), math.floor(30.0 / bar)))
    vdb, t = frame_rms_db(voc, SR)
    mdb, _ = frame_rms_db(mix, SR)
    thr = np.percentile(vdb, 95) - 25
    best, bs = None, -1e9
    for i, d0 in enumerate(downbeats):
        d1 = d0 + nbars * bar
        if d1 > dur + 0.01:
            break
        sel = (t >= d0) & (t < d1)
        if not sel.any():
            continue
        sung = float(np.mean(vdb[sel] > thr))
        s = float(np.mean(np.maximum(vdb[sel], thr))) + 0.5 * float(np.mean(mdb[sel])) + 10.0 * sung
        if s > bs:
            bs, best = s, [round(d0, 3), round(min(d1, dur), 3)]
    return best, (f"{nbars}-bar window ({nbars * bar:.1f} s) starting on a downbeat with the highest vocal level + "
                  "0.5 x mix level + 10 x sung-frame share; level-based, not repetition-based")


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def write_marker(path, obj=None):
    atomic_json(path, obj or {"time": now_iso()})


# ---------------------------------------------------------------------------------------------------- arrangement
def chord_pcs(z, tonic):
    return sorted({(tonic + p) % 12 for p in CT[z]})


def note_in(pc, lo, hi, near):
    """MIDI note with pitch class pc in [lo, hi] nearest to `near`."""
    cands = [m for m in range(lo, hi + 1) if m % 12 == pc]
    return min(cands, key=lambda m: abs(m - near)) if cands else None


def voicings(pcs, lo, hi):
    """Close-position triads (3 notes, span <= 12) inside [lo, hi]."""
    out = []
    for b in range(lo, hi + 1):
        if b % 12 not in pcs:
            continue
        v = [b]
        m = b
        while len(v) < 3:
            m += 1
            if m % 12 in pcs and m % 12 not in [x % 12 for x in v]:
                v.append(m)
            if m - b > 12:
                break
        if len(v) == 3 and v[-1] <= hi:
            out.append(v)
    return out


def melody_range(melody, t0, t1):
    ms = [n["midi"] for n in melody if n["t"] < t1 and n["t"] + n["dur"] > t0]
    return (min(ms), max(ms)) if ms else None


def arrange(an, tempo_ratio=1.0, semitones=0, night=False, seed=0):
    """Analysis -> pretty_midi.PrettyMIDI (piano ch0 program 0, cello ch1 program 42) in the target timebase.
    Returns (pm, events) where events lists every note for the checks."""
    import pretty_midi
    rng = np.random.default_rng(seed)
    tr = float(tempo_ratio)
    bt = np.array(an["beats"] + [an["beat_end"]]) / tr
    K = len(bt) - 1
    tonic = (an["tonic_pc"] + semitones) % 12
    zb = an["chord_per_beat"]
    pick = an["pickup_beats"]
    pos = [(k - pick) % 4 for k in range(K)]
    tens = [v for _, v in an["tension"]]
    melody = [dict(n, t=n["t"] / tr, dur=n["dur"] / tr, midi=n["midi"] + semitones) for n in an["melody"]]
    gmed = int(np.median([n["midi"] for n in melody])) if melody else 64
    # section energy per beat from the analysis (mix level stored at render time by caller) -> velocity base
    energy = np.asarray(an.get("_beat_energy", np.zeros(K)), dtype=float)
    if energy.size != K:
        energy = np.zeros(K)
    e_lo, e_hi = (np.percentile(energy, 10), np.percentile(energy, 90)) if K else (0, 1)
    en = np.clip((energy - e_lo) / max(1e-6, e_hi - e_lo), 0, 1)
    pm = pretty_midi.PrettyMIDI(resolution=960, initial_tempo=120)
    piano = pretty_midi.Instrument(program=0, name="piano")
    cello = pretty_midi.Instrument(program=42, name="cello")
    events = []
    hum = 0.007 if not night else 0.010

    def jit():
        return float(np.clip(rng.normal(0, hum), -2.2 * hum, 2.2 * hum))

    def add(inst, midi, t_on, t_off, vel, role, k):
        vel = int(np.clip(round(vel), 12, 112))
        t_on = max(0.0, t_on)
        if t_off - t_on < 0.03:
            return
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=int(midi), start=t_on, end=t_off))
        events.append({"role": role, "midi": int(midi), "t": t_on, "end": t_off, "vel": vel, "k": k})

    # chord change beats
    seg_start = [k for k in range(K) if k == 0 or zb[k] != zb[k - 1]]
    seg_end = {s: (seg_start[i + 1] if i + 1 < len(seg_start) else K) for i, s in enumerate(seg_start)}
    prev_v = None
    prev_cello = None
    third_log = []
    seg_by_k0 = {c["k0"]: c for c in an["chords"]}
    played = [chord_pcs(zb[k], tonic) for k in range(K)]
    for s in seg_start:
        e = seg_end[s]
        z = zb[s]
        pcs = chord_pcs(z, tonic)
        root = (tonic + MAJOR[z]) % 12
        t_s, t_e = bt[s], bt[e]
        # ---- piano voicing: clear of the vocal melody sounding in this segment
        rng_m = melody_range(melody, t_s, t_e) or (gmed - 2, gmed + 2)
        lo_m, hi_m = rng_m
        if lo_m - 3 >= 57:
            lo, hi = 50, min(lo_m - 3, 69)
        elif hi_m + 3 <= 70:
            lo, hi = max(hi_m + 3, 55), 79
        else:
            lo, hi = 48, max(57, lo_m - 3)
        # third from the evidence (an["chords"][...]["third"], see third_evidence): major / minor triad on the HMM root,
        # or "open" = root-fifth-octave without a third where the recording does not state the third clearly
        seg = seg_by_k0.get(s, {})
        mode3 = seg.get("third", "hmm")
        fifth = (root + 6) % 12 if (z == 6 and mode3 in ("hmm", "minor")) else (root + 7) % 12
        if mode3 == "major":
            pcs = sorted({root, (root + 4) % 12, fifth})
        elif mode3 == "minor" and z != 6:
            pcs = sorted({root, (root + 3) % 12, fifth})
        if mode3 == "open":
            pcs = sorted({root, fifth})
            cands = []
            for b in range(lo, hi + 1):
                if b % 12 == root and b + 12 <= hi + 3:
                    cands.append([b, b + (fifth - root) % 12, b + 12])
                if b % 12 == fifth and b + 12 <= hi + 3:
                    cands.append([b, b + (root - fifth) % 12, b + 12])
            cands = cands or [[m, m + 7, m + 12] for m in [note_in(root, 50, 61, 55)]]
        else:
            cands = voicings(pcs, lo, hi) or voicings(pcs, 48, 72)
        third_log.append({"t": round(float(t_s), 2), "chord": seg.get("name", chord_name(z, tonic)), "third": mode3})
        for kk in range(s, e):
            played[kk] = list(pcs)
        target = prev_v if prev_v else [lo + 4, lo + 8, lo + 11]
        v = min(cands, key=lambda c: sum(abs(a - b) for a, b in zip(c, target)) + 0.2 * abs(np.mean(c) - (lo + hi) / 2))
        prev_v = v
        lh_root = note_in(root, 38, 50, 44)
        lh_fifth = note_in((root + 7) % 12, lh_root + 5, lh_root + 9, lh_root + 7) if lh_root else None
        # pedal: lift just before the new chord, press again 60 ms after its attack
        piano.control_changes.append(pretty_midi.ControlChange(64, 0, max(0.0, t_s - 0.015)))
        piano.control_changes.append(pretty_midi.ControlChange(64, 110, t_s + 0.06))
        # ---- piano pattern on the eighth grid
        for k in range(s, e):
            b0, b1 = bt[k], bt[k + 1]
            half = 0.5 * (b1 - b0)
            ek = en[k]
            base = 46 + 26 * ek if not night else 38 + 18 * ek
            busy = (not night) and (tens[k] > 0.45 or ek > 0.6)
            for h in (0, 1):
                slot = 2 * pos[k] + h
                t = b0 + h * half
                t_end = t_e - 0.02
                first = (k == s and h == 0)
                if first or slot == 0:
                    add(piano, lh_root, t + jit(), t_end, base + 6 + rng.normal(0, 3), "piano_lh", k)
                elif slot == 4 and lh_fifth and not night:
                    add(piano, lh_fifth, t + jit(), t_end, base - 4 + rng.normal(0, 3), "piano_lh", k)
                if night:
                    if slot in (2, 6) or (first and slot != 0):
                        notes = v if slot == 2 or first else v[1:]
                        for i, m in enumerate(notes):            # gently rolled
                            add(piano, m, t + 0.028 * i + jit(), t_end, base - 2 * i + rng.normal(0, 3), "piano_rh", k)
                    continue
                pat = {1: [0], 2: [1], 3: [2], 5: [1], 6: [2], 7: [1]} if busy else {1: [0], 2: [1], 3: [2], 6: [1, 2]}
                if slot in pat:
                    for i in pat[slot]:
                        acc = -4 if h else 0
                        add(piano, v[i], t + jit(), min(t_end, t + 4 * half), base - 6 + acc + rng.normal(0, 4), "piano_rh", k)
        # ---- cello: long root notes, re-bowed every bar of a long chord, with expression swells
        k = s
        while k < e:
            k2 = min(e, k + 4 if (e - k) > 5 else e)
            t_on, t_off = bt[k] + 0.02 + jit(), bt[k2] - 0.03
            if prev_cello is not None and prev_cello % 12 == root:
                m = prev_cello
            else:
                m = note_in(root, 36, 55, prev_cello if prev_cello else 45)
            prev_cello = m
            vel = (52 + 22 * en[k]) if not night else (46 + 14 * en[k])
            add(cello, m, t_on, t_off, vel, "cello", k)
            # swell: 64 -> 104 at 45 % -> 76 at the end
            d = t_off - t_on
            for j in range(11):
                x = j / 10
                val = 64 + 40 * math.sin(math.pi * min(1, x / 0.9)) * (1 - 0.3 * x)
                cello.control_changes.append(pretty_midi.ControlChange(11, int(np.clip(val, 0, 127)), t_on + x * d))
            k = k2
    tun = float(an.get("tuning_semitones", 0.0)) if abs(float(an.get("tuning_semitones", 0.0))) > 0.08 else 0.0
    for inst, vol, pan, rev in ((piano, 100, 56, 50), (cello, 84, 74, 64)):
        # pitch-bend range 2 semitones (RPN 0), then a fixed bend = the recording's tuning offset
        for cc, v in ((101, 0), (100, 0), (6, 2), (38, 0)):
            inst.control_changes.insert(0, pretty_midi.ControlChange(cc, v, 0.0))
        inst.pitch_bends.append(pretty_midi.PitchBend(int(np.clip(round(tun / 2.0 * 8192), -8192, 8191)), 0.0))
        inst.control_changes.insert(0, pretty_midi.ControlChange(7, vol, 0.0))
        inst.control_changes.insert(0, pretty_midi.ControlChange(10, pan, 0.0))
        inst.control_changes.insert(0, pretty_midi.ControlChange(91, rev if not night else rev + 20, 0.0))
        inst.control_changes.insert(0, pretty_midi.ControlChange(93, 0, 0.0))
        inst.control_changes.sort(key=lambda c: c.time)
    pm.instruments = [piano, cello]
    pm._third_log = third_log
    pm._played = played
    for e in events:
        e["pcs"] = played[e["k"]]
    return pm, events


THIRD_MIN = 1.5          # chroma: maj3 / min3 energy ratio (or its inverse) needed to call the third clear
VOCAL_MIN_S, VOCAL_RATIO = 0.2, 2.0


def third_evidence(an):
    """Per HMM chord: evidence for the major vs the minor third above the HMM's root, from the tuning-corrected
    chroma of bass+other (beat_chroma_abs) and from the vocal melody notes inside the chord. Sets on every chord
    "third" (major | minor | open), "hmm_name", and "name" = the played chord; returns the summary."""
    tonic = an["tonic_pc"]
    ch = np.asarray(an.get("beat_chroma_abs") or [], dtype=float)
    out = []
    for c in an["chords"]:
        z = c["z"]
        root = (tonic + MAJOR[z]) % 12
        M3, m3 = (root + 4) % 12, (root + 3) % 12
        hmm_q = "major" if z in (0, 3, 4) else "minor"          # vii° has a minor third
        r = ch[c["k0"]:c["k1"] + 1].sum(0) if len(ch) > c["k1"] else np.zeros(12)
        cr = float(r[M3] / (r[m3] + 1e-9)) if r.sum() > 0 else 1.0
        chroma_ev = "major" if cr >= THIRD_MIN else "minor" if cr <= 1 / THIRD_MIN else "unclear"
        t0, t1 = c["t"], c["t"] + c["dur"]
        vM = sum(max(0.0, min(t1, n["t"] + n["dur"]) - max(t0, n["t"])) for n in an["melody"] if n["midi"] % 12 == M3)
        vm = sum(max(0.0, min(t1, n["t"] + n["dur"]) - max(t0, n["t"])) for n in an["melody"] if n["midi"] % 12 == m3)
        vocal_ev = ("major" if vM >= VOCAL_MIN_S and vM >= VOCAL_RATIO * vm else
                    "minor" if vm >= VOCAL_MIN_S and vm >= VOCAL_RATIO * vM else "unclear")
        evs = {chroma_ev, vocal_ev} - {"unclear"}
        ev = evs.pop() if len(evs) == 1 else ("conflict" if len(evs) == 2 else "unclear")
        played = ev if ev in ("major", "minor") else "open"
        if z == 6 and played == "minor":
            played = "hmm"                                       # keep the diminished triad
        c["hmm_name"] = c.get("hmm_name", c["name"])
        c["hmm_quality"] = hmm_q
        c["third"] = "minor" if played == "hmm" else played
        c["third_evidence"] = {"chroma_maj3_over_min3": round(cr, 2), "chroma": chroma_ev,
                               "vocal_s_maj3": round(vM, 2), "vocal_s_min3": round(vm, 2), "vocal": vocal_ev, "combined": ev}
        c["overrides_hmm"] = played in ("major", "minor") and played != hmm_q
        if c["overrides_hmm"]:
            c["name"] = PC[root] + ("" if played == "major" else "m")
        else:
            c["name"] = c["hmm_name"]
        if played == "hmm":
            c["third"] = "minor"
        out.append(c)
    n = len(out)
    summ = {"rule": (f"per HMM chord, major vs minor third above the HMM root. Chroma of bass+other (tuning-corrected): "
                     f"clear if maj3/min3 >= {THIRD_MIN} or <= 1/{THIRD_MIN}. Vocal melody inside the chord: clear if one "
                     f"third is sung >= {VOCAL_MIN_S} s and >= {VOCAL_RATIO}x the other. Played third = the clear answer when "
                     "the two sources do not contradict each other; otherwise the chord is voiced without a third"),
            "chords": n,
            "clear_major": sum(1 for c in out if c["third_evidence"]["combined"] == "major"),
            "clear_minor": sum(1 for c in out if c["third_evidence"]["combined"] == "minor"),
            "unclear": sum(1 for c in out if c["third_evidence"]["combined"] == "unclear"),
            "conflict_chroma_vs_vocal": sum(1 for c in out if c["third_evidence"]["combined"] == "conflict"),
            "clear_and_contradicting_hmm": sum(1 for c in out if c["overrides_hmm"]),
            "clear_and_agreeing_with_hmm": sum(1 for c in out if c["third_evidence"]["combined"] in ("major", "minor") and not c["overrides_hmm"]),
            "played_without_third": sum(1 for c in out if c["third"] == "open"),
            "chroma_clear": sum(1 for c in out if c["third_evidence"]["chroma"] != "unclear"),
            "vocal_clear": sum(1 for c in out if c["third_evidence"]["vocal"] != "unclear"),
            "beats_without_third": sum(c["k1"] - c["k0"] + 1 for c in out if c["third"] == "open"),
            "beats_overriding_hmm": sum(c["k1"] - c["k0"] + 1 for c in out if c["overrides_hmm"])}
    an["third_evidence"] = summ
    return summ


def beat_energy(an, mix):
    """Mix level (dB) per beat, stored into the analysis for the arrangement's dynamics."""
    bt = np.array(an["beats"] + [an["beat_end"]])
    y = mono(mix)
    out = []
    for k in range(len(bt) - 1):
        a, b = int(bt[k] * SR), int(bt[k + 1] * SR)
        out.append(rms_db(y[a:max(a + 1, b)]))
    return out


def fluidsynth_render(mid_path, wav_path, sf_path, night=False):
    cmd = ["fluidsynth", "-ni", "-q", "-g", "0.5", "-r", str(SR), "-O", "float", "-T", "wav", "-F", wav_path,
           "-o", "synth.reverb.active=1", "-o", f"synth.reverb.room-size={0.72 if night else 0.6}",
           "-o", "synth.reverb.damp=0.45", "-o", "synth.reverb.width=0.9", "-o", f"synth.reverb.level={0.75 if night else 0.6}",
           "-o", "synth.chorus.active=0", "-o", "synth.polyphony=256", sf_path, mid_path]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if r.returncode != 0 or not os.path.exists(wav_path):
        raise RuntimeError("fluidsynth failed: " + r.stderr[-800:])


def render_piano_cello(an, n_out, target, out_wav, work, tempo_ratio=1.0, semitones=0, night=False, sf_path=None,
                       vocal_ref=None, offset_lu=None):
    """Arrange + render + align + loudness-match to `target` (stereo array). Returns (audio, metrics)."""
    import pretty_midi  # noqa: F401
    sf_path = sf_path or (SF_MAIN if os.path.exists(SF_MAIN) else SF_FALLBACK)
    os.makedirs(work, exist_ok=True)
    pm, events = arrange(an, tempo_ratio, semitones, night)
    tag = "night" if night else "orig"
    mid = f"{work}/piano_cello_{tag}.mid"
    pm.write(mid)
    raw = f"{work}/piano_cello_{tag}_raw.wav"
    t0 = time.time()
    fluidsynth_render(mid, raw, sf_path, night)
    y = stereo(read(raw))
    if float(np.max(np.abs(y))) < 1e-3 and sf_path != SF_FALLBACK:
        log("render nearly silent with", sf_path, "-> fallback", SF_FALLBACK)
        sf_path = SF_FALLBACK
        fluidsynth_render(mid, raw, sf_path, night)
        y = stereo(read(raw))
    if float(np.max(np.abs(y))) < 1e-3:
        raise RuntimeError(f"fluidsynth render is silent (peak {np.max(np.abs(y)):.2e}) with {sf_path}")
    # alignment: fluidsynth output starts at MIDI time 0; measure the first-attack offset against the first note
    first = min(e["t"] for e in events)
    off_ms = measure_offset_ms(y, first)
    y = fade(fit(y, n_out), 0, 30)
    if night:
        y = warm_tilt(y)
    if vocal_ref is None:
        y, eq = match_eq(y, target)
        tgt_l = lufs(target)
    else:
        # unaccompanied: no bass + other to match; loudness = vocal loudness + offset_lu (rule in the metrics)
        eq = None
        target = stereo(vocal_ref)
        tgt_l = lufs(target) + offset_lu
    g = tgt_l - lufs(y)
    y = (y * db(g)).astype(np.float32)
    met = {"soundfont": os.path.basename(sf_path), "seconds_to_render": round(time.time() - t0, 1),
           "first_attack_offset_ms": off_ms, "loudness_lufs": round(lufs(y), 2), "target_lufs": round(tgt_l, 2),
           "peak_dbfs": round(peak_db(y), 2), "n_notes": len(events)}
    met["eq_toward_bass_plus_other_db"] = eq
    tl = getattr(pm, "_third_log", [])
    met["third_check"] = {"rule": "third played only where third_evidence is clear (analysis.json third_evidence)",
                          "segments": len(tl), "third_omitted": sum(1 for x in tl if x["third"] == "open"),
                          "played_major": sum(1 for x in tl if x["third"] == "major"),
                          "played_minor": sum(1 for x in tl if x["third"] == "minor")}
    met.update(check_render(y, an, events, target, tempo_ratio, semitones))
    met.update(check_against_recording(y, target, an, tempo_ratio, semitones))
    import librosa
    met["tuning_render_semitones"] = round(float(librosa.estimate_tuning(y=to22(y), sr=SR22)), 3)
    met["tuning_target_semitones"] = round(float(librosa.estimate_tuning(y=to22(target), sr=SR22)), 3)
    if vocal_ref is not None:
        met = {k.replace("bass_plus_other", "vocal"): v for k, v in met.items()}
        met.pop("spectral_balance_db", None)
        met["loudness_rule"] = (f"unaccompanied song: piano_cello integrated loudness = vocal loudness {offset_lu:+.2f} LU, "
                                "the offset of bass+other below the vocal measured on the accompanied songs of this run")
    write_wav(out_wav, y)
    return y, met


def backing_offset_lu(R):
    """Mean (LUFS of bass+other) - (LUFS of vocals) over the accompanied, non-rejected manifest songs; -3.0 if none."""
    vals = []
    try:
        songs = json.load(open(f"{R}/stems/manifest.json")).get("songs", [])
    except Exception:
        songs = []
    for s in songs:
        sid = s.get("id")
        ex = f"{R}/stems/{sid}/excerpt"
        if s.get("unaccompanied") or os.path.exists(f"{R}/stems/{sid}/REJECTED") or not os.path.exists(f"{ex}/vocals.wav"):
            continue
        try:
            vals.append(lufs(read(f"{ex}/bass.wav") + read(f"{ex}/other.wav")) - lufs(read(f"{ex}/vocals.wav")))
        except Exception:
            pass
    return (round(float(np.mean(vals)), 2), len(vals)) if vals else (-3.0, 0)


def onset_env(y, hop=256):
    import librosa
    return librosa.onset.onset_strength(y=to22(y), sr=SR22, hop_length=hop)


def xcorr_lag_ms(a, b, max_ms=300, hop=256):
    """Lag of b against a (ms; positive = b later) by onset-envelope cross-correlation."""
    ea, eb = onset_env(a, hop), onset_env(b, hop)
    n = min(len(ea), len(eb))
    ea, eb = ea[:n] - ea[:n].mean(), eb[:n] - eb[:n].mean()
    L = int(max_ms / 1000 * SR22 / hop)
    best, bv = 0, -1e18
    for lag in range(-L, L + 1):
        v = float(np.dot(ea[max(0, -lag):n - max(0, lag)], eb[max(0, lag):n - max(0, -lag)]))
        if v > bv:
            bv, best = v, lag
    return round(best * hop / SR22 * 1000, 1)


def check_against_recording(y, target, an, tempo_ratio, semitones):
    """Checks against the recording itself, not against our own analysis: onset-envelope lag of the render against
    bass + other, per-beat chroma cosine of the render against bass + other, sung time a semitone from a chord tone."""
    import librosa
    tr = tempo_ratio
    bt = np.array(an["beats"] + [an["beat_end"]]) / tr
    lag = xcorr_lag_ms(target, y)
    C1 = librosa.feature.chroma_cqt(y=to22(y), sr=SR22, hop_length=512)
    C2 = librosa.feature.chroma_cqt(y=to22(target), sr=SR22, hop_length=512)
    ft = librosa.frames_to_time(np.arange(min(C1.shape[1], C2.shape[1])), sr=SR22, hop_length=512)
    cos, cos_shift = [], []
    for k in range(len(bt) - 1):
        sel = (ft >= bt[k]) & (ft < bt[k + 1])
        if not sel.any():
            continue
        a, b = C1[:, :len(ft)][:, sel].mean(1), C2[:, :len(ft)][:, sel].mean(1)
        if np.linalg.norm(a) > 0 and np.linalg.norm(b) > 0:
            cos.append(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
            b2 = np.roll(b, 5)                     # chance level: the same recording a fourth away
            cos_shift.append(float(a @ b2 / np.linalg.norm(a) / np.linalg.norm(b2)))
    tonic = (an["tonic_pc"] + semitones) % 12
    zb = an["chord_per_beat"]
    sung, clash = 0.0, 0.0
    for n in an["melody"]:
        t0, t1 = n["t"] / tr, (n["t"] + n["dur"]) / tr
        k = int(np.clip(np.searchsorted(bt, 0.5 * (t0 + t1)) - 1, 0, len(zb) - 1))
        pcs = chord_pcs(zb[k], tonic)
        pc = (n["midi"] + semitones) % 12
        d = min(min((pc - p) % 12, (p - pc) % 12) for p in pcs)
        sung += t1 - t0
        clash += (t1 - t0) * (d == 1 and pc not in [(tonic + m) % 12 for m in MAJOR])
    return {"lag_vs_bass_plus_other_ms": lag,
            "beat_chroma_cosine_vs_bass_plus_other": round(float(np.mean(cos)), 3) if cos else None,
            "beat_chroma_cosine_chance_level_fourth_shift": round(float(np.mean(cos_shift)), 3) if cos_shift else None,
            "sung_time_semitone_off_chord_and_out_of_key": round(clash / max(1e-9, sung), 3)}


def measure_offset_ms(y, first_note_t):
    m = np.abs(mono(y))
    thr = 0.05 * m.max() if m.max() > 0 else 1
    idx = np.argmax(m > thr)
    return round(1000 * (idx / SR - first_note_t), 1)


def check_render(y, an, events, target, tempo_ratio, semitones):
    """Measured checks: onsets on the beat grid, chord agreement of the rendered audio, MIDI notes outside the beat's
    chord, register overlap with the vocal melody, spectral balance against bass + other."""
    import librosa
    tr = tempo_ratio
    bt = np.array(an["beats"] + [an["beat_end"]]) / tr
    tonic = (an["tonic_pc"] + semitones) % 12
    zb = an["chord_per_beat"]
    grid = np.sort(np.concatenate([bt, 0.5 * (bt[:-1] + bt[1:])]))
    y22 = to22(y)
    ons = librosa.onset.onset_detect(y=y22, sr=SR22, hop_length=256, units="time", backtrack=False)
    dist = np.array([np.min(np.abs(grid - o)) for o in ons]) if len(ons) else np.zeros(0)
    # MIDI-level: onset deviation from the eighth grid (humanisation) and chord-tone membership
    md = np.array([np.min(np.abs(grid - e["t"])) for e in events if not (e["role"] == "piano_rh" and False)])
    outside = sum(1 for e in events if (e["midi"] % 12) not in e.get("pcs", chord_pcs(zb[e["k"]], tonic)))
    played = {}
    for e in events:
        played[e["k"]] = e.get("pcs", chord_pcs(zb[e["k"]], tonic))
    # audio chord agreement: chroma of the render per beat vs the 7 diatonic triads
    C = librosa.feature.chroma_cqt(y=y22, sr=SR22, hop_length=512)
    ft = librosa.frames_to_time(np.arange(C.shape[1]), sr=SR22, hop_length=512)
    tmpl = np.zeros((7, 12))
    for z in range(7):
        for p in chord_pcs(z, tonic):
            tmpl[z, p] = 1
    hits, tot = 0, 0
    for k in range(len(bt) - 1):
        sel = (ft >= bt[k]) & (ft < bt[k + 1])
        if not sel.any():
            continue
        r = C[:, sel].mean(1)
        tot += 1
        pcs_k = played.get(k, chord_pcs(zb[k], tonic))
        hits += int(r[pcs_k].sum() / (r.sum() + 1e-12) >= 0.5)
    # register vs vocal melody
    mel = [dict(n, t=n["t"] / tr, dur=n["dur"] / tr, midi=n["midi"] + semitones) for n in an["melody"]]
    close, total_t = 0.0, 0.0
    for e in events:
        if not e["role"].startswith("piano"):
            continue
        d = e["end"] - e["t"]
        total_t += d
        for n in mel:
            ov = min(e["end"], n["t"] + n["dur"]) - max(e["t"], n["t"])
            if ov > 0 and abs(n["midi"] - e["midi"]) <= 2:
                close += ov
    # spectral balance
    bands = [20, 150, 400, 1000, 2500, 6000, 16000]

    def bal(x):
        f, P = welch_mono(x)
        e = np.array([P[(f >= a) & (f < b)].sum() for a, b in zip(bands[:-1], bands[1:])])
        return 10 * np.log10(e / e.sum() + 1e-12)
    bt_, br_ = bal(y), bal(target)
    return {"onsets_detected": int(len(ons)),
            "onsets_within_35ms_of_eighth_grid": round(float(np.mean(dist <= 0.035)), 3) if len(dist) else None,
            "onset_grid_median_abs_ms": round(1000 * float(np.median(dist)), 1) if len(dist) else None,
            "midi_onset_humanise_median_abs_ms": round(1000 * float(np.median(md)), 1) if len(md) else None,
            "midi_notes_outside_beat_chord": int(outside),
            "rendered_chroma_share_on_played_chord_tones_ge_50pct": round(hits / max(1, tot), 3),
            "piano_time_within_2_semitones_of_vocal": round(close / max(1e-9, total_t), 3),
            "spectral_balance_db": {"bands_hz": bands, "render": [round(float(v), 1) for v in bt_],
                                    "bass_plus_other": [round(float(v), 1) for v in br_],
                                    "diff": [round(float(a - b), 1) for a, b in zip(bt_, br_)]}}


EQ_BANDS = [20, 150, 400, 1000, 2500, 6000, 16000]


def band_balance(x):
    f, P = welch_mono(x)
    e = np.array([P[(f >= a) & (f < b)].sum() for a, b in zip(EQ_BANDS[:-1], EQ_BANDS[1:])])
    return 10 * np.log10(e / e.sum() + 1e-12)


def match_eq(y, target, amount=0.5, limit=6.0):
    """Move the render's band balance half-way towards the target's (bass + other): zero-phase FFT gain curve,
    per-band gain = clip(-amount * diff, +-limit) dB, interpolated on log frequency between band centres."""
    diff = band_balance(y) - band_balance(target)
    g = np.clip(-amount * diff, -limit, limit)
    cen = np.sqrt(np.array(EQ_BANDS[:-1]) * np.array(EQ_BANDS[1:]))
    n = len(y)
    f = np.fft.rfftfreq(n, 1 / SR)
    gain = db(np.interp(np.log(np.maximum(f, 1.0)), np.log(cen), g))
    Y = np.fft.rfft(np.asarray(y, dtype=np.float64), axis=0)
    out = np.fft.irfft(Y * gain[:, None], n=n, axis=0).astype(np.float32)
    return out, [round(float(v), 1) for v in g]


def welch_mono(x):
    from scipy import signal
    return signal.welch(mono(x), fs=SR, nperseg=8192)


def warm_tilt(y, low_db=1.5, high_db=-3.0):
    """Gentle warm tilt: low shelf +1.5 dB at 250 Hz, high shelf -3 dB at 5 kHz (RBJ biquads)."""
    from scipy import signal

    def shelf(f0, gain, high):
        A = 10 ** (gain / 40)
        w = 2 * np.pi * f0 / SR
        cs, sn = np.cos(w), np.sin(w)
        al = sn / 2 * np.sqrt(2)
        sa = 2 * np.sqrt(A) * al
        if not high:
            b = [A * ((A + 1) - (A - 1) * cs + sa), 2 * A * ((A - 1) - (A + 1) * cs), A * ((A + 1) - (A - 1) * cs - sa)]
            a = [(A + 1) + (A - 1) * cs + sa, -2 * ((A - 1) + (A + 1) * cs), (A + 1) + (A - 1) * cs - sa]
        else:
            b = [A * ((A + 1) + (A - 1) * cs + sa), -2 * A * ((A - 1) + (A + 1) * cs), A * ((A + 1) + (A - 1) * cs - sa)]
            a = [(A + 1) - (A - 1) * cs + sa, 2 * ((A - 1) - (A + 1) * cs), (A + 1) - (A - 1) * cs - sa]
        return np.array(b) / a[0], np.array(a) / a[0]
    out = np.asarray(y, dtype=np.float64)
    for f0, g, hi in ((250, low_db, False), (5000, high_db, True)):
        b, a = shelf(f0, g, hi)
        out = signal.lfilter(b, a, out, axis=0)
    return out.astype(np.float32)


def make_rain(n, target, seed=0, rel_lu=-22.0):
    """Very soft synthesized rain (v1_synth.ambience, two seeds for L/R), integrated loudness = target - 22 LU."""
    import librosa
    from scipy import signal
    n22 = int(math.ceil(n * SR22 / SR)) + 64
    ch = []
    for s in (seed, seed + 101):
        a = v1_synth.ambience("rain", n22, s).astype(np.float32)
        a = librosa.resample(a, orig_sr=SR22, target_sr=SR)
        ch.append(fit(a, n))
    y = np.stack(ch, 1)
    sos = signal.butter(2, 150, btype="high", fs=SR, output="sos")
    y = signal.sosfilt(sos, y, axis=0).astype(np.float32)
    y = fade(y, 500, 500)
    g = (lufs(target) + rel_lu) - lufs(y)
    return (y * db(g)).astype(np.float32)


def accompaniment_stage(R, sid, work_root="/content/duet/c3/work", full=False):
    """analysis.json (if missing) + piano_cello.wav + rain.wav + render.json, then accompaniment/<sid>/DONE."""
    out = f"{R}/accompaniment/{sid}/full" if full else f"{R}/accompaniment/{sid}"
    os.makedirs(out, exist_ok=True)
    ap = f"{out}/analysis.json"
    an = json.load(open(ap)) if os.path.exists(ap) else analyse(R, sid, full=full)
    if "third_evidence" not in an:
        third_evidence(an)
        atomic_json(ap, an)
    ex = f"{R}/stems/{sid}" if full else f"{R}/stems/{sid}/excerpt"
    mix = read(f"{ex}/mix.wav")
    nod = read(f"{ex}/bass.wav") + read(f"{ex}/other.wav")
    N = len(mix)
    an["_beat_energy"] = beat_energy(an, mix)
    work = f"{work_root}/{sid}/full" if full else f"{work_root}/{sid}"
    tmpw = f"{work}/piano_cello.wav"
    os.makedirs(work, exist_ok=True)
    if an.get("unaccompanied"):
        off, nsongs = backing_offset_lu(R)
        y, met = render_piano_cello(an, N, None, tmpw, work, vocal_ref=read(f"{ex}/vocals.wav"), offset_lu=off)
        met["offset_from_songs"] = nsongs
        nod = y
    else:
        y, met = render_piano_cello(an, N, nod, tmpw, work)
    assert len(y) == N
    publish_file(tmpw, f"{out}/piano_cello.wav")
    rain = make_rain(N, nod)
    write_wav(f"{work}/rain.wav", rain)
    publish_file(f"{work}/rain.wav", f"{out}/rain.wav")
    met["rain_lufs"] = round(lufs(rain), 2)
    met["frames"] = N
    met["model"] = "duet-hmm chords + fluidsynth"
    met["arrangement"] = ARRANGEMENT_DOC
    atomic_json(f"{out}/render.json", met)
    write_marker(f"{out}/DONE", {"time": now_iso(), "files": ["analysis.json", "piano_cello.wav", "rain.wav", "render.json"]})
    return an, met


ARRANGEMENT_DOC = (
    "Piano (GM 0) + cello (GM 42) from the HMM chord per beat, on the analysed beat grid (4/4 assumed). Piano: left-hand "
    "root at each chord change and bar start (fifth on beat 3 when the chord holds), right-hand close-position triad "
    "chosen by voice leading inside a register window kept 3 semitones below (or above) the vocal notes sounding "
    "in that chord (the third, major or minor, comes from measured evidence: bass+other chroma and the sung notes; where they do not state it clearly the chord is voiced root-fifth-octave without a third); the recording's tuning offset is applied as a pitch bend; broken-chord eighths when tension or section loudness is high, sparser broken chord otherwise; "
    "sustain pedal lifted 15 ms before and re-pressed 60 ms after each chord change; timing jitter N(0, 7 ms) "
    "clipped at 15 ms, velocity from the mix level per beat + accents + noise. Cello: chord root C2..G3, one long "
    "note per chord (re-bowed every bar on long chords), held over chord changes when the root repeats, CC11 swell "
    "per note. Rendered by FluidSynth with its reverb, chorus off, EQ moved half-way to bass+other's band balance, loudness-matched to bass+other.")


def publish_file(src, dst):
    tmp = dst + ".tmp_c3"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


# ---------------------------------------------------------------------------------------------------- night
def rubberband(y, ratio_time, semis, formant, work, name):
    """rubberband CLI (R3 engine) on a wav; returns the stretched audio (same channel count)."""
    os.makedirs(work, exist_ok=True)
    src, dst = f"{work}/{name}_in.wav", f"{work}/{name}_out.wav"
    sf.write(src, y, SR, subtype="FLOAT")
    cmd = ["rubberband", "-q", "--fine", "-t", f"{ratio_time:.8f}", "-p", f"{semis}"] + (["--formant"] if formant else []) + [src, dst]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    if r.returncode != 0:
        raise RuntimeError("rubberband failed: " + r.stderr[-600:])
    out, _ = sf.read(dst, dtype="float32", always_2d=y.ndim == 2)
    return out


def stretch_offset_ms(orig, stretched, tempo_ratio):
    """Lag (ms) of `stretched` against the time-scaled envelope of `orig`, by envelope cross-correlation (+-250 ms)."""
    hop = 256
    def env(x):
        x = mono(x).astype(np.float64)
        n = len(x) // hop
        e = np.sqrt(np.mean(x[:n * hop].reshape(n, hop) ** 2, 1))
        return np.maximum(0, np.diff(np.log(e + 1e-5), prepend=np.log(e[0] + 1e-5) if n else 0))
    eo, es = env(orig), env(stretched)
    to = np.arange(len(eo)) * hop / SR / tempo_ratio
    ts = np.arange(len(es)) * hop / SR
    eo_s = np.interp(ts, to, eo, right=0)
    L = int(0.25 * SR / hop)
    best, bv = 0, -1e18
    for lag in range(-L, L + 1):
        if lag >= 0:
            v = float(np.dot(es[lag:], eo_s[:len(es) - lag]))
        else:
            v = float(np.dot(es[:lag], eo_s[-lag:len(es)]))
        if v > bv:
            bv, best = v, lag
    return round(best * hop / SR * 1000, 1)


def shift(y, ms):
    """Move audio earlier by ms (positive) or later (negative), keeping length."""
    s = int(round(ms * SR / 1000))
    if s == 0:
        return y
    if s > 0:
        return np.concatenate([y[s:], np.zeros((s,) + y.shape[1:], y.dtype)])
    return np.concatenate([np.zeros((-s,) + y.shape[1:], y.dtype), y[:s]])


def _vc_ids(R, sid):
    """Voice ids named by vc.json (any of its shapes) and refs.json."""
    ids = set()
    for p in (f"{R}/vocals_vc/{sid}/vc.json", f"{R}/refs/refs.json"):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        items = d.get("voices", d) if isinstance(d, dict) else d
        if isinstance(items, dict):
            ids.update(str(k) for k in items.keys())
            items = list(items.values())
        for v in items if isinstance(items, list) else []:
            if isinstance(v, dict):
                for k in ("voice_id", "id"):
                    if isinstance(v.get(k), str):
                        ids.add(v[k])
    return ids


def _sha1(path):
    import hashlib
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _vc_entry(R, sid, vid):
    try:
        d = json.load(open(f"{R}/vocals_vc/{sid}/vc.json"))
    except Exception:
        return {}
    items = d.get("voices", []) if isinstance(d, dict) else d
    if isinstance(items, dict):
        items = [dict(v, voice_id=k) for k, v in items.items()]
    for v in items or []:
        if isinstance(v, dict) and v.get("voice_id", v.get("id")) == vid:
            return v
    return {}


VOICE_SKIPS = {}


def _refs(R):
    try:
        d = json.load(open(f"{R}/refs/refs.json"))
        return d if isinstance(d, list) else d.get("refs", [])
    except Exception:
        return []


def voices_available(R, sid):
    """Converted vocals that are safe to ship: vocals_vc/<sid>/<voice_id>.wav for voice ids named in vc.json /
    refs.json, only when vocals_vc/<sid>/DONE exists (DONE.stale = C2 is re-converting: nothing from it is new).
    A voice is refused when vc.json records a sha1 of its reference that differs from the current refs/<ref>.wav,
    or, with no sha1 recorded, when vc.json's ref_median_f0_hz differs from the current refs.json by > 3 %."""
    d = f"{R}/vocals_vc/{sid}"
    ok_done = os.path.exists(f"{d}/DONE")
    stale = os.path.exists(f"{d}/DONE.stale")
    if not ok_done and not stale:
        return {}
    ids = _vc_ids(R, sid)
    out, skips = {}, {}
    for f in sorted(os.listdir(d)):
        v = f[:-4]
        if not (f.endswith(".wav") and v in ids and v != "orig"):
            continue
        e = _vc_entry(R, sid, v)
        if (e.get("passed") is False or e.get("pass") is False or e.get("ok") is False or e.get("shipped") is False
                or str(e.get("status", "")).lower() in ("failed", "fail", "rejected", "skipped")):
            skips[v] = f"C2 marked it as not passing ({ {k: e.get(k) for k in ('passed', 'pass', 'ok', 'status') if k in e} })"
            continue
        fd = e.get("f0_detail") or {}
        w50 = e.get("f0_within_50c_ratio", fd.get("f0_within_50c_ratio"))
        octe = fd.get("octave_error_ratio", e.get("octave_error_ratio"))
        if (isinstance(w50, (int, float)) and w50 < 0.90) or (isinstance(octe, (int, float)) and octe > 0.02):
            skips[v] = f"voice gate: f0 within 50 cents {w50}, octave errors {octe} (need >= 0.90 and <= 0.02)"
            continue
        ref = e.get("ref", v)
        rf = f"{R}/refs/{ref}.wav"
        hk = [k for k in e if "sha1" in k.lower() and isinstance(e[k], str)]
        if hk and os.path.exists(rf) and e[hk[0]] != _sha1(rf):
            skips[v] = f"vc.json {hk[0]} differs from the current refs/{ref}.wav"
            continue
        if not hk:
            # no hash recorded: the reference's median f0 in vc.json must match the current refs.json entry (3 %)
            cur = next((r for r in _refs(R) if r.get("id") == ref), {})
            a_, b_ = e.get("ref_median_f0_hz"), cur.get("median_f0_hz")
            if not (isinstance(a_, (int, float)) and isinstance(b_, (int, float)) and abs(a_ - b_) <= 0.03 * b_):
                skips[v] = f"reference changed: vc.json ref_median_f0_hz {a_} vs refs.json {b_} (no sha1 recorded)"
                continue
        out[v] = f"{d}/{f}"
    VOICE_SKIPS[sid] = skips
    return out


def night_stage(R, sid, work_root="/content/duet/c3/work"):
    """Night version: x0.88 tempo, -2 semitones. Incremental: only missing vocals are processed again."""
    out = f"{R}/accompaniment/{sid}/night"
    os.makedirs(out, exist_ok=True)
    work = f"{work_root}/{sid}/night"
    os.makedirs(work, exist_ok=True)
    an = json.load(open(f"{R}/accompaniment/{sid}/analysis.json"))
    if "third_evidence" not in an:
        third_evidence(an)
    ex = f"{R}/stems/{sid}/excerpt"
    N = an["frames"]
    N2 = int(round(N / NIGHT_TEMPO))
    rt = 1.0 / NIGHT_TEMPO
    meta_p = f"{out}/night.json"
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {"tempo_ratio": NIGHT_TEMPO, "semitones": NIGHT_ST,
                                                                     "frames": N2, "files": {}}
    t0 = time.time()
    jobs = []
    unacc = bool(an.get("unaccompanied"))
    if "nodrums" not in meta["files"] and not unacc:
        jobs.append(("nodrums", read(f"{ex}/bass.wav") + read(f"{ex}/other.wav"), False))
    if "vocal_orig" not in meta["files"]:
        jobs.append(("vocal_orig", mono(read(f"{ex}/vocals.wav")), True))
    src_mt = {}
    for vid, p in voices_available(R, sid).items():
        src_mt[f"vocal_{vid}"] = os.path.getmtime(p)
        old = meta["files"].get(f"vocal_{vid}")
        if old is None or abs(old.get("src_mtime", 0) - src_mt[f"vocal_{vid}"]) > 1:
            jobs.append((f"vocal_{vid}", mono(read(p)), True))
    for name, y, formant in jobs:
        ts = time.time()
        s = rubberband(y, rt, NIGHT_ST, formant, work, name)
        off = stretch_offset_ms(y, s, NIGHT_TEMPO)
        s = fit(shift(s, off) if abs(off) >= 3 else s, N2)
        s = warm_tilt(s, 1.5, -3.0) if not name.startswith("vocal") else warm_tilt(s, 0.8, -1.5)
        s = fade(s, 0, 30)
        write_wav(f"{work}/{name}.wav", s)
        publish_file(f"{work}/{name}.wav", f"{out}/{name}.wav")
        meta["files"][name] = {"src_mtime": src_mt.get(name), "offset_ms_measured": off, "offset_corrected": abs(off) >= 3, "formant_preserved": formant,
                               "seconds": round(time.time() - ts, 1), "rms_db": round(rms_db(s), 2), "peak_dbfs": round(peak_db(s), 2)}
        atomic_json(meta_p, meta)
    nod2 = None if unacc else read(f"{out}/nodrums.wav")
    if "piano_cello" not in meta["files"]:
        mix = read(f"{ex}/mix.wav")
        an["_beat_energy"] = beat_energy(an, mix)
        if unacc:
            off, _ = backing_offset_lu(R)
            y, met = render_piano_cello(an, N2, None, f"{work}/piano_cello.wav", work, NIGHT_TEMPO, NIGHT_ST, night=True,
                                        vocal_ref=read(f"{out}/vocal_orig.wav"), offset_lu=off)
        else:
            y, met = render_piano_cello(an, N2, nod2, f"{work}/piano_cello.wav", work, NIGHT_TEMPO, NIGHT_ST, night=True)
        publish_file(f"{work}/piano_cello.wav", f"{out}/piano_cello.wav")
        meta["files"]["piano_cello"] = met
    if "rain" not in meta["files"]:
        rain = make_rain(N2, nod2 if nod2 is not None else read(f"{out}/piano_cello.wav"), seed=7)
        write_wav(f"{work}/rain.wav", rain)
        publish_file(f"{work}/rain.wav", f"{out}/rain.wav")
        meta["files"]["rain"] = {"lufs": round(lufs(rain), 2)}
    # verify equal frame counts
    for name in meta["files"]:
        info = sf.info(f"{out}/{name}.wav")
        assert info.frames == N2, f"night {name}: {info.frames} != {N2}"
    meta["updated"] = now_iso()
    meta["voices"] = sorted(k[6:] for k in meta["files"] if k.startswith("vocal_") and k != "vocal_orig"
                            and abs((meta["files"][k].get("src_mtime") or 0) - src_mt.get(k, -9)) <= 1)
    meta["method"] = ("rubberband 3.3 CLI, R3 engine (--fine), time ratio 1/0.88, pitch -2 st, --formant on vocals; "
                      "offset measured by envelope cross-correlation and corrected if >= 3 ms; piano_cello rendered "
                      "natively at the new tempo and key; warm tilt: low shelf +1.5 dB @250 Hz, high shelf -3 dB @5 kHz "
                      "(vocals +0.8 / -1.5 dB)")
    meta["seconds_this_pass"] = round(time.time() - t0, 1)
    atomic_json(meta_p, meta)
    write_marker(f"{out}/DONE", {"time": now_iso(), "voices": meta["voices"]})
    return meta


# ---------------------------------------------------------------------------------------------------- cover key
COVERS = {"frost_dreamers": {"id": "cover_b", "voice": "voice_b", "semitones": -5}}


def cover_voice(R, sid):
    """(cover spec, path, vc.json metrics) of a transposed converted voice that is safe to ship, else None.
    Requires the plain voice to pass voices_available (fresh DONE, current reference)."""
    c = COVERS.get(sid)
    if not c:
        return None
    p = f"{R}/vocals_vc/{sid}/{c['voice']}__st{c['semitones']}.wav"
    if not os.path.exists(p) or c["voice"] not in voices_available(R, sid):
        return None
    try:
        vc = json.load(open(f"{R}/vocals_vc/{sid}/vc.json"))
    except Exception:
        vc = {}
    m = next((t for t in vc.get("transposed", []) if t.get("file") == os.path.basename(p)), None)
    if m is None:
        return None                                   # C2 has not described it: not shipped
    return c, p, m


def cover_stage(R, sid, work_root="/content/duet/c3/work"):
    """piano_cello rendered natively in the cover key (same analysis, tuning bend and third-evidence voicing)."""
    cv = cover_voice(R, sid)
    if cv is None:
        return None
    c, p, m = cv
    out = f"{R}/accompaniment/{sid}/{c['id']}"
    os.makedirs(out, exist_ok=True)
    an = json.load(open(f"{R}/accompaniment/{sid}/analysis.json"))
    ex = f"{R}/stems/{sid}/excerpt"
    mix = read(f"{ex}/mix.wav")
    nod = read(f"{ex}/bass.wav") + read(f"{ex}/other.wav")
    an["_beat_energy"] = beat_energy(an, mix)
    work = f"{work_root}/{sid}/{c['id']}"
    os.makedirs(work, exist_ok=True)
    y, met = render_piano_cello(an, len(mix), nod, f"{work}/piano_cello.wav", work, 1.0, c["semitones"])
    publish_file(f"{work}/piano_cello.wav", f"{out}/piano_cello.wav")
    met.update({"semitones": c["semitones"], "voice_file": os.path.basename(p), "voice_mtime": os.path.getmtime(p),
                "note": "loudness and EQ matched to the untransposed bass+other (a level / balance reference only)"})
    atomic_json(f"{out}/cover.json", met)
    write_marker(f"{out}/DONE", {"time": now_iso(), "voice_mtime": os.path.getmtime(p)})
    return met
