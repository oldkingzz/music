"""Duet 1.0 analysis: audio or a note list -> Skeleton (contract V1_CONTRACT.md sections 3.1 and 4).

Public functions
- ``analyze_audio(y, sr, name, *, kind="audio", M=4) -> (Skeleton, SkeletonAudio)``
- ``analyze_file(path_or_bytes, name=None, *, kind="audio", M=4) -> (Skeleton, SkeletonAudio)``
- ``analyze_notes(notes, bpm=None, tonic=None, name="notes", *, kind="notes", M=4, mode=None) -> Skeleton``

``kind`` and ``M`` are optional keyword extras (not in the contract signatures): the engine passes
``kind="demo"`` for built-in demos; ``M`` is never detected, it is 4 unless the caller says 3.

Audio pipeline (all at 22050 Hz mono; input longer than 90 s is cut to its first 90 s and ``source.note`` says so)
1. HPSS: ``librosa.effects.hpss`` -> harmonic + percussive layers (same length as the audio).
2. Beats: onset envelope of the full mix, global tempo by ``librosa.feature.tempo``, folded into 60..160 bpm
   (halve while > 160, double while < 60: an octave error between 81 and 119 bpm is therefore always resolved,
   but e.g. 70 vs 140 is left to the tracker), then ``librosa.beat.beat_track`` at that tempo. The whole beat
   list is then shifted by the median signed distance from onsets (their half-rise point on the envelope, within a quarter beat) to their
   nearest beat: the tracker places beats on onset-envelope peaks, 30-60 ms after the attacks. Regularised: gaps > 1.5 periods are filled, the grid is extended back to t >= 0 and forward to the end of the
   audio. ``bpm`` is 60 / median beat interval of the final grid, so it always agrees with ``beat_times``.
3. Chroma: ``librosa.feature.chroma_cqt`` of the harmonic layer (no per-frame normalisation), summed per beat;
   beats with less than 0.1 % of the loudest beat's energy get an all-zero row; other rows sum to 1.
4. Key: Krumhansl-Schmuckler. The profile input is the mean of the per-beat chroma rows plus half of the
   melody's duration-weighted pitch-class histogram; it is correlated with the 24 rotated Krumhansl-Kessler
   profiles. A minor result is mapped to its relative major (tonic + 3) and kept as ``mode = "minor"``;
   ``key_name`` then names the minor key (e.g. "A minor" with tonic 0). ``key_confidence`` = softmax of the 24
   correlations (temperature 0.04) at the winner.
5. Melody (monophonic contour of the harmonic layer, resampled to 11025 Hz, hop 128 = 11.6 ms):
   default ``MELODY_METHOD = "salience"``: harmonic-sum salience over a 3-bins-per-semitone CQT with a Viterbi
   path (see ``_f0_salience``), band C3..C7 (a lead line below C3 is not followed: with the band
   starting at A2 the bass's harmonic sum stole 8-16 % of the notes of the synthetic A-major test).
   ``librosa.pyin`` (fmin 98 Hz, fmax 1047 Hz, frame 1024) is kept as ``method="pyin"`` but is not the
   default. Melody recall (right pitch +-1, right beat) salience vs pyin, measured 2026-11-24 with the same
   segmentation: Bach demo 0.97 vs 0.11 (pyin locks onto the bass / chord root), pop 1.00 vs 0.90, jazz 0.98
   vs 0.66, synthetic C major 1.00 vs 0.73, A major 1.00 vs 0.68; the f0 step costs ~0.06 s vs ~2 s per
   30 s. The f0 track is rounded to semitones, single-frame glitches removed, and cut into notes at unvoiced
   frames, at pitch changes and at harmonic-layer onsets where the tracked line's own salience rises by
   x1.25 (re-attacked repeated notes; a backing chord struck under a held note does not split it). The salience
   is tilted towards higher pitches (``HEIGHT_BIAS``: x2 per octave above C3), so the top line wins. Notes
   shorter than 80 ms are dropped; same-pitch fragments separated by < 35 ms without an onset are merged.
   Frames under 20 % of the 95th-percentile salience are unvoiced. In melody rests the tracker follows the
   loudest backing line (it cannot tell a rest from a quiet accompaniment).

``SkeletonAudio`` (not JSON) holds ``audio``, ``harmonic``, ``percussive`` (float32, equal length) and ``sr``, plus
``bass_chroma`` / ``bass_ratio`` (per-beat C1..B3 pitch classes and bass share of the beat, for the chord root).
"""
import hashlib
import io
import json
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 22050
MAX_SECONDS = 90.0
HOP = 512
MIN_NOTE_S = 0.08
BPM_LO, BPM_HI = 60.0, 160.0
ONSET_FRAC = 0.5

MAJOR_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MINOR_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
# Krumhansl-Kessler key profiles (index 0 = tonic)
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass
class SkeletonAudio:
    audio: np.ndarray
    harmonic: np.ndarray
    percussive: np.ndarray
    sr: int = SR
    # per-beat bass-register evidence for the chord decoder (see _beat_bass): K x 12 ABSOLUTE pitch classes
    # (rows sum to 1 or 0) and the bass share of each beat's CQT energy (0..1). None for silent input.
    bass_chroma: object = None
    bass_ratio: object = None


# ---------------------------------------------------------------------------------------------------------------
# small helpers

def _lr():
    import librosa  # imported lazily: the first import costs ~1 s
    return librosa


def _hash(*parts):
    h = hashlib.sha1()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode())
    return h.hexdigest()[:12]


def _key_from_profile(prof):
    """Krumhansl-Schmuckler over a 12-vector of absolute pitch-class weight -> (tonic, mode, key_name, conf)."""
    prof = np.asarray(prof, dtype=float)
    if not np.isfinite(prof).all() or prof.sum() <= 0 or np.ptp(prof) <= 1e-12:
        return 0, "major", "C major", 0.0
    r = np.zeros(24)
    for k in range(12):
        r[k] = np.corrcoef(np.roll(KK_MAJOR, k), prof)[0, 1]
        r[12 + k] = np.corrcoef(np.roll(KK_MINOR, k), prof)[0, 1]
    r = np.nan_to_num(r, nan=-1.0)
    best = int(np.argmax(r))
    p = np.exp((r - r.max()) / 0.04)
    conf = float(p[best] / p.sum())
    if best < 12:
        return best, "major", f"{MAJOR_NAMES[best]} major", conf
    m = best - 12
    return (m + 3) % 12, "minor", f"{MINOR_NAMES[m]} minor", conf


def _beats_frac(t, beat_times):
    """Seconds -> fractional beat index on the grid (linear extrapolation outside it)."""
    bt = np.asarray(beat_times, dtype=float)
    idx = np.arange(len(bt), dtype=float)
    t = np.asarray(t, dtype=float)
    out = np.interp(t, bt, idx)
    p0 = bt[1] - bt[0]
    p1 = bt[-1] - bt[-2]
    out = np.where(t < bt[0], (t - bt[0]) / p0, out)
    out = np.where(t > bt[-1], idx[-1] + (t - bt[-1]) / p1, out)
    return out


def _regular_grid(t0, t_end, period):
    period = float(period)
    n = max(1, int(np.ceil((t_end - t0) / period - 1e-6)))
    return [float(t0 + i * period) for i in range(n + 1)]


def _melody_hist(melody, tonic=0):
    h = np.zeros(12)
    for n in melody:
        h[(n["midi"] - tonic) % 12] += n["off"] - n["on"]
    return h


def _finish_melody(melody, beat_times):
    if not melody:
        return []
    on = _beats_frac([n["on"] for n in melody], beat_times)
    off = _beats_frac([n["off"] for n in melody], beat_times)
    out = []
    for n, a, b in zip(melody, on, off):
        if a < 0:                                     # a pickup before beat 0: starts at beat 0 (b_on >= 0)
            if b <= 0.05:
                continue
            a, n = 0.0, dict(n, on=float(beat_times[0]))
        out.append({"on": round(float(n["on"]), 4), "off": round(float(n["off"]), 4), "midi": int(n["midi"]),
                    "b_on": round(float(a), 4), "b_off": round(float(b), 4)})
    return out


def _rel_rows(rows_abs, tonic):
    """Absolute K x 12 -> relative to the tonic, each row normalised to sum 1 (or all zero)."""
    rows = np.roll(np.asarray(rows_abs, dtype=float), -tonic, axis=1)
    s = rows.sum(axis=1, keepdims=True)
    rows = np.where(s > 0, rows / np.where(s > 0, s, 1.0), 0.0)
    return [[round(float(v), 6) for v in r] for r in rows]


# ---------------------------------------------------------------------------------------------------------------
# audio

def _beat_grid(y, sr, duration):
    """Beat times (K+1 entries, last = end of the last beat) and bpm."""
    lr = _lr()
    fallback_period = 60.0 / 100.0
    try:
        env = lr.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
        if env.size < 8 or not np.isfinite(env).all() or env.max() <= 1e-8:
            raise ValueError("no onsets")
        tempo = float(np.atleast_1d(lr.feature.tempo(onset_envelope=env, sr=sr, hop_length=HOP,
                                                      start_bpm=100.0))[0])
        if not np.isfinite(tempo) or tempo <= 0:
            raise ValueError("no tempo")
        while tempo > BPM_HI:
            tempo /= 2.0
        while tempo < BPM_LO:
            tempo *= 2.0
        _, beats = lr.beat.beat_track(onset_envelope=env, sr=sr, hop_length=HOP, bpm=tempo, units="time",
                                      trim=False)
        beats = np.asarray(beats, dtype=float)
        if beats.size < 3:
            raise ValueError("too few beats")
        period = float(np.median(np.diff(beats)))
        period = float(np.clip(period, 60.0 / BPM_HI, 60.0 / BPM_LO))
        # the tracker's beats sit late on the onset envelope's peaks; shift the whole grid by the median
        # signed distance of (backtracked) onsets near a beat to that beat
        # attacks on a fine envelope (23 ms window, 5.8 ms hop): time where the rise crosses ONSET_FRAC of the peak
        hf = 128
        envf = lr.onset.onset_strength(y=y, sr=sr, hop_length=hf, n_fft=512)
        pk = lr.onset.onset_detect(onset_envelope=envf, sr=sr, hop_length=hf, units="frames")
        ons = []
        for p in pk:
            k = int(p)
            while k > 0 and envf[k - 1] > ONSET_FRAC * envf[p] and p - k < 16:
                k -= 1
            lo_v = envf[k - 1] if k > 0 else 0.0
            frac = (ONSET_FRAC * envf[p] - lo_v) / max(envf[k] - lo_v, 1e-12) if k > 0 else 0.0
            ons.append(lr.frames_to_time(k - 1 + float(np.clip(frac, 0, 1)), sr=sr, hop_length=hf))
        ons = np.asarray(ons, dtype=float)
        if len(ons) >= 4:
            j = np.clip(np.searchsorted(beats, ons), 1, len(beats) - 1)
            near = np.where(np.abs(ons - beats[j - 1]) < np.abs(ons - beats[j]), beats[j - 1], beats[j])
            d = ons - near
            d = d[np.abs(d) < 0.25 * period]
            if d.size >= 4:
                beats = beats + float(np.median(d))
        beats = beats[beats >= -0.05 * period]
        beats = np.maximum(beats, 0.0)
        if beats.size < 3:
            raise ValueError("too few beats")
    except Exception:
        return _regular_grid(0.0, max(duration, fallback_period), fallback_period), 100.0
    # fill gaps, extend back to t >= 0 and forward to the end
    bt = [beats[0]]
    for b in beats[1:]:
        gap = b - bt[-1]
        if gap > 1.5 * period:
            n = int(round(gap / period))
            bt += [bt[-1] + gap * i / n for i in range(1, n)]
        if gap > 0.25 * period:
            bt.append(b)
    while bt[0] - period >= -0.05 * period:
        bt.insert(0, max(0.0, bt[0] - period))
    while bt[-1] + period <= duration + 0.05 * period:
        bt.append(bt[-1] + period)
    bt.append(bt[-1] + period)                       # end of the last beat
    bt = [float(b) for b in bt]
    bpm = 60.0 / float(np.median(np.diff(bt)))
    return bt, bpm


def _beat_chroma(harmonic, sr, beat_times):
    lr = _lr()
    K = len(beat_times) - 1
    try:
        C = lr.feature.chroma_cqt(y=harmonic, sr=sr, hop_length=HOP, norm=None)   # 12 x T
    except Exception:
        return np.zeros((K, 12))
    T = C.shape[1]
    ft = lr.frames_to_time(np.arange(T), sr=sr, hop_length=HOP)
    rows = np.zeros((K, 12))
    for k in range(K):
        sel = (ft >= beat_times[k]) & (ft < beat_times[k + 1])
        if sel.any():
            rows[k] = C[:, sel].sum(axis=1)
        else:
            j = int(np.clip(np.searchsorted(ft, beat_times[k]), 0, T - 1))
            rows[k] = C[:, j]
    energy = rows.sum(axis=1)
    if energy.max() > 0:
        rows[energy < 1e-3 * energy.max()] = 0.0
    return rows


BASS_OCTAVES = 3                 # C1 .. B3 (33 - 247 Hz) is the "bass register" of _beat_bass


def _beat_bass(harmonic, sr, beat_times):
    """Bass-register chroma per beat for the chord root: CQT power C1..B7 (84 semitone bins) of the harmonic layer;
    the C1..B3 bins folded to 12 pitch classes and summed per beat (rows sum to 1 or 0), and the share of the
    beat's power that lies in that register (a melody-only input has ~0, so its bass rows carry no weight).
    -> (rows K x 12 absolute, ratio K)."""
    lr = _lr()
    K = len(beat_times) - 1
    rows, ratio = np.zeros((K, 12)), np.zeros(K)
    try:
        C = np.abs(lr.cqt(harmonic, sr=sr, hop_length=HOP, fmin=lr.note_to_hz("C1"), n_bins=84,
                          bins_per_octave=12)) ** 2
    except Exception:
        return rows, ratio
    T = C.shape[1]
    ft = lr.frames_to_time(np.arange(T), sr=sr, hop_length=HOP)
    nb = 12 * BASS_OCTAVES
    for k in range(K):
        sel = (ft >= beat_times[k]) & (ft < beat_times[k + 1])
        if not sel.any():
            continue
        lo = C[:nb][:, sel].sum(axis=1)
        tot = float(C[:, sel].sum())
        rows[k] = lo.reshape(BASS_OCTAVES, 12).sum(axis=0)
        ratio[k] = float(lo.sum()) / tot if tot > 0 else 0.0
    s = rows.sum(axis=1, keepdims=True)
    rows = np.where(s > 0, rows / np.where(s > 0, s, 1.0), 0.0)
    return rows, ratio


def _f0_pyin(x, sr_p, hop):
    """pyin f0 track -> (cont_midi with NaN where unvoiced)."""
    lr = _lr()
    f0, voiced, _ = lr.pyin(x, fmin=98.0, fmax=1047.0, sr=sr_p, frame_length=1024, hop_length=hop, center=True)
    cont = np.full(len(f0), np.nan)
    ok = voiced & np.isfinite(f0)
    cont[ok] = lr.hz_to_midi(f0[ok])
    return cont, None


SAL_LO, SAL_HI = 48, 96          # melody band, MIDI (C3 .. C7)
_CQT_LO = 33                     # CQT starts at A1
_HARM_W = [0.6 ** h for h in range(6)]
WEAK = 0.15


def _f0_salience(x, sr_p, hop):
    """Harmonic-sum salience over a CQT (3 bins / semitone, max-pooled to semitones), Viterbi-smoothed.

    salience(p) = sum_h 0.6^(h-1) * |CQT|(p + 12 log2 h), h = 1..6, for p in the melody band, with the
    candidate's own fundamental required (salience scaled down by 5 when its fundamental bin is under 15 % of
    the frame maximum: suppresses the octave-below / chord-root ghosts that plain YIN / pyin lock onto in
    polyphonic audio). A Viterbi pass over semitone states (cost -log(normalised salience) + 0.15 per
    semitone of jump, capped at 12) gives the contour; frames whose best salience is under 20 % of the
    track's 95th percentile (VOICE_THR) are unvoiced. Fine pitch: the 3-bin CQT peak gives a +-1/3 semitone refinement.
    """
    lr = _lr()
    n_oct = 6
    bpo = 36
    C = np.abs(lr.cqt(x, sr=sr_p, hop_length=hop, fmin=lr.midi_to_hz(_CQT_LO - 1.0 / 3.0),
                      n_bins=bpo * n_oct, bins_per_octave=bpo))           # bin 3s+1 = semitone s centre
    n_semi = n_oct * 12
    C3 = C[:3 * n_semi].reshape(n_semi, 3, -1)                             # semitone, sub-bin, frame
    S = C3.max(axis=1)                                                     # n_semi x T
    sub = C3.argmax(axis=1) - 1                                            # -1, 0, +1 thirds of a semitone
    T = S.shape[1]
    lo, hi = SAL_LO - _CQT_LO, SAL_HI - _CQT_LO
    cand = np.arange(lo, hi + 1)
    sal = np.zeros((len(cand), T))
    for h, w in enumerate(_HARM_W, start=1):
        idx = cand + int(round(12 * np.log2(h)))
        okk = idx < n_semi
        sal[okk] += w * S[idx[okk]]
    fmax = S.max(axis=0) + 1e-12
    weak = S[cand] < WEAK * fmax[None, :]
    sal[weak] *= 0.2
    if HEIGHT_BIAS:
        sal *= (2.0 ** (HEIGHT_BIAS * (cand - cand[0]) / 12.0))[:, None]
    best = sal.max(axis=0)
    ref = np.percentile(best, 95) if T else 0.0
    voiced = best >= VOICE_THR * ref if ref > 0 else np.zeros(T, bool)
    # Viterbi over semitone states
    nrm = sal / (best[None, :] + 1e-12)
    cost = -np.log(nrm + 1e-3)
    jump = 0.15 * np.minimum(np.abs(cand[:, None] - cand[None, :]), 12)
    acc = cost[:, 0].copy()
    back = np.zeros((len(cand), T), dtype=np.int16)
    for t in range(1, T):
        tot = acc[None, :] + jump                                          # [to, from]
        j = np.argmin(tot, axis=1)
        back[:, t] = j
        acc = tot[np.arange(len(cand)), j] + cost[:, t]
    path = np.zeros(T, dtype=int)
    path[-1] = int(np.argmin(acc))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    semis = cand[path]
    cont = (semis + _CQT_LO).astype(float) + sub[semis, np.arange(T)] / 3.0
    strength = sal[path, np.arange(T)]
    cont[~voiced] = np.nan
    return cont, strength


MELODY_METHOD = "salience"       # "salience" (default) or "pyin"
# Pitch-height preference of the salience tracker: salience x 2^(HEIGHT_BIAS * octaves above C3). The lead is
# usually the top line; without it the tracker followed a loud backing (dense mix: recall 0.00) and backing lines in
# melody rests. Recall / precision (onset +-0.12 s, pitch +-1) measured by the quality pass, bias 0 -> 1.0:
# bach 0.97/0.97 -> 1.00/1.00, pop 0.98/0.94 -> 0.98/1.00, jazz 0.98/0.87 -> 0.98/1.00, hummed tune 0.93/1.00 ->
# 0.93/1.00, dense mix 0.00/0.00 -> 0.88/0.69. Octave-up errors start at 1.6 (hummed 0.82) and take over at 2.0.
HEIGHT_BIAS = 1.0
VOICE_THR = 0.20
ONSET_RISE = 1.25


def _melody_from_audio(harmonic, sr, method=None):
    """f0 contour of the harmonic layer -> [{"on", "off", "midi"}] (seconds)."""
    lr = _lr()
    sr_p = 11025
    hop = 128
    method = method or MELODY_METHOD
    try:
        x = lr.resample(harmonic, orig_sr=sr, target_sr=sr_p) if sr != sr_p else harmonic
        if x.size < 2048 or np.max(np.abs(x)) < 1e-5:
            return []
        cont, strength = _f0_pyin(x, sr_p, hop) if method == "pyin" else _f0_salience(x, sr_p, hop)
        env = lr.onset.onset_strength(y=x, sr=sr_p, hop_length=hop)
        onsets = set(int(i) for i in lr.onset.onset_detect(onset_envelope=env, sr=sr_p, hop_length=hop,
                                                           units="frames"))
    except Exception:
        return []
    n = len(cont)
    pitch = np.full(n, -1, dtype=int)
    ok = np.isfinite(cont)
    pitch[ok] = np.round(cont[ok]).astype(int)
    # remove single-frame glitches
    for i in range(1, n - 1):
        if pitch[i] != pitch[i - 1] and pitch[i - 1] == pitch[i + 1]:
            pitch[i] = pitch[i - 1]
    # onsets are reported a frame or two before the pyin pitch settles; mark every frame near an onset
    onset_frames = np.zeros(n, dtype=bool)
    for o in onsets:
        if not 0 <= o < n:
            continue
        if strength is not None and ONSET_RISE > 0:
            # keep only onsets where the tracked line itself is re-attacked (not a backing chord under it)
            after = strength[o + 2:o + 7]
            before = strength[max(0, o - 4):o + 1]
            if after.size == 0 or before.size == 0 or after.max() <= ONSET_RISE * before.min():
                continue
        onset_frames[o] = True
    segs = []  # [start, end_exclusive, pitch]
    i = 0
    while i < n:
        if pitch[i] < 0:
            i += 1
            continue
        j = i + 1
        while j < n and pitch[j] == pitch[i] and not (onset_frames[j] and j - i >= 3):
            j += 1
        segs.append([i, j, int(pitch[i])])
        i = j
    # merge same-pitch fragments separated by a short unvoiced gap with no onset in it
    merged = []
    max_gap = int(round(0.035 * sr_p / hop))
    for s in segs:
        if merged and s[2] == merged[-1][2] and s[0] - merged[-1][1] <= max_gap \
                and not onset_frames[merged[-1][1]:s[0] + 1].any():
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    dt = hop / sr_p
    notes = []
    for a, b, p in merged:
        if (b - a) * dt < MIN_NOTE_S:
            continue
        seg = cont[a:b]
        seg = seg[np.isfinite(seg)]
        midi = int(np.round(np.median(seg))) if seg.size else p
        notes.append({"on": a * dt, "off": b * dt, "midi": midi})
    return notes


def _load_mono(y, sr):
    lr = _lr()
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:
        # (channels, n) or (n, channels): average the short axis
        y = y.mean(axis=0 if y.shape[0] < y.shape[1] else 1)
    y = np.nan_to_num(y.astype(np.float32))
    note = ""
    if sr != SR and y.size:
        y = lr.resample(y, orig_sr=sr, target_sr=SR).astype(np.float32)
    cap = int(MAX_SECONDS * SR)
    if y.size > cap:
        note = f"input was {y.size / SR:.1f} s; analysed and kept only the first {MAX_SECONDS:.0f} s"
        y = y[:cap]
    return y, note


def analyze_audio(y, sr, name, *, kind="audio", M=4, _note=""):
    """Mono/stereo samples at any rate -> (Skeleton, SkeletonAudio). Never raises on silent or short input."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # librosa warns on very short inputs; they are handled
        return _analyze_audio(y, sr, name, kind, M, _note)


def _analyze_audio(y, sr, name, kind, M, _note):
    lr = _lr()
    y, note = _load_mono(y, sr)
    note = _note or note
    duration = float(y.size / SR)
    try:
        if y.size >= 4096:
            harmonic, percussive = lr.effects.hpss(y)
        else:
            harmonic, percussive = y.copy(), np.zeros_like(y)
    except Exception:
        harmonic, percussive = y.copy(), np.zeros_like(y)
    harmonic = harmonic.astype(np.float32)
    percussive = percussive.astype(np.float32)
    silent = y.size < SR // 2 or float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) < 1e-4
    if silent:
        beat_times, bpm = _regular_grid(0.0, max(duration, 0.6), 0.6), 100.0
        rows = np.zeros((len(beat_times) - 1, 12))
        melody = []
        bass_rows, bass_ratio = np.zeros_like(rows), np.zeros(len(rows))
    else:
        beat_times, bpm = _beat_grid(y, SR, duration)
        rows = _beat_chroma(harmonic, SR, beat_times)
        melody = _melody_from_audio(harmonic, SR)
        bass_rows, bass_ratio = _beat_bass(harmonic, SR, beat_times)
    prof = rows.sum(axis=0)
    if prof.sum() > 0:
        prof = prof / prof.sum()
    mh = _melody_hist(melody)
    if mh.sum() > 0:
        prof = prof + 0.5 * mh / mh.sum()
    tonic, mode, key_name, conf = _key_from_profile(prof)
    sk = {
        "id": _hash(b"audio", y.tobytes()),
        "source": {"kind": kind, "name": str(name), "note": note},
        "duration": round(duration, 4),
        "bpm": round(float(bpm), 3), "M": int(M),
        "beat_times": [round(float(b), 5) for b in beat_times],
        "tonic": int(tonic), "mode": mode, "key_name": key_name, "key_confidence": round(conf, 4),
        "melody": _finish_melody(melody, beat_times),
        "chroma": _rel_rows(rows, tonic),
        "has_audio": True,
    }
    return sk, SkeletonAudio(audio=y, harmonic=harmonic, percussive=percussive, sr=SR, bass_chroma=bass_rows,
                             bass_ratio=bass_ratio)


TMP_DIR = Path(__file__).resolve().parents[2] / "runs" / "v1_tmp"


def _ffmpeg_run(src, data=None):
    return subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", src,
                           "-t", str(MAX_SECONDS + 1), "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"],
                          input=data, capture_output=True, timeout=120)


def _ffmpeg_decode(data, path=None):
    """Decode any container with ffmpeg -> (y, SR). A path is read directly; bytes go through a pipe, and if the
    container needs seeking (e.g. an .m4a with its index at the end) through a temporary file in runs/v1_tmp/
    that is deleted right after."""
    if path is not None:
        p = _ffmpeg_run(str(path))
    else:
        p = _ffmpeg_run("pipe:0", data)
        if p.returncode != 0 or not p.stdout:
            TMP_DIR.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=TMP_DIR, prefix="decode_", suffix=".bin", delete=True) as fh:
                fh.write(data)
                fh.flush()
                p = _ffmpeg_run(fh.name)
    if p.returncode != 0 or not p.stdout:
        raise ValueError("could not decode audio: " + p.stderr.decode(errors="replace")[-300:])
    return np.frombuffer(p.stdout, dtype=np.float32).copy(), SR


def analyze_file(path_or_bytes, name=None, *, kind="audio", M=4):
    """A path or the raw bytes of a WAV / MP3 / FLAC / OGG / M4A ... file -> (Skeleton, SkeletonAudio).

    soundfile first (WAV, FLAC, OGG, MP3), then ffmpeg for anything else."""
    import soundfile as sf
    path = None
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        data = bytes(path_or_bytes)
        name = name or "upload"
    else:
        path = path_or_bytes
        with open(path_or_bytes, "rb") as fh:
            data = fh.read()
        name = name or str(path_or_bytes).rsplit("/", 1)[-1]
    if not data:
        raise ValueError("empty file")
    note = ""
    try:
        with sf.SoundFile(io.BytesIO(data)) as f:
            sr = f.samplerate
            total = f.frames
            cap = int(MAX_SECONDS * sr)
            y = f.read(frames=min(total, cap) if total > 0 else cap, dtype="float32", always_2d=True)
            if total > cap:
                note = f"input was {total / sr:.1f} s; analysed and kept only the first {MAX_SECONDS:.0f} s"
        y = y.mean(axis=1)
    except Exception:
        y, sr = _ffmpeg_decode(data, path)
        if y.size > int(MAX_SECONDS * sr):
            note = f"input was longer than {MAX_SECONDS:.0f} s; analysed and kept only the first {MAX_SECONDS:.0f} s"
    if y.size == 0:
        raise ValueError("no audio samples in file")
    return analyze_audio(y, sr, name, kind=kind, M=M, _note=note)


# ---------------------------------------------------------------------------------------------------------------
# notes

def _skyline(notes):
    """Monophonic contour: at equal onsets keep the highest note; an overlapping note is cut at the next onset."""
    ns = []
    for n in notes:
        on, off, m = float(n["on"]), float(n["off"]), int(round(float(n["midi"])))
        if np.isfinite(on) and np.isfinite(off) and off > on:
            ns.append({"on": on, "off": off, "midi": m})
    ns.sort(key=lambda n: (n["on"], -n["midi"]))
    out = []
    for n in ns:
        if out and abs(n["on"] - out[-1]["on"]) < 0.03:
            continue                                  # same onset, lower note: drop
        if out and out[-1]["off"] > n["on"]:
            out[-1]["off"] = n["on"]
        out.append(dict(n))
    return [n for n in out if n["off"] - n["on"] > 1e-3]


def _fit_grid(ons, durs, bpm=None):
    """Best (period, phase) for note onsets: duration-weighted alignment times a tempo prior around 100 bpm."""
    ons = np.asarray(ons, float)
    w = np.asarray(durs, float)
    w = np.minimum(w, 4.0) + 1e-3

    def score(period):
        phases = np.linspace(0, period, 48, endpoint=False)
        d = (ons[None, :] - phases[:, None]) / period
        d = d - np.round(d)
        a = (w[None, :] * np.exp(-0.5 * (d / 0.06) ** 2)).sum(axis=1) / w.sum()
        j = int(np.argmax(a))
        # refine the phase: weighted circular mean of the onsets' residuals near the coarse grid
        r = d[j]
        g = w * np.exp(-0.5 * (r / 0.12) ** 2)
        shift = np.angle(np.sum(g * np.exp(2j * np.pi * r))) / (2 * np.pi) * period
        return float(a[j]), float((phases[j] + shift) % period)

    if bpm:
        period = 60.0 / float(bpm)
        return period, score(period)[1]
    best = None
    for b in np.arange(BPM_LO, BPM_HI + 0.01, 0.5):
        p = 60.0 / b
        a, ph = score(p)
        prior = np.exp(-0.5 * (np.log2(b / 100.0) / 0.6) ** 2)
        s = a * prior
        if best is None or s > best[0] + 1e-9:
            best = (s, p, ph)
    return best[1], best[2]


FINAL_W = 0.25


def analyze_notes(notes, bpm=None, tonic=None, name="notes", *, kind="notes", M=4, mode=None):
    """Note list [{"on", "off", "midi"}] in seconds -> Skeleton (has_audio False).

    bpm None: estimated from the onsets (60..160). tonic None: Krumhansl-Schmuckler on the duration-weighted
    pitch-class histogram (minor -> relative major). A given tonic is taken as the major tonic (contract 2),
    with key_confidence 1.0; ``mode`` may label it "minor" for display.
    """
    mel = _skyline(notes or [])
    if not mel:
        bt = _regular_grid(0.0, 2.4, 0.6)
        t = int(tonic or 0) % 12
        return {"id": _hash(b"notes", "empty", name), "source": {"kind": kind, "name": str(name), "note": "no notes"},
                "duration": 0.0, "bpm": 100.0, "M": int(M), "beat_times": bt, "tonic": t,
                "mode": mode or "major", "key_name": f"{MAJOR_NAMES[t]} major", "key_confidence": 0.0,
                "melody": [], "chroma": [[0.0] * 12 for _ in range(len(bt) - 1)], "has_audio": False}
    ons = [n["on"] for n in mel]
    period, phase = _fit_grid(ons, [n["off"] - n["on"] for n in mel], bpm)
    # beat 0 = the grid line at (or just after, by < 10 % of a beat) the first onset. A grid line before t = 0
    # is snapped to 0 when it is within 10 % of a beat, otherwise beat 0 becomes a shorter first beat [0, t1)
    t0 = float(phase + np.floor((min(ons) - phase) / period + 0.1) * period)
    t_end = max(n["off"] for n in mel)
    if t0 >= -0.1 * period:
        bt = _regular_grid(max(0.0, t0), float(t_end), period)
    else:
        bt = [0.0] + _regular_grid(t0 + period, float(t_end), period)
    t0 = bt[0]
    K = len(bt) - 1
    rows = np.zeros((K, 12))
    for n in mel:
        for k in range(K):
            a, b = max(n["on"], bt[k]), min(n["off"], bt[k + 1])
            if b <= a:
                if bt[k] >= n["off"]:
                    break
                continue
            rows[k, n["midi"] % 12] += b - a
    if tonic is None:
        # final-note cue: tunes usually end on the tonic; adding FINAL_W x the total duration on the last note's pc
        # fixes the pop demo melody (plain Krumhansl: D major; it is G) and keeps bach D / jazz F (quality pass)
        h = _melody_hist(mel)
        h[mel[-1]["midi"] % 12] += FINAL_W * h.sum()
        t, md, key_name, conf = _key_from_profile(h)
        if mode:
            md = mode
    else:
        t, md, conf = int(tonic) % 12, (mode or "major"), 1.0
        key_name = f"{MINOR_NAMES[(t + 9) % 12]} minor" if md == "minor" else f"{MAJOR_NAMES[t]} major"
    payload = json.dumps([[round(n["on"], 4), round(n["off"], 4), n["midi"]] for n in mel]).encode()
    return {
        "id": _hash(b"notes", payload, round(period, 5), t),
        "source": {"kind": kind, "name": str(name), "note": ""},
        "duration": round(float(t_end), 4),
        "bpm": round(60.0 / period, 3), "M": int(M),
        "beat_times": [round(float(b), 5) for b in bt],
        "tonic": int(t), "mode": md, "key_name": key_name, "key_confidence": round(float(conf), 4),
        "melody": _finish_melody(mel, bt),
        "chroma": _rel_rows(rows, t),
        "has_audio": False,
    }
