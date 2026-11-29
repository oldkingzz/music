"""Duet 1.0 "liquid" reshaping of the ORIGINAL audio (numpy/scipy only; librosa is not imported here).

    reshape(sk_audio, settings) -> np.ndarray (float32, sr 22050, length round(len(audio) / tempo))

sk_audio: object (or dict) with .audio, .harmonic, .percussive (same length, mono, sr 22050) and .sr.
settings: tempo (0.6..1.4, speed factor: 0.6 = slower), transpose (-12..12 semitones), perc (0..1 share of the
percussive layer), warmth (0..1). source_level is NOT applied here (the engine owns stem gains).

Method. The HPSS layers are processed separately, each with the method that suits it, then summed:
  harmonic   phase vocoder with identity phase locking (Laroche & Dolson 1999): n_fft 2048, synthesis hop 512,
             instantaneous frequency from two analysis frames exactly one hop apart, every bin's phase locked to
             the nearest spectral peak's phase. Avoids the "phasey" smear of a plain phase vocoder.
  percussive WSOLA (Verhelst & Roelands 1993): 384-sample Hann frames, hop 192 (smaller for fast rates),
             +-128 sample search for the best waveform continuation. Keeps attacks sharp instead of smearing
             them. Measured: every click kept at rates 0.3..2.8, click timing within ~10 ms of s / tempo.
Pitch shift by r = 2^(transpose/12) without duration change: both layers are stretched to N*r samples (rate
tempo/r) and then band-limited FFT-resampled to N = round(len/tempo) samples, which multiplies pitch by r. Both
layers get the same shift, so harmonic leakage in the percussive layer stays in key. Both layers use the same
centred time mapping (input sample s -> output sample s/tempo), so they do not flam against each other or against
synth stems rendered on beat_times/tempo. tempo == 1 and transpose == 0 bypasses stretching exactly.
Finally v1_synth.warmth_filter(warmth): the returned `source` stem is already warmed (do not filter it again).
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft

from . import v1_synth

SR = 22050


# ----------------------------------------------------------------------------------------------- phase vocoder
def _pv_stretch(x, rate, n_out, n_fft=2048, hop=512, chunk=192):
    """Phase-locked phase vocoder. Output has n_out samples; input sample s maps to output s / rate."""
    x = np.asarray(x, dtype=np.float32)
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    if not len(x) or not np.any(x):
        return np.zeros(n_out, dtype=np.float32)
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32)  # periodic Hann
    ha = hop * rate
    P = n_fft + hop  # input padding so that frame start - hop is never negative
    xp = np.concatenate([np.zeros(P, np.float32), x, np.zeros(n_fft * 2 + int(ha) + 2, np.float32)])
    # output index of input sample s: o = (P + s - n_fft/2) / rate + n_fft/2 ; crop offset O = o(s=0)
    O = int(round((P - n_fft / 2) / rate + n_fft / 2))
    n_frames = int(np.ceil((O + n_out + n_fft) / hop)) + 1
    y = np.zeros(n_frames * hop + n_fft, dtype=np.float64)
    wsum = np.zeros_like(y)
    nb = n_fft // 2 + 1
    omega = (2 * np.pi * np.arange(nb) / n_fft * hop).astype(np.float64)
    idx = np.arange(n_fft)
    phi = None
    w2 = (win.astype(np.float64)) ** 2
    max_start = len(xp) - n_fft
    for c0 in range(0, n_frames, chunk):
        ks = np.arange(c0, min(c0 + chunk, n_frames))
        starts = np.minimum(np.round(ks * ha).astype(np.int64), max_start)
        starts = np.maximum(starts, hop)
        f1 = xp[starts[:, None] + idx] * win
        f0 = xp[starts[:, None] - hop + idx] * win
        X1 = np.fft.rfft(f1, axis=1)
        X0 = np.fft.rfft(f0, axis=1)
        mag = np.abs(X1)
        a1 = np.angle(X1)
        dphi = a1 - np.angle(X0) - omega
        dphi -= 2 * np.pi * np.round(dphi / (2 * np.pi))
        adv = omega + dphi
        # spectral peaks (local maxima over +-2 bins)
        m = mag
        pk = np.zeros_like(m, dtype=bool)
        pk[:, 2:-2] = ((m[:, 2:-2] > m[:, 1:-3]) & (m[:, 2:-2] >= m[:, 3:-1]) &
                       (m[:, 2:-2] > m[:, :-4]) & (m[:, 2:-2] >= m[:, 4:]))
        out_frames = np.empty((len(ks), nb), dtype=np.complex128)
        bins = np.arange(nb)
        for j in range(len(ks)):
            if phi is None:
                phi = a1[j].astype(np.float64)
            else:
                theta = phi + adv[j]
                peaks = np.flatnonzero(pk[j])
                if len(peaks) == 0:
                    phi = theta
                else:
                    if len(peaks) > 1:
                        mids = (peaks[:-1] + peaks[1:]) * 0.5
                        owner = peaks[np.searchsorted(mids, bins)]
                    else:
                        owner = np.full(nb, peaks[0])
                    phi = theta[owner] + a1[j] - a1[j, owner]
            out_frames[j] = mag[j] * np.exp(1j * phi)
        frames = np.fft.irfft(out_frames, n_fft, axis=1) * win
        for j, k in enumerate(ks):
            o = k * hop
            y[o:o + n_fft] += frames[j]
            wsum[o:o + n_fft] += w2
        phi = np.mod(phi, 2 * np.pi)
    y /= np.maximum(wsum, 1e-3 * wsum.max())
    return y[O:O + n_out].astype(np.float32)


# ----------------------------------------------------------------------------------------------- WSOLA
def _wsola_stretch(x, rate, n_out, n=384, hop=None, tol=128):
    """WSOLA time stretch. Output n_out samples; input sample s maps to output s / rate (same as _pv_stretch).
    The synthesis hop shrinks for fast rates so the analysis hop never exceeds half a frame (otherwise
    transients falling between frames would be dropped)."""
    if hop is None:
        hop = n // 2 if rate <= 1.0 else max(32, int(n / (2.0 * rate)))
    x = np.asarray(x, dtype=np.float64)
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    if not len(x) or not np.any(x):
        return np.zeros(n_out, dtype=np.float32)
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)  # periodic Hann: sums to 1 at hop n/2
    P = n + tol + hop
    xp = np.concatenate([np.zeros(P), x, np.zeros(2 * n + 2 * tol + int(hop * rate) + 2)])
    O = int(round((P - n / 2) / rate + n / 2))
    n_frames = int(np.ceil((O + n_out + n) / hop)) + 1
    y = np.zeros(n_frames * hop + n)
    wsum = np.zeros_like(y)
    max_start = len(xp) - n - tol - 1
    prev = None  # start of the previous chosen analysis frame
    for k in range(n_frames):
        a = int(round(k * hop * rate))
        a = min(max(a, tol), max_start)
        if prev is None:
            s = a
        else:
            nat = prev + hop  # natural continuation of the previous frame
            if nat + n > len(xp):
                s = a
            else:
                tmpl = xp[nat:nat + n] * win
                seg = xp[a - tol:a + tol + n]
                e = float(np.dot(tmpl, tmpl))
                if e < 1e-12:
                    s = a
                else:
                    c = np.correlate(seg, tmpl, mode="valid")
                    s = a - tol + int(np.argmax(c))
        o = k * hop
        y[o:o + n] += xp[s:s + n] * win
        wsum[o:o + n] += win
        prev = s
    y /= np.maximum(wsum, 1e-3)
    return y[O:O + n_out].astype(np.float32)


# ----------------------------------------------------------------------------------------------- resample
def _fft_resample(x, n_out):
    """Band-limited resampling of x to exactly n_out samples (zero padded on both sides against wrap-around)."""
    x = np.asarray(x, dtype=np.float64)
    n_in = len(x)
    if n_in == n_out:
        return x.astype(np.float32)
    if n_in == 0 or n_out <= 0:
        return np.zeros(max(n_out, 0), dtype=np.float32)
    ratio = n_out / n_in
    pad = 1024
    total = sfft.next_fast_len(n_in + 2 * pad, real=True)
    xp = np.zeros(total)
    xp[pad:pad + n_in] = x
    m = int(round(total * ratio))
    X = sfft.rfft(xp)
    nb = m // 2 + 1
    Y = np.zeros(nb, dtype=np.complex128)
    k = min(nb, len(X))
    Y[:k] = X[:k]
    if m < total and m % 2 == 0:
        Y[-1] = Y[-1].real  # Nyquist bin of the shorter signal
    yp = sfft.irfft(Y, m) * (m / total)
    o = int(round(pad * ratio))
    out = yp[o:o + n_out]
    if len(out) < n_out:
        out = np.concatenate([out, np.zeros(n_out - len(out))])
    return out.astype(np.float32)


# ----------------------------------------------------------------------------------------------- public
def _get(obj, name):
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _fit(y, n):
    y = np.asarray(y, dtype=np.float32)
    if len(y) >= n:
        return y[:n]
    return np.concatenate([y, np.zeros(n - len(y), np.float32)])


def stretch_shift(x, tempo, transpose, method="pv"):
    """Time-stretch by `tempo` (speed) and pitch-shift by `transpose` semitones, independently.
    Output length round(len(x) / tempo). method "pv" (tonal) or "wsola" (percussive)."""
    x = np.asarray(x, dtype=np.float32)
    n_out = int(round(len(x) / tempo))
    if abs(tempo - 1.0) < 1e-6 and abs(transpose) < 1e-6:
        return _fit(x, n_out)
    r = 2.0 ** (transpose / 12.0)
    n_mid = int(round(n_out * r))
    rate = len(x) / n_mid if n_mid else 1.0  # exact rate so that the stretched signal spans n_mid samples
    fn = _pv_stretch if method == "pv" else _wsola_stretch
    mid = fn(x, rate, n_mid)
    return _fft_resample(mid, n_out)


def reshape(sk_audio, settings):
    """Mix harmonic + perc * percussive, stretch by tempo, shift by transpose, then warmth (see module doc)."""
    s = settings or {}
    tempo = float(np.clip(float(s.get("tempo", 1.0)), 0.25, 4.0))
    transpose = float(np.clip(float(s.get("transpose", 0.0)), -24.0, 24.0))
    perc = float(np.clip(float(s.get("perc", 1.0)), 0.0, 1.0))
    warmth = float(np.clip(float(s.get("warmth", 0.5)), 0.0, 1.0))
    audio = _get(sk_audio, "audio")
    harm = _get(sk_audio, "harmonic")
    percl = _get(sk_audio, "percussive")
    if audio is None:
        audio = harm if harm is not None else np.zeros(0, np.float32)
    audio = np.asarray(audio, dtype=np.float32)
    if harm is None or percl is None:
        harm, percl = audio, np.zeros_like(audio)
    harm = _fit(harm, len(audio))
    percl = _fit(percl, len(audio))
    n_out = int(round(len(audio) / tempo))
    if n_out == 0:
        return np.zeros(0, dtype=np.float32)
    yh = stretch_shift(harm, tempo, transpose, "pv")
    if perc > 1e-4 and np.any(percl):
        yp = stretch_shift(percl, tempo, transpose, "wsola")
        y = yh + perc * yp
    else:
        y = yh
    y = v1_synth.warmth_filter(y, warmth)
    return np.nan_to_num(_fit(y, n_out)).astype(np.float32)
