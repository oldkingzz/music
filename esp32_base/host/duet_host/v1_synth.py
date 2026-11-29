"""Duet 1.0 note synthesis (numpy/scipy only, 22050 Hz mono float32).

Public API (contract V1_CONTRACT.md section 4):
    render_stem(events, beat_times, instrument, settings, n_samples=None, tail=0.0) -> np.ndarray
    ambience(kind, n_samples, seed) -> np.ndarray            kind in "rain" | "room" | "none"
    reverb(y, amount, tail=False) -> np.ndarray
    warmth_filter(y, warmth) -> np.ndarray
    mix_safe(stems) -> float                                 one gain for all stems, sum peak <= -1 dBFS
    stem_instrument(stem, settings) -> str                   helper: which instrument plays which stem

Instruments (each note is rendered independently and added; every envelope starts at 0 and ends at exactly 0):
    epiano       2-operator phase-modulation (FM) electric piano, ratio 1:1 with a decaying index, a second pair
                 detuned by +3 cents, a short 14:1 "tine" transient on lower notes, soft 4.8 Hz tremolo.
    pad          three detuned band-limited saws (polyBLEP) + a sine, long attack/release; the stem goes through a
                 slow low-pass made by crossfading two statically filtered copies under a slow LFO (no coefficient
                 switching, so no zipper clicks).
    bass         sine + a little 2nd/3rd harmonic, soft saturation before the envelope, short pluck envelope.
    lead         soft additive tone (odd-heavy 1/h^2), brightness settles after onset, vibrato fades in after 0.2 s.
    pluck        additive plucked string: pluck-position spectrum, higher partials decay faster.
    wavetable061 the 0.6.1 device sound, ported from firmware/libraries/DuetCore/src/duet_synth.cpp: the same
                 8-harmonic single-cycle table with linear interpolation, 5 ms attack, decay tau 1.2 s to a 0.25
                 floor while held, release tau 60 ms, amp = 0.3 + 0.7 vel, master 0.30 (firmware: 0.35;
                 lowered so a full-velocity triad stays below 1.0). Static timbre on purpose.
                 (The firmware envelope is not perfectly flat: it decays to the 0.25 floor. Ported as is.)

Timing: events are in beats (b_on, b_off); a beat position is mapped to seconds by linear interpolation through
`beat_times` (already tempo-scaled by the caller), extrapolated with the last beat interval. render_stem ignores
settings["tempo"] and settings["transpose"]: events carry final midi, beat_times carry the tempo.
Stem length: n_samples if given, else round(beat_times[-1] * SR) + round(tail * SR). When tail == 0 (also with
n_samples) the last 5 ms are faded so a truncated note does not click at the end of the file; with tail > 0 nothing is faded (loop renders
wrap the tail themselves).

Levels: a single note at vel 1 peaks at about 0.2-0.3 so a 3-4 note chord stays below 1.0. The engine is expected
to apply warmth_filter and reverb per note stem (NOT warmth again on `source`: v1_liquid.reshape already applies it;
reverb on `source` is fine), then compute mix_safe over the processed stems and apply that one gain
to every stem (so the browser's sample-synchronous sum never clips).
"""
from __future__ import annotations

import functools

import numpy as np
from scipy import signal

SR = 22050
INSTRUMENTS = ("epiano", "pad", "bass", "lead", "pluck", "wavetable061")
_TWO_PI = 2.0 * np.pi


# ----------------------------------------------------------------------------------------------- helpers
def midi_hz(m):
    return 440.0 * 2.0 ** ((np.asarray(m, dtype=float) - 69.0) / 12.0)


def _beat_to_sec(b, beat_times):
    bt = np.asarray(beat_times, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(bt) < 2:
        return b * 0.5
    k = np.arange(len(bt), dtype=float)
    t = np.interp(b, k, bt)
    d0 = bt[1] - bt[0]
    d1 = bt[-1] - bt[-2]
    t = np.where(b < 0, bt[0] + b * d0, t)
    t = np.where(b > k[-1], bt[-1] + (b - k[-1]) * d1, t)
    return t


def _release_curve(n, tau_s):
    """Exponential release that is forced to exactly 0 at the last sample (no truncation click)."""
    if n <= 0:
        return np.zeros(0)
    t = np.arange(n) / SR
    lin = 1.0 - np.arange(n) / max(n - 1, 1)
    return np.exp(-t / tau_s) * lin


def _attack_curve(n):
    """Raised-cosine attack: starts at 0 with zero slope."""
    if n <= 0:
        return np.zeros(0)
    x = np.arange(n) / n
    return 0.5 - 0.5 * np.cos(np.pi * x)


def _gate_env(n_hold, n_rel, attack_s, body, rel_tau):
    """Envelope of a held note: raised-cosine attack, `body(t)` while held, release from the level reached.
    `body` is a callable of time in seconds for the held part (length n_hold)."""
    t = np.arange(n_hold) / SR
    e = body(t)
    na = min(int(attack_s * SR), n_hold)
    if na > 0:
        e[:na] *= _attack_curve(na)
    last = e[-1] if n_hold else 0.0
    if n_rel > 0:
        r = _release_curve(n_rel, rel_tau) * last
        e = np.concatenate([e, r])
    elif n_hold:
        # no release room: fade the last 3 ms
        nf = min(int(0.003 * SR), n_hold)
        e[-nf:] *= np.linspace(1.0, 0.0, nf)
    return e


def _vel_amp(vel):
    v = float(np.clip(vel, 0.0, 1.0))
    return 0.15 + 0.85 * v ** 1.3


# ----------------------------------------------------------------------------------------------- instruments
def _note_epiano(f, dur, vel, t0, rng):
    rel = 0.35
    n_hold = max(int(dur * SR), 1)
    n_rel = int(rel * SR)
    n = n_hold + n_rel
    t = np.arange(n) / SR
    # amplitude: quick bloom then slow pitch-dependent decay (lower notes ring longer)
    tau_slow = float(np.clip(2.6 * (261.6 / f) ** 0.6, 0.6, 4.5))
    env = _gate_env(n_hold, n_rel, 0.004,
                    lambda tt: 0.35 * np.exp(-tt / 0.12) + 0.65 * np.exp(-tt / tau_slow), 0.09)
    # FM index: bright attack that mellows; velocity opens it; Carson bandwidth kept under ~8 kHz (no aliasing)
    i_max = max(0.0, 8000.0 / f - 1.0)
    i0 = min(2.4 * (0.35 + 0.65 * vel), i_max)
    tau_i = float(np.clip(0.45 * (261.6 / f) ** 0.4, 0.12, 0.7))
    index = i0 * np.exp(-t / tau_i) + min(0.25, i_max)
    ph = _TWO_PI * f * t + rng.uniform(0, _TWO_PI)
    y = np.sin(ph + index * np.sin(ph))
    f2 = f * 2.0 ** (3.0 / 1200.0)
    ph2 = _TWO_PI * f2 * t + rng.uniform(0, _TWO_PI)
    y += 0.55 * np.sin(ph2 + 0.8 * index * np.sin(ph2))
    # tine: 14:1 modulator, decays in ~25 ms, only where its sidebands stay below Nyquist
    if f * 15.0 < 0.45 * SR:
        tine = np.sin(ph + 0.9 * np.exp(-t / 0.025) * np.sin(14.0 * ph)) - np.sin(ph)
        y += 0.5 * vel * tine * np.exp(-t / 0.04)
    trem = 1.0 + 0.07 * np.sin(_TWO_PI * 4.8 * (t + t0))
    return 0.155 * _vel_amp(vel) * y * env * trem


def _polyblep_saw(f, n, phase0):
    dt = f / SR
    p = (phase0 + dt * np.arange(n)) % 1.0
    y = 2.0 * p - 1.0
    # polyBLEP correction around the discontinuity
    a = p < dt
    x = p[a] / dt
    y[a] -= x + x - x * x - 1.0
    b = p > 1.0 - dt
    x = (p[b] - 1.0) / dt
    y[b] -= x * x + x + x + 1.0
    return y


def _note_pad(f, dur, vel, t0, rng):
    rel = 1.6
    n_hold = max(int(dur * SR), 1)
    n_rel = int(rel * SR)
    n = n_hold + n_rel
    att = min(0.6, max(0.08, 0.5 * dur))
    env = _gate_env(n_hold, n_rel, att, lambda tt: np.ones_like(tt), 0.45)
    y = np.zeros(n)
    for cents, g in ((-9.0, 0.33), (0.0, 0.34), (8.0, 0.33)):
        y += g * _polyblep_saw(f * 2.0 ** (cents / 1200.0), n, rng.uniform())
    t = np.arange(n) / SR
    y = 0.55 * y + 0.75 * np.sin(_TWO_PI * f * t + rng.uniform(0, _TWO_PI))
    return 0.14 * _vel_amp(vel) * y * env


def _note_bass(f, dur, vel, t0, rng):
    rel = 0.12
    n_hold = max(int(dur * SR), 1)
    n_rel = int(rel * SR)
    n = n_hold + n_rel
    t = np.arange(n) / SR
    ph = _TWO_PI * f * t
    y = np.sin(ph) + 0.22 * np.sin(2.0 * ph) + 0.06 * np.sin(3.0 * ph)
    y = np.tanh(1.3 * y) / np.tanh(1.3)  # saturation before the envelope; symmetric -> no DC
    env = _gate_env(n_hold, n_rel, 0.006,
                    lambda tt: (0.4 + 0.6 * np.exp(-tt / 0.16)) * np.exp(-tt / 3.0), 0.04)
    return 0.25 * _vel_amp(vel) * y * env


def _note_lead(f, dur, vel, t0, rng):
    rel = 0.25
    n_hold = max(int(dur * SR), 1)
    n_rel = int(rel * SR)
    n = n_hold + n_rel
    t = np.arange(n) / SR
    depth = 14.0 * np.clip((t - 0.2) / 0.4, 0.0, 1.0)  # cents, fades in after onset
    inst = f * 2.0 ** (depth * np.sin(_TWO_PI * 5.1 * t) / 1200.0)
    ph = _TWO_PI * np.cumsum(inst) / SR + rng.uniform(0, _TWO_PI)
    bright = 0.65 + 0.35 * np.exp(-t / 0.25)
    y = np.zeros(n)
    for h in range(1, 9):
        if h * f >= 0.45 * SR:
            break
        a = (1.0 if h % 2 else 0.45) / (h * h)
        if h >= 3:
            a = a * bright
        y += a * np.sin(h * ph)
    env = _gate_env(n_hold, n_rel, 0.03, lambda tt: 0.85 + 0.15 * np.exp(-tt / 0.3), 0.08)
    return 0.21 * _vel_amp(vel) * y * env


def _note_pluck(f, dur, vel, t0, rng):
    rel = 0.15
    n_hold = max(int(dur * SR), 1)
    n_rel = int(rel * SR)
    n = n_hold + n_rel
    t = np.arange(n) / SR
    tau1 = float(np.clip(1.4 * (220.0 / f) ** 0.5, 0.3, 2.5))
    p = 0.18
    y = np.zeros(n)
    for h in range(1, 17):
        if h * f >= 0.45 * SR:
            break
        a = abs(np.sin(np.pi * h * p)) / h ** 1.2
        tau = tau1 / (1.0 + 0.12 * (h - 1) ** 1.5)
        y += a * np.exp(-t / tau) * np.sin(_TWO_PI * h * f * t + rng.uniform(0, _TWO_PI))
    env = _gate_env(n_hold, n_rel, 0.003, lambda tt: np.ones_like(tt), 0.05)
    return 0.21 * _vel_amp(vel) * y * env


@functools.lru_cache(maxsize=1)
def _table061():
    harm = np.array([1.0, 0.55, 0.35, 0.22, 0.14, 0.09, 0.05, 0.03])
    x = _TWO_PI * np.arange(2048) / 2048.0
    w = sum(harm[h] * np.sin((h + 1) * x) for h in range(8))
    w = w / np.abs(w).max()
    return np.concatenate([w, w[:1]])


def _note_wavetable061(f, dur, vel, t0, rng):
    # firmware: release multiplies by exp(-1/(0.06 sr)) per sample until 0.0005 -> about 0.46 s
    rel = 0.06 * np.log(1.0 / 0.0005)
    n_hold = max(int(dur * SR), 1)
    n_rel = int(rel * SR)
    n = n_hold + n_rel
    table = _table061()
    pos = (f / SR * 2048.0 * np.arange(n)) % 2048.0  # firmware starts at phase 0
    i = pos.astype(np.int64)
    fr = pos - i
    s = table[i] + (table[i + 1] - table[i]) * fr
    t = np.arange(n_hold) / SR
    att = np.minimum(1.0, (np.arange(n_hold) + 1) / (0.005 * SR))
    dec = np.maximum(np.exp(-t / 1.2), 0.25)
    hold = att * dec
    lvl = hold[-1]
    r = lvl * np.exp(-np.arange(n_rel) / (0.06 * SR))
    nf = min(int(0.002 * SR), n_rel)  # firmware hard-stops at 0.0005; ramp the last 2 ms to exactly 0
    if nf:
        r[-nf:] *= np.linspace(1.0, 0.0, nf)
    env = np.concatenate([hold, r])
    # firmware attack is linear from 0 in 5 ms: first sample is 1/110 of full scale, not a click
    return _GAIN061 * (0.3 + 0.7 * vel) * s * env


# firmware master volume is 0.35 (SY_PLAY_VOLUME); 0.30 here so a triad at full velocity stays below 1.0
_GAIN061 = 0.30

_NOTE_FUNCS = {
    "epiano": _note_epiano, "pad": _note_pad, "bass": _note_bass, "lead": _note_lead,
    "pluck": _note_pluck, "wavetable061": _note_wavetable061,
}


# ----------------------------------------------------------------------------------------------- stems
def _lfo_lowpass(y, lo_hz=900.0, hi_hz=3200.0, period_s=11.0):
    """Slow low-pass: crossfade of two statically filtered copies, weight following a slow sine LFO."""
    if not len(y):
        return y
    sos_lo = signal.butter(2, lo_hz, fs=SR, output="sos")
    sos_hi = signal.butter(2, hi_hz, fs=SR, output="sos")
    a = signal.sosfilt(sos_lo, y)
    b = signal.sosfilt(sos_hi, y)
    w = 0.5 - 0.5 * np.cos(_TWO_PI * np.arange(len(y)) / (period_s * SR))
    return (1.0 - w) * a + w * b


def stem_instrument(stem, settings=None):
    """Which instrument plays a note stem. voice "cdr061" -> everything on wavetable061."""
    s = settings or {}
    if s.get("voice") == "cdr061":
        return "wavetable061"
    if stem == "melody":
        return "lead"
    if stem == "harmony":
        return "epiano"
    if stem == "bass":
        return "bass"
    if stem == "chords":
        return {"block": "epiano", "arp": "pluck", "epiano": "epiano", "pad": "pad",
                "sparse": "epiano"}.get(s.get("texture", "epiano"), "epiano")
    return "epiano"


def render_stem(events, beat_times, instrument, settings=None, n_samples=None, tail=0.0):
    """Render note events (in beats) to a mono float32 stem. See module docstring."""
    if instrument not in _NOTE_FUNCS:
        raise ValueError("unknown instrument %r" % (instrument,))
    s = settings or {}
    bt = list(beat_times) if beat_times is not None else [0.0]
    end = float(bt[-1]) if len(bt) else 0.0
    n = int(n_samples) if n_samples is not None else int(round(end * SR)) + int(round(float(tail) * SR))
    out = np.zeros(max(n, 0), dtype=np.float64)
    if n <= 0:
        return out.astype(np.float32)
    evs = list(events or [])
    if evs:
        rng = np.random.default_rng(int(s.get("seed", 0)) * 7919 + INSTRUMENTS.index(instrument))
        ons = _beat_to_sec([e["b_on"] for e in evs], bt)
        offs = _beat_to_sec([e["b_off"] for e in evs], bt)
        fn = _NOTE_FUNCS[instrument]
        for e, t_on, t_off in zip(evs, ons, offs):
            i0 = int(round(t_on * SR))
            if i0 >= n:
                continue
            dur = max(float(t_off - t_on), 0.03)
            f = float(midi_hz(e["midi"]))
            vel = float(np.clip(e.get("vel", 0.8), 0.0, 1.0))
            y = fn(f, dur, vel, float(t_on), rng)
            if i0 < 0:
                y = y[-i0:]
                i0 = 0
            m = min(len(y), n - i0)
            if m > 0:
                out[i0:i0 + m] += y[:m]
        if instrument == "pad":
            out = _lfo_lowpass(out)
    if not tail:
        nf = min(int(0.005 * SR), n)
        out[-nf:] *= np.linspace(1.0, 0.0, nf)
    return np.nan_to_num(out).astype(np.float32)


# ----------------------------------------------------------------------------------------------- ambience
def _pink(rng, n):
    """Pink-ish noise by FFT shaping (1/sqrt(f))."""
    w =rng.standard_normal(n)
    W = np.fft.rfft(w)
    fr = np.fft.rfftfreq(n, 1.0 / SR)
    fr[0] = fr[1] if n > 1 else 1.0
    W /= np.sqrt(fr / 100.0)
    y = np.fft.irfft(W, n)
    return y / (np.std(y) + 1e-12)


def ambience(kind, n_samples, seed=0):
    """Synthesized ambience (no samples). "rain": filtered noise bed + sparse droplets with resonant decays;
    "room": dark, softly breathing room tone; anything else: zeros. Deterministic per seed. RMS about 0.05-0.1."""
    n = int(n_samples)
    if n <= 0 or kind not in ("rain", "room"):
        return np.zeros(max(n, 0), dtype=np.float32)
    rng = np.random.default_rng([int(seed), 1 if kind == "rain" else 2])
    t = np.arange(n) / SR
    if kind == "room":
        bed = _pink(rng, n)
        bed = signal.sosfilt(signal.butter(2, [40.0, 420.0], btype="band", fs=SR, output="sos"), bed)
        swell = 1.0 + 0.2 * np.sin(_TWO_PI * (t / 9.0 + rng.uniform()))
        y = bed * swell
        y = 0.05 * y / (np.std(y) + 1e-12)
    else:
        bed = _pink(rng, n)
        bed = signal.sosfilt(signal.butter(2, [500.0, 7000.0], btype="band", fs=SR, output="sos"), bed)
        swell = 1.0 + 0.25 * np.sin(_TWO_PI * (t / 7.3 + rng.uniform())) \
            + 0.1 * np.sin(_TWO_PI * (t / 2.9 + rng.uniform()))
        y = 0.045 * bed / (np.std(bed) + 1e-12) * swell
        # droplets: Poisson onsets, damped resonant sinusoids, some with a small downward pitch glide
        rate = 22.0
        n_drops = rng.poisson(rate * n / SR)
        pos = np.sort(rng.integers(0, n, n_drops))
        for p in pos:
            fr = rng.uniform(1400.0, 5200.0) if rng.uniform() < 0.8 else rng.uniform(300.0, 900.0)
            tau = rng.uniform(0.004, 0.02)
            L = min(int(tau * 6 * SR), n - p)
            if L <= 4:
                continue
            tt = np.arange(L) / SR
            glide = fr * (1.0 + 0.25 * np.exp(-tt / 0.01))
            ph = _TWO_PI * np.cumsum(glide) / SR
            a = rng.uniform(0.01, 0.06) * rng.uniform() ** 2
            d = a * np.sin(ph) * np.exp(-tt / tau) * np.minimum(1.0, np.arange(L) / 8.0)
            y[p:p + L] += d
    nf = min(int(0.02 * SR), n // 2)
    if nf:
        y[:nf] *= np.linspace(0.0, 1.0, nf)
        y[-nf:] *= np.linspace(1.0, 0.0, nf)
    return np.clip(y, -0.9, 0.9).astype(np.float32)


# ----------------------------------------------------------------------------------------------- reverb
@functools.lru_cache(maxsize=16)
def _reverb_ir(amount_q):
    amount = amount_q / 100.0
    rt60 = 0.6 + 2.6 * amount
    n = int((rt60 * 1.1 + 0.03) * SR)
    rng = np.random.default_rng(1234)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    # frequency-dependent decay: high band decays faster than the low band
    lo = signal.sosfilt(signal.butter(2, 2500.0, fs=SR, output="sos"), noise)
    hi = noise - lo
    ir = lo * np.exp(-6.91 * t / rt60) + 0.5 * hi * np.exp(-6.91 * t / (0.45 * rt60))
    pre = int(0.012 * SR)
    ir[:pre] = 0.0
    ramp = int(0.01 * SR)
    ir[pre:pre + ramp] *= np.linspace(0.0, 1.0, ramp)
    # a few early reflections
    for d_ms, g in ((7.0, 0.5), (13.0, -0.35), (19.0, 0.28), (29.0, -0.2), (37.0, 0.15)):
        ir[int(d_ms * 1e-3 * SR)] += g * 3.0
    # high-pass the wet path (~150 Hz) so the bass stays clean
    ir = signal.sosfilt(signal.butter(2, 150.0, btype="high", fs=SR, output="sos"), ir)
    ir /= np.sqrt(np.sum(ir ** 2)) + 1e-12
    return ir.astype(np.float64)


def reverb(y, amount, tail=False):
    """Convolution reverb with a synthesized, exponentially decaying filtered-noise IR (RT60 0.6 .. 3.2 s).
    amount 0 returns y unchanged. Roughly level-preserving. tail=True returns len(y) + IR length samples."""
    y = np.asarray(y, dtype=np.float64)
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 1e-3 or not len(y):
        return y.astype(np.float32)
    ir = _reverb_ir(int(round(amount * 100)))
    wet = signal.fftconvolve(y, ir)
    dry_g = 1.0 - 0.35 * amount
    wet_g = 0.55 * amount
    if tail:
        out = wet * wet_g
        out[:len(y)] += dry_g * y
    else:
        out = dry_g * y + wet_g * wet[:len(y)]
    return out.astype(np.float32)


# ----------------------------------------------------------------------------------------------- warmth
def _shelf_sos(kind, f0, gain_db, q=0.707):
    """RBJ cookbook shelf biquad as one sos row."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = _TWO_PI * f0 / SR
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    sa = 2.0 * np.sqrt(A) * alpha
    if kind == "low":
        b0 = A * ((A + 1) - (A - 1) * cw + sa)
        b1 = 2 * A * ((A - 1) - (A + 1) * cw)
        b2 = A * ((A + 1) - (A - 1) * cw - sa)
        a0 = (A + 1) + (A - 1) * cw + sa
        a1 = -2 * ((A - 1) + (A + 1) * cw)
        a2 = (A + 1) + (A - 1) * cw - sa
    else:
        b0 = A * ((A + 1) + (A - 1) * cw + sa)
        b1 = -2 * A * ((A - 1) + (A + 1) * cw)
        b2 = A * ((A + 1) + (A - 1) * cw - sa)
        a0 = (A + 1) - (A - 1) * cw + sa
        a1 = 2 * ((A - 1) - (A + 1) * cw)
        a2 = (A + 1) - (A - 1) * cw - sa
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def warmth_filter(y, warmth):
    """warmth 1 = dark/warm: low-pass near 2.2 kHz + low shelf +4 dB at 220 Hz.
    warmth 0.5 = close to neutral (low-pass near 8 kHz, no shelf). warmth 0 = bright: high shelf +3 dB at 3.5 kHz
    and a slight low cut. Causal, stateless."""
    y = np.asarray(y, dtype=np.float64)
    if not len(y):
        return y.astype(np.float32)
    w = float(np.clip(warmth, 0.0, 1.0))
    sos = []
    if w > 0.5:
        x = (w - 0.5) / 0.5
        fc = 8000.0 * (2200.0 / 8000.0) ** x
        sos.append(signal.butter(2, fc, fs=SR, output="sos"))
        sos.append(_shelf_sos("low", 220.0, 4.0 * x))
    else:
        x = (0.5 - w) / 0.5
        sos.append(signal.butter(2, 8000.0 + 2000.0 * x, fs=SR, output="sos"))
        if x > 0:
            sos.append(_shelf_sos("high", 3500.0, 3.0 * x))
            sos.append(_shelf_sos("low", 180.0, -2.0 * x))
    out = signal.sosfilt(np.vstack(sos), y)
    return out.astype(np.float32)


# ----------------------------------------------------------------------------------------------- mixing
def mix_safe(stems, ceiling_db=-1.0):
    """One gain (<= 1) for all stems so that their sample-aligned sum peaks at or below `ceiling_db` dBFS.
    `stems`: dict name -> array or a list of arrays (different lengths are zero-padded). Silence -> 1.0."""
    arrs = list(stems.values()) if isinstance(stems, dict) else list(stems)
    arrs = [np.asarray(a, dtype=np.float64) for a in arrs if a is not None and len(a)]
    if not arrs:
        return 1.0
    n = max(len(a) for a in arrs)
    acc = np.zeros(n)
    for a in arrs:
        acc[:len(a)] += a
    peak = float(np.max(np.abs(acc)))
    if not np.isfinite(peak) or peak <= 1e-9:
        return 1.0
    ceiling = 10.0 ** (ceiling_db / 20.0)
    return float(min(1.0, ceiling / peak))


def integrated_lufs(y):
    """Integrated loudness (LUFS, ITU-R BS.1770 style) of a mono signal at SR: K-weighting (high shelf +4 dB at
    1681 Hz, high-pass 38 Hz), 400 ms blocks with 75 % overlap, absolute gate -70 LUFS, relative gate -10 LU.
    An approximation at 22.05 kHz (the BS.1770 filters are specified at 48 kHz); -70.0 for silence / < 0.4 s."""
    x = np.asarray(y, dtype=np.float64)
    B, H = int(0.4 * SR), int(0.1 * SR)
    if len(x) < B or not np.isfinite(x).all():
        return -70.0
    sos = np.vstack([_shelf_sos("high", 1681.0, 4.0, 0.71), signal.butter(2, 38.0, btype="high", fs=SR, output="sos")])
    k = signal.sosfilt(sos, x) ** 2
    cs = np.concatenate([[0.0], np.cumsum(k)])
    starts = np.arange(0, len(x) - B + 1, H)
    ms = (cs[starts + B] - cs[starts]) / B
    lk = -0.691 + 10.0 * np.log10(ms + 1e-20)
    g = ms[lk > -70.0]
    if not len(g):
        return -70.0
    rel = -0.691 + 10.0 * np.log10(g.mean()) - 10.0
    g2 = ms[(lk > -70.0) & (lk > rel)]
    return float(-0.691 + 10.0 * np.log10(g2.mean())) if len(g2) else -70.0

