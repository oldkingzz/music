"""The take just recorded on the board -> a song entry in the bundle's shape (VERIFY_CONTRACT.md section 5).

    entry = render_recorded(notes, tonic=None, bpm=None, out_dir=None, *, bank_dir=None, reverb=False, seed=0)

notes: the take's cleaned notes, [{"midi", "on_ms", "off_ms"}] (take.py) or [{"midi", "on", "off"}] in seconds.

What happens, in order:
1. Timing. Notes are sorted; a leading rest is cut to LEAD_S (the take may start on a rest).
2. Beats, key and chords: the project's own path, exactly as v1_engine.open_notes does it: v1_analyze.analyze_notes
   (beat grid from the onsets, Krumhansl key with the final-note cue), v1_hmm.beat_obs of the melody (melody mode:
   the evidence the HMM's tables were trained on), v1_hmm.chords_from_obs (Viterbi), v1_tension for the arranger's
   busy / sparse choice. Pickup assumed 0 (the first note is beat 1), 4/4. The grid is extended to the end of the
   bar that holds the last note, repeating the last chord.
3. The third guard of colab/c3_lib.third_evidence, melody half only (there is no backing to read chroma from): a
   chord's third (major or minor above the HMM root) is played only where the melody sings it for at least 0.2 s and
   at least 2x the other third inside that chord; otherwise the chord is root-fifth-octave (open). vii° keeps its
   diminished triad when the melody says minor.
4. The arrangement: a plain-Python port of colab/c3_lib.arrange (night=False): piano left-hand root at each chord
   change and bar start, fifth on beat 3 of a held chord, right-hand close triad by voice leading inside a register
   window kept 3 semitones clear of the melody, broken-chord eighths (busy when tension > 0.45), sustain pedal lifted
   15 ms before each chord change; cello root C2..G3 per chord, re-bowed every bar of a long chord, CC11 swell.
   Timing jitter N(0, 7 ms) clipped at 15 ms and velocity noise with a fixed seed. Section energy: the Colab side
   read it from the recording's mix per beat; a take has no mix, so a constant mid energy ENERGY is used.
5. Audio from the note bank (songs/bundle/<newest>/notebank/): each event plays the file of its pitch at the nearest
   velocity layer, scaled by the bank's measured velocity curve (level(v) - level(layer)); a pitch outside the bank
   uses the nearest bank pitch, transposed by resampling (counted in the entry). Each file starts 1 ms before its
   measured onset, so it is placed 1 ms before the intended time. Piano notes ring until the pedal lifts (next chord
   change) and are then damped over the bank's piano end fade; cello notes are released over CELLO_RELEASE_S at
   note-off, with the CC11 swell 64 -> 104 at 45 % -> 76 applied as a gain from the bank's measured CC11 curve
   relative to the bank's CC11 100.
6. Melody stem: v1_synth wavetable061, the port of the board's own wavetable (the sound the board plays a take back
   with), rendered at 22050 Hz and resampled to the bank's rate with a polyphase filter.
7. Levels, as the bundle's piano_cello sits under a voice: melody at MELODY_LUFS (the bundle's vocals measure about
   -20 LUFS with the same meter), piano_cello at melody - 6.32 LU (the bank's documented rule for an unaccompanied
   song), then one gain for both so that their sum peaks at or below -1 dBFS (recorded as gain_db).
8. Reverb: OFF by default. The bank ships an estimated impulse response (its own check: residual -6.8 dB, i.e. a
   rough estimate, and FluidSynth's send curve is not measured); nobody has listened to it here. reverb=True adds
   dry * IR * ir_scale_to_unity * CC91/127 (piano 50, cello 64), as notebank.json describes.
9. Output in out_dir (default songs/recorded/<stamp>/, refused when it already holds files): orig/vocal_orig.flac and
   orig/acc_piano_cello.flac (FLAC 16-bit at the bank's rate, the same length; the melody mono, the backing
   dual-mono stereo as the bundle's non-vocal stems are stereo), song.json (the entry),
   bundle.json (a one-song bundle that product_bundle.validate accepts) and DONE written last. File paths in the
   entry are relative to out_dir.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from scipy import signal

from . import v1_analyze, v1_hmm, v1_synth, v1_tension
from .v1_theory import CT, MAJOR, chord_name, roman

ROOT = Path(__file__).resolve().parents[2]
SONGS = ROOT / "songs"

LEAD_S = 0.4                  # silence kept before the first note
TAIL_S = 2.5                  # after the last beat: room for the piano / cello decay
END_FADE_S = 0.5
ENERGY = 0.5                  # constant section energy (no mix to measure on a take)
MELODY_LUFS = -20.0
BACKING_OFFSET_LU = -6.32     # notebank.json: unaccompanied song, piano_cello = vocal - 6.32 LU
PEAK_CEIL_DB = -1.0
MELODY_VEL = 0.8
CELLO_RELEASE_S = 0.25
PEDAL_LIFT_S = 0.015
VOCAL_MIN_S, VOCAL_RATIO = 0.2, 2.0       # c3_lib.third_evidence, vocal half
PC = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
MAX_TAKE_S = 120.0


# ---------------------------------------------------------------------------------------------------- note bank
def find_bank(songs_dir=None):
    """Newest songs/bundle/<stamp>/notebank/ that has notebank.json (None when there is none)."""
    base = Path(songs_dir or SONGS) / "bundle"
    if not base.is_dir():
        return None
    for d in sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True):
        nb = d / "notebank"
        if (nb / "notebank.json").is_file():
            return nb
    return None


def _curve(d):
    pts = sorted((float(k), float(v)) for k, v in (d or {}).items())
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


class Bank:
    """notebank.json + lazily decoded files (float32 mono at bank.sr, cached per file)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "notebank.json").read_text(encoding="utf-8"))
        self.sr = int(self.meta["sr"])
        self.index = {}
        for n in self.meta.get("notes", []):
            self.index.setdefault(n["instrument"], {}).setdefault(int(n["midi"]), {})[int(n["velocity"])] = n
        dyn = self.meta.get("dynamics", {}).get("curves", {})
        self.vel_curve = {"piano": _curve(dyn.get("piano_velocity_to_rms_dbfs_first_500ms_midi60")),
                          "cello": _curve(dyn.get("cello_velocity_to_rms_dbfs_first_500ms_midi48"))}
        self.cc11_curve = _curve(dyn.get("cello_cc11_to_rms_dbfs_midi48_v72"))
        ins = self.meta.get("instruments", {})
        self.cc11_ref = float(ins.get("cello", {}).get("cc11", 100))
        self.end_fade = {k: float(v.get("end_fade_s", 0.1)) for k, v in ins.items()}
        self._cache = {}
        self.fallbacks = 0

    def pitches(self, inst):
        return sorted(self.index.get(inst, {}))

    def level_db(self, inst, vel):
        x, y = self.vel_curve.get(inst, (None, None))
        if x is None or not len(x):
            return 20 * math.log10(max(vel, 1) / 127.0) * 2.0      # no curve: a plausible square law
        return float(np.interp(vel, x, y))

    def cc11_db(self, val):
        x, y = self.cc11_curve
        if not len(x):
            return 0.0
        return float(np.interp(val, x, y) - np.interp(self.cc11_ref, x, y))

    def _load(self, rel):
        y = self._cache.get(rel)
        if y is None:
            import soundfile as sf
            p = self.folder / rel
            y, sr = sf.read(str(p), dtype="float32", always_2d=True)
            if sr != self.sr:
                raise ValueError(f"{rel} is {sr} Hz, the bank says {self.sr}")
            y = y.mean(axis=1).astype(np.float32)
            self._cache[rel] = y
        return y

    def note(self, inst, midi, vel):
        """(samples, onset_s_in_file, gain) for one event; transposes from the nearest bank pitch when needed."""
        pitches = self.pitches(inst)
        if not pitches:
            raise KeyError(f"the note bank has no {inst}")
        src = min(pitches, key=lambda m: (abs(m - midi), m))
        layers = self.index[inst][src]
        layer = min(layers, key=lambda v: (abs(v - vel), v))
        e = layers[layer]
        y = self._load(e["file"])
        if src != midi:
            self.fallbacks += 1
            ratio = 2.0 ** ((midi - src) / 12.0)                      # read faster = higher
            n = int(len(y) / ratio)
            y = np.interp(np.arange(n) * ratio, np.arange(len(y)), y).astype(np.float32)
        gain = 10 ** ((self.level_db(inst, vel) - self.level_db(inst, layer)) / 20.0)
        on_s = float(e.get("onset_sample_in_file_ms", 1.0)) / 1000.0
        return y, on_s / (2.0 ** ((midi - src) / 12.0)), gain


# ---------------------------------------------------------------------------------------------------- input
def _clean_notes(notes):
    out = []
    for n in notes or []:
        try:
            if "on_ms" in n:
                on, off = float(n["on_ms"]) / 1000.0, float(n["off_ms"]) / 1000.0
            else:
                on, off = float(n["on"]), float(n["off"])
            m = int(round(float(n["midi"])))
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(on) and math.isfinite(off)) or off <= on or not 0 <= m <= 127:
            continue
        out.append({"on": on, "off": off, "midi": m})
    out.sort(key=lambda n: (n["on"], n["midi"]))
    if not out:
        return out, 0.0
    shift = max(0.0, out[0]["on"] - LEAD_S)
    out = [{"on": n["on"] - shift, "off": n["off"] - shift, "midi": n["midi"]} for n in out]
    out = [n for n in out if n["on"] < MAX_TAKE_S]
    for n in out:
        n["off"] = min(n["off"], MAX_TAKE_S + 4.0)
    return out, shift


# ---------------------------------------------------------------------------------------------------- harmony
def harmony(notes, tonic=None, bpm=None):
    """(skeleton, z per beat, raw tension per beat, extended beat times) with the project's own path."""
    if bpm is not None and not 30 <= float(bpm) <= 300:
        bpm = None
    sk = v1_analyze.analyze_notes(notes, bpm=bpm, tonic=tonic, name="recorded take", M=4)
    bt = list(sk["beat_times"])
    if len(bt) < 2:
        bt = [bt[0] if bt else 0.0, (bt[0] if bt else 0.0) + 60.0 / float(sk.get("bpm") or 100.0)]
        sk = dict(sk, beat_times=bt)
    K = len(bt) - 1
    t = int(sk["tonic"])
    obs = v1_hmm.beat_obs([[n["b_on"], n["b_off"], (n["midi"] - t) % 12] for n in sk["melody"]], K)
    model = v1_hmm.load_model()
    z, belief = v1_hmm.chords_from_obs(obs, 4, pos=[k % 4 for k in range(K)], model=model)
    tension, _s, _terms = v1_tension.tension_curve(dict(sk, pos=[k % 4 for k in range(K)]), z, belief, model)
    z = [int(v) for v in z]
    tension = [float(v) for v in tension]
    # extend to the end of the bar that holds the last note (and at least past the last note-off)
    period = (bt[-1] - bt[0]) / K
    last_off = max(n["off"] for n in notes)
    while bt[-1] < last_off - 0.05 * period or (len(bt) - 1) % 4:
        bt.append(bt[-1] + period)
        z.append(z[-1])
        tension.append(tension[-1])
    return sk, z, tension, bt


def third_guard(segments, melody):
    """c3_lib.third_evidence, melody half: sets "third" (major | minor | open | dim) and the played "name"."""
    for c in segments:
        z, tonic = c["z"], c["tonic"]
        root = (tonic + MAJOR[z]) % 12
        M3, m3 = (root + 4) % 12, (root + 3) % 12
        t0, t1 = c["t"], c["t"] + c["dur"]

        def sung(pc):
            return sum(max(0.0, min(t1, n["off"]) - max(t0, n["on"])) for n in melody if n["midi"] % 12 == pc)
        vM, vm = sung(M3), sung(m3)
        ev = ("major" if vM >= VOCAL_MIN_S and vM >= VOCAL_RATIO * vm else
              "minor" if vm >= VOCAL_MIN_S and vm >= VOCAL_RATIO * vM else "unclear")
        played = ev if ev != "unclear" else "open"
        if z == 6 and played == "minor":
            played = "dim"
        c["hmm_name"] = chord_name(z, tonic)
        c["roman"] = roman(z)
        c["third"] = played
        c["third_evidence"] = {"melody_s_maj3": round(vM, 3), "melody_s_min3": round(vm, 3), "melody": ev}
        hmm_q = "major" if z in (0, 3, 4) else "minor"
        if played == "open":
            c["name"] = PC[root] + "5"
        elif played in ("major", "minor") and played != hmm_q:
            c["name"] = PC[root] + ("" if played == "major" else "m")
        else:
            c["name"] = c["hmm_name"]
        c["overrides_hmm"] = played in ("major", "minor") and played != hmm_q
    return segments


# ---------------------------------------------------------------------------------------------------- arranger
def _note_in(pc, lo, hi, near):
    cands = [m for m in range(lo, hi + 1) if m % 12 == pc]
    return min(cands, key=lambda m: abs(m - near)) if cands else None


def _voicings(pcs, lo, hi):
    out = []
    for b in range(lo, hi + 1):
        if b % 12 not in pcs:
            continue
        v, m = [b], b
        while len(v) < 3:
            m += 1
            if m % 12 in pcs and m % 12 not in [x % 12 for x in v]:
                v.append(m)
            if m - b > 12:
                break
        if len(v) == 3 and v[-1] <= hi:
            out.append(v)
    return out


def _melody_range(melody, t0, t1):
    ms = [n["midi"] for n in melody if n["on"] < t1 and n["off"] > t0]
    return (min(ms), max(ms)) if ms else None


def arrange(bt, z, tension, melody, tonic, segments, seed=0, energy=ENERGY):
    """Port of colab/c3_lib.arrange (night=False, pickup 0). Returns events
    [{inst, role, midi, t, end, release, vel, k, swell}] where `release` is when the sound is damped (piano: the pedal
    lift at the next chord change, None after the last chord = natural decay; cello: note-off)."""
    rng = np.random.default_rng(seed)
    bt = np.asarray(bt, dtype=float)
    K = len(bt) - 1
    pos = [k % 4 for k in range(K)]
    en = np.full(K, float(energy))
    gmed = int(np.median([n["midi"] for n in melody])) if melody else 64
    hum = 0.007
    events = []

    def jit():
        return float(np.clip(rng.normal(0, hum), -2.2 * hum, 2.2 * hum))

    def add(inst, midi, t_on, t_off, vel, role, k, release):
        if midi is None:
            return
        vel = int(np.clip(round(vel), 12, 112))
        t_on = max(0.0, t_on)
        if t_off - t_on < 0.03:
            return
        events.append({"inst": inst, "role": role, "midi": int(midi), "t": t_on, "end": t_off, "vel": vel, "k": k,
                       "release": release})

    seg_by_k0 = {c["k0"]: c for c in segments}
    seg_start = [c["k0"] for c in segments]
    prev_v, prev_cello = None, None
    for si, s in enumerate(seg_start):
        e = seg_start[si + 1] if si + 1 < len(seg_start) else K
        seg = seg_by_k0[s]
        zz = z[s]
        # a segment may carry its own absolute root (chords from outside the 7 diatonic triads, e.g. a 24-chord
        # model); then z only marks where the chord changes and "third" says major / minor / open
        root = int(seg["root"]) % 12 if seg.get("root") is not None else (tonic + MAJOR[zz]) % 12
        t_s, t_e = bt[s], bt[e]
        lift = (t_e - PEDAL_LIFT_S) if e < K else None
        rng_m = _melody_range(melody, t_s, t_e) or (gmed - 2, gmed + 2)
        lo_m, hi_m = rng_m
        if lo_m - 3 >= 57:
            lo, hi = 50, min(lo_m - 3, 69)
        elif hi_m + 3 <= 70:
            lo, hi = max(hi_m + 3, 55), 79
        else:
            lo, hi = 48, max(57, lo_m - 3)
        mode3 = seg["third"]
        fifth = (root + 6) % 12 if mode3 == "dim" else (root + 7) % 12
        if mode3 == "major":
            pcs = sorted({root, (root + 4) % 12, fifth})
        elif mode3 == "minor":
            pcs = sorted({root, (root + 3) % 12, fifth})
        elif mode3 == "dim":
            pcs = sorted({(tonic + p) % 12 for p in CT[zz]})
        else:
            pcs = sorted({root, fifth})
        if mode3 == "open":
            cands = []
            for b in range(lo, hi + 1):
                if b % 12 == root and b + 12 <= hi + 3:
                    cands.append([b, b + (fifth - root) % 12, b + 12])
                if b % 12 == fifth and b + 12 <= hi + 3:
                    cands.append([b, b + (root - fifth) % 12, b + 12])
            cands = cands or [[m, m + 7, m + 12] for m in [_note_in(root, 50, 61, 55)]]
        else:
            cands = _voicings(pcs, lo, hi) or _voicings(pcs, 48, 72)
        seg["pcs"] = [int(p) for p in pcs]
        target = prev_v if prev_v else [lo + 4, lo + 8, lo + 11]
        v = min(cands, key=lambda c: sum(abs(a - b) for a, b in zip(c, target)) + 0.2 * abs(np.mean(c) - (lo + hi) / 2))
        prev_v = v
        lh_root = _note_in(root, 38, 50, 44)
        lh_fifth = _note_in((root + 7) % 12, lh_root + 5, lh_root + 9, lh_root + 7) if lh_root else None
        for k in range(s, e):
            b0, b1 = bt[k], bt[k + 1]
            half = 0.5 * (b1 - b0)
            base = 46 + 26 * en[k]
            busy = tension[k] > 0.45 or en[k] > 0.6
            for h in (0, 1):
                slot = 2 * pos[k] + h
                t = b0 + h * half
                t_end = t_e - 0.02
                first = (k == s and h == 0)
                if first or slot == 0:
                    add("piano", lh_root, t + jit(), t_end, base + 6 + rng.normal(0, 3), "piano_lh", k, lift)
                elif slot == 4 and lh_fifth:
                    add("piano", lh_fifth, t + jit(), t_end, base - 4 + rng.normal(0, 3), "piano_lh", k, lift)
                pat = {1: [0], 2: [1], 3: [2], 5: [1], 6: [2], 7: [1]} if busy else {1: [0], 2: [1], 3: [2], 6: [1, 2]}
                if slot in pat:
                    for i in pat[slot]:
                        acc = -4 if h else 0
                        add("piano", v[i], t + jit(), min(t_end, t + 4 * half), base - 6 + acc + rng.normal(0, 4),
                            "piano_rh", k, lift)
        k = s
        while k < e:
            k2 = min(e, k + 4 if (e - k) > 5 else e)
            t_on, t_off = bt[k] + 0.02 + jit(), bt[k2] - 0.03
            if prev_cello is not None and prev_cello % 12 == root:
                m = prev_cello
            else:
                m = _note_in(root, 36, 55, prev_cello if prev_cello else 45)
            prev_cello = m
            add("cello", m, t_on, t_off, 52 + 22 * en[k], "cello", k, t_off)
            k = k2
    return events


def segments_of(bt, z, tonic):
    K = len(bt) - 1
    starts = [k for k in range(K) if k == 0 or z[k] != z[k - 1]]
    out = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else K
        out.append({"k0": s, "k1": e - 1, "z": int(z[s]), "tonic": int(tonic), "t": float(bt[s]),
                    "dur": float(bt[e] - bt[s])})
    return out


# ---------------------------------------------------------------------------------------------------- synthesis
def _swell_gain(bank, n, sr, dur_s):
    """CC11 swell of c3_lib (64 -> 104 at 45 % -> 76) as a per-sample gain over the note, then held at the end value."""
    xs = np.linspace(0, 1, 11)
    vals = [64 + 40 * math.sin(math.pi * min(1, x / 0.9)) * (1 - 0.3 * x) for x in xs]
    g_db = np.array([bank.cc11_db(v) for v in vals])
    t = np.arange(n) / sr
    x = np.clip(t / max(dur_s, 1e-3), 0, 1)
    return (10 ** (np.interp(x, xs, g_db) / 20.0)).astype(np.float32)


def synth_backing(events, bank, n_out, reverb=False):
    """Sum of note-bank files at their intended times. Returns (mono float32, wet info)."""
    sr = bank.sr
    dry = {"piano": np.zeros(n_out, dtype=np.float64), "cello": np.zeros(n_out, dtype=np.float64)}
    for ev in events:
        inst = ev["inst"]
        y, on_s, gain = bank.note(inst, ev["midi"], ev["vel"])
        start = int(round((ev["t"] - on_s) * sr))           # the file's onset sample lands on the intended time
        y = y * gain
        y = y.astype(np.float64, copy=True)
        if inst == "cello":
            dur = max(0.05, ev["end"] - ev["t"])
            y *= _swell_gain(bank, len(y), sr, dur)
        rel = ev.get("release")
        if rel is not None:
            fade_s = CELLO_RELEASE_S if inst == "cello" else bank.end_fade.get("piano", 0.12)
            i_rel = int(round((rel - ev["t"] + on_s) * sr))
            nf = max(1, int(fade_s * sr))
            if 0 <= i_rel < len(y):
                m = min(nf, len(y) - i_rel)
                y[i_rel:i_rel + m] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(m) / nf)
                y[i_rel + m:] = 0.0
            elif i_rel < 0:
                y[:] = 0.0
        a, b = max(0, start), min(n_out, start + len(y))
        if b > a:
            dry[inst][a:b] += y[a - start:b - start]
    out = dry["piano"] + dry["cello"]
    info = {"reverb": False}
    if reverb:
        wet, info = _reverb(bank, dry, n_out)
        out = out + wet
    return out.astype(np.float32), info


def _reverb(bank, dry, n_out):
    import soundfile as sf
    rv = bank.meta.get("after_fluidsynth_in_piano_cello", {}).get("reverb", {})
    ir_file = rv.get("impulse_response", "").split(" ")[0]
    p = bank.folder / ir_file
    if not ir_file or not p.is_file():
        return np.zeros(n_out), {"reverb": False, "why": "no impulse response in the bank"}
    ir, sr = sf.read(str(p), dtype="float32", always_2d=True)
    if sr != bank.sr:
        return np.zeros(n_out), {"reverb": False, "why": f"impulse response at {sr} Hz"}
    ir = ir.mean(axis=1) * float(rv.get("ir_scale_to_unity", 0.0))
    wet = np.zeros(n_out)
    for inst, send in (("piano", 50), ("cello", 64)):
        w = signal.fftconvolve(dry[inst], ir)[:n_out] * (send / 127.0)
        wet[:len(w)] += w
    return wet, {"reverb": True, "ir": ir_file, "sends": {"piano": 50, "cello": 64},
                 "note": "estimated impulse response (bank check residual -6.8 dB); not auditioned"}


def synth_melody(notes, n_out, sr):
    """wavetable061 (the board's own wavetable) at v1_synth.SR, resampled to sr. Times in seconds."""
    n22 = int(math.ceil(n_out * v1_synth.SR / sr)) + 8
    evs = [{"b_on": n["on"], "b_off": n["off"], "midi": n["midi"], "vel": MELODY_VEL} for n in notes]
    y = v1_synth.render_stem(evs, [0.0, 1.0], "wavetable061", {}, n_samples=n22)
    g = math.gcd(int(sr), int(v1_synth.SR))
    y = signal.resample_poly(y.astype(np.float64), int(sr) // g, int(v1_synth.SR) // g)
    return _fit(y, n_out).astype(np.float32)


def _fit(y, n):
    y = np.asarray(y)
    if len(y) >= n:
        return y[:n]
    return np.concatenate([y, np.zeros(n - len(y), dtype=y.dtype)])


def lufs(y, sr):
    """v1_synth.integrated_lufs on a copy at its 22050 Hz (both stems measured with the same meter)."""
    g = math.gcd(int(sr), int(v1_synth.SR))
    y22 = signal.resample_poly(np.asarray(y, dtype=np.float64), int(v1_synth.SR) // g, int(sr) // g)
    return v1_synth.integrated_lufs(y22)


def _gain_to(y, sr, target):
    lv = lufs(y, sr)
    if lv <= -69.0:
        return 1.0, lv
    return float(10 ** (np.clip(target - lv, -30.0, 30.0) / 20.0)), lv


# ---------------------------------------------------------------------------------------------------- the entry
def _write_flac(path, y, sr, stereo=False):
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.clip(np.asarray(y, dtype=np.float32), -1.0, 32767 / 32768)
    if stereo:
        y = np.stack([y, y], axis=1)
    sf.write(str(path), y, sr, subtype="PCM_16", format="FLAC")


def render_recorded(notes, tonic=None, bpm=None, out_dir=None, *, bank_dir=None, reverb=False, seed=0, songs_dir=None):
    t_start = time.perf_counter()
    clean, shift = _clean_notes(notes)
    if not clean:
        raise ValueError("the take has no usable notes")
    bank_path = Path(bank_dir) if bank_dir else find_bank(songs_dir)
    if bank_path is None or not (Path(bank_path) / "notebank.json").is_file():
        raise FileNotFoundError("no note bank (songs/bundle/<stamp>/notebank/notebank.json) found")
    bank = Bank(bank_path)
    sr = bank.sr
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(out_dir) if out_dir else Path(songs_dir or SONGS) / "recorded" / stamp
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already holds files: a recorded take is never overwritten")

    sk, z, tension, bt = harmony(clean, tonic=tonic, bpm=bpm)
    t_ton = int(sk["tonic"])
    segs = third_guard(segments_of(bt, z, t_ton), clean)
    events = arrange(bt, z, tension, clean, t_ton, segs, seed=seed)
    end_s = max(bt[-1], max(n["off"] for n in clean)) + TAIL_S
    n_out = int(round(end_s * sr))

    backing, rv_info = synth_backing(events, bank, n_out, reverb=reverb)
    melody = synth_melody(clean, n_out, sr)
    g_m, l_m = _gain_to(melody, sr, MELODY_LUFS)
    melody = melody * g_m
    l_m2 = lufs(melody, sr)
    target_b = (l_m2 if l_m2 > -69 else MELODY_LUFS) + BACKING_OFFSET_LU
    g_b, l_b = _gain_to(backing, sr, target_b)
    backing = backing * g_b
    nf = int(END_FADE_S * sr)
    fade = 0.5 + 0.5 * np.cos(np.pi * np.arange(nf) / nf)
    melody[-nf:] *= fade
    backing[-nf:] *= fade
    peak = float(np.max(np.abs(melody.astype(np.float64) + backing))) if n_out else 0.0
    ceil = 10 ** (PEAK_CEIL_DB / 20.0)
    g_all = min(1.0, ceil / peak) if peak > 0 else 1.0
    melody = (melody * g_all).astype(np.float32)
    backing = (backing * g_all).astype(np.float32)
    lv_m, lv_b = lufs(melody, sr), lufs(backing, sr)

    vocal_rel, acc_rel = "orig/vocal_orig.flac", "orig/acc_piano_cello.flac"
    out.mkdir(parents=True, exist_ok=True)
    _write_flac(out / vocal_rel, melody, sr)
    _write_flac(out / acc_rel, backing, sr, stereo=True)      # PRODUCT_CONTRACT 4: non-vocal stems are stereo

    beats = [round(float(b), 4) for b in bt[:-1]]
    chords = [{"t": round(c["t"], 4), "dur": round(c["dur"], 4), "k0": c["k0"], "k1": c["k1"], "z": c["z"],
               "roman": c["roman"], "hmm_name": c["hmm_name"], "name": c["name"], "label": c["name"],
               "third": c["third"], "third_evidence": c["third_evidence"], "overrides_hmm": c["overrides_hmm"],
               "pcs": c.get("pcs")} for c in segs]
    n_pi = sum(1 for e in events if e["inst"] == "piano")
    note_en = ("Your melody, played by a synth (wavetable061, the board's own wavetable), with chords the project's "
               "HMM chose from the melody alone, and a piano and cello assembled on the Mac from single-note samples "
               "(a note bank rendered once with FluidSynth + MuseScore General): not a recording, and not FluidSynth "
               "run live. Thirds only where the melody sings them; otherwise root and fifth. Reverb "
               + ("on (estimated impulse response, not auditioned)." if rv_info.get("reverb") else "off."))
    note_zh = ("你的旋律由合成器演奏（wavetable061，板子自己的波表音色）；和弦是项目自己的 HMM 只根据旋律选的；钢琴和大提琴"
               "是在 Mac 上用单音采样拼起来的（音色库由 FluidSynth + MuseScore General 预先渲染），不是录音，也不是现场跑 "
               "FluidSynth。只有旋律唱出三音的地方才弹三音，其余只弹根音和五音。混响"
               + ("开（估计的脉冲响应，没人听过）。" if rv_info.get("reverb") else "关。"))
    tb = {"id": "orig", "label_zh": "原速原调", "label_en": "Original tempo and key", "tempo_ratio": 1.0,
          "semitones": 0, "frames": n_out, "duration_s": round(n_out / sr, 3),
          "gain_db": round(20 * math.log10(g_all), 2),
          "vocals": [{"id": "orig", "kind": "synth", "label_zh": "合成旋律（你唱的音）",
                      "label_en": "Synth melody (the notes you sang)", "file": vocal_rel, "synth": "wavetable061",
                      "note": "no human voice: the take's notes played by v1_synth wavetable061, the port of the "
                              "board's wavetable"}],
          "accompaniments": [{"id": "piano_cello", "kind": "rendered", "aligned": True,
                              "label_zh": "钢琴 + 大提琴（单音采样拼接）",
                              "label_en": "Piano and cello (assembled from single-note samples)",
                              "file": acc_rel, "model": "duet-hmm chords from the melody alone + note bank",
                              "soundfont": str(bank.meta.get("soundfont", "")).split(" ")[0],
                              "note": "assembled from single-note samples of the note bank; not a recording, "
                                      "not FluidSynth run live"}],
          "layers": [], "stems_extra": []}
    entry = {
        "id": "recorded", "title": "My melody", "title_ascii": "my melody", "artist": "recorded on the board",
        "origin": "user", "license": "your own take", "sr": sr, "bpm": round(float(sk["bpm"]), 2),
        "key": sk["key_name"], "meter_assumed": "4/4", "timebases": [tb],
        "chords": [c["name"] for c in segs],
        "note": note_en, "notes_en": [note_en], "notes_zh": [note_zh],
        "analysis": {"beats": beats, "downbeats": beats[::4], "beat_end": round(float(bt[-1]), 4),
                     "chords": chords, "pickup_beats": 0,
                     "chord_method": "v1_analyze.analyze_notes + v1_hmm.chords_from_obs on the melody time per beat "
                                     "(melody mode); third guard of c3_lib.third_evidence, melody half "
                                     f"(>= {VOCAL_MIN_S} s and >= {VOCAL_RATIO}x the other third)",
                     "tension": [round(float(v), 4) for v in tension],
                     "melody": [{"t": round(n["on"], 4), "dur": round(n["off"] - n["on"], 4), "midi": n["midi"]}
                                for n in clean],
                     "key_confidence": sk.get("key_confidence")},
        "render": {"seconds": None, "bank": str(bank.folder), "bank_sr": sr, "events": len(events),
                   "piano_events": n_pi, "cello_events": len(events) - n_pi,
                   "transposed_from_nearest_bank_pitch": bank.fallbacks, "reverb": rv_info,
                   "energy": f"constant {ENERGY} (the Colab arranger read section energy from the mix; a take has none)",
                   "melody_lufs": round(lv_m, 2), "piano_cello_lufs": round(lv_b, 2),
                   "rule": f"piano_cello = melody {BACKING_OFFSET_LU:+.2f} LU, then one gain so the sum peaks <= "
                           f"{PEAK_CEIL_DB} dBFS",
                   "sum_peak_dbfs": round(20 * math.log10(max(1e-9, peak * g_all)), 2),
                   "leading_rest_cut_s": round(shift, 3), "pickup": "assumed 0 (first note on beat 1), 4/4"},
        "_events": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()} for e in events],
    }
    entry["render"]["seconds"] = round(time.perf_counter() - t_start, 3)
    public = {k: v for k, v in entry.items() if not k.startswith("_")}
    (out / "song.json").write_text(json.dumps(dict(public, events=entry["_events"]), indent=1), encoding="utf-8")
    bundle = {"schema": 1, "revision": 1, "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
              "source": "recorded", "sr": sr, "songs": [public], "notes_en": [note_en], "notes_zh": [note_zh]}
    (out / "bundle.json").write_text(json.dumps(bundle, indent=1), encoding="utf-8")
    (out / "DONE").write_text(json.dumps({"time": bundle["created"]}), encoding="utf-8")
    entry["folder"] = str(out)
    return entry


# ==================================================================================================== MIDI songs
# A song from a MIDI transcription (POP909) -> a library song in the same shape as a recorded take, under
# songs/library/<id>/ (bundle.json with one song, DONE written last). No singing: the melody track is played by a
# synth voice (wavetable061) and, as a second "vocal", by the note bank's piano. Backings: piano_cello (our own
# arrangement from the project's HMM chords, exactly the render_recorded path but on the dataset's beat grid) and
# pop909_piano (the dataset's own human-made PIANO track, played with the note bank's piano). Optional night
# timebase: every note time / 0.88 and every pitch - 2 (exact with notes: no time-stretching).

POP909_LICENSE = ("POP909 transcription, MIT (research dataset); the composition belongs to its rights holders; "
                  "private experiment only")
EXCERPT_MIN_S, EXCERPT_MAX_S, EXCERPT_TARGET_S = 70.0, 88.0, 80.0
LIB_TAIL_S = 1.5
NIGHT_RATIO, NIGHT_SEMITONES = 0.88, -2
PIANO_MELODY_RELEASE_S = 0.08


def midi_tracks(path):
    """{track name: {"notes": [{on, off, midi, vel}], "pedal": [(t, down)]}} in seconds (tempo map honoured)."""
    import mido
    mf = mido.MidiFile(str(path))
    tempo = []                                       # (abs tick, us per beat)
    for tr in mf.tracks:
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type == "set_tempo":
                tempo.append((t, msg.tempo))
    tempo = sorted(tempo) or [(0, 500000)]
    if tempo[0][0] != 0:
        tempo.insert(0, (0, 500000))
    tpb = mf.ticks_per_beat
    marks, acc = [], 0.0                             # (tick, seconds at tick, us per beat)
    for i, (tk, us) in enumerate(tempo):
        if i:
            ptk, pus = tempo[i - 1]
            acc += (tk - ptk) * pus / 1e6 / tpb
        marks.append((tk, acc, us))

    def sec(tick):
        j = max(i for i, m in enumerate(marks) if m[0] <= tick)
        tk, s, us = marks[j]
        return s + (tick - tk) * us / 1e6 / tpb

    out = {}
    for ti, tr in enumerate(mf.tracks):
        name = tr.name or f"track{ti}"
        t, on, notes, pedal = 0, {}, [], []
        for msg in tr:
            t += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                on.setdefault(msg.note, []).append((t, msg.velocity))
            elif msg.type in ("note_off", "note_on") and on.get(msg.note):
                t0, v = on[msg.note].pop(0)
                if t > t0:
                    notes.append({"on": sec(t0), "off": sec(t), "midi": int(msg.note), "vel": int(v)})
            elif msg.type == "control_change" and msg.control == 64:
                pedal.append((sec(t), msg.value >= 64))
        notes.sort(key=lambda n: (n["on"], n["midi"]))
        out[name] = {"notes": notes, "pedal": pedal}
    out["_tempo_bpm"] = [round(60e6 / us, 3) for _, us in tempo]
    return out


def read_beats(path):
    """POP909 beat_midi.txt: time, 2/4 downbeat flag, 4/4 downbeat flag -> (times, downbeat4 flags)."""
    ts, db = [], []
    for line in Path(path).read_text().split("\n"):
        p = line.split()
        if len(p) >= 3:
            ts.append(float(p[0]))
            db.append(float(p[2]) > 0.5)
    return ts, db


def read_chords(path):
    out = []
    for line in Path(path).read_text().split("\n"):
        p = line.split()
        if len(p) >= 3:
            out.append((float(p[0]), float(p[1]), p[2]))
    return out


def read_key(path):
    for line in Path(path).read_text().split("\n"):
        p = line.split()
        if len(p) >= 3:
            return p[2]
    return None


_PCN = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def label_root_quality(label):
    """'C:maj/3' -> (0, 'maj'); 'A:min7' -> (9, 'min'); 'B:dim' -> (11, 'dim'); 'N' / unknown -> (None, None)."""
    if not label or label in ("N", "X") or ":" not in label:
        return None, None
    r, q = label.split(":", 1)
    q = q.split("/")[0].split("(")[0]
    if r[0] not in _PCN:
        return None, None
    pc = _PCN[r[0]] + sum(1 if c == "#" else -1 if c == "b" else 0 for c in r[1:])
    if q.startswith("min") or q.startswith("m7") and not q.startswith("maj"):
        qual = "min"
    elif q.startswith("hdim") or q.startswith("dim"):
        qual = "dim"
    elif q.startswith("maj") or q in ("7", "9", "11", "13") or q.startswith("7") or q.startswith("9"):
        qual = "maj"
    else:
        qual = "other"                               # sus, aug, power chords
    return pc % 12, qual


def _bar_signature(mel, t0, t1, beat):
    """Melody content of one bar as a set of (sixteenth slot, pitch) - for spotting repeats."""
    return frozenset((int(round((n["on"] - t0) / (beat / 4))), n["midi"]) for n in mel if t0 <= n["on"] < t1)


def choose_excerpt(mel, beats, down, min_s=EXCERPT_MIN_S, max_s=EXCERPT_MAX_S, target_s=EXCERPT_TARGET_S):
    """(start_s, end_s, how): a window starting and ending on a bar line, 70..88 s, that contains the chorus if it can
    be told. Chorus bars = bars whose melody repeats (Jaccard >= 0.7 with another bar at least 4 bars away) and whose
    mean pitch is in the top third of the song's bars. Score = chorus bars + 0.25 x bars with melody - 0.5 x bars without (a long instrumental
    interlude is not what the tune needs), + 2 when the
    window starts on a quiet bar that leads into a phrase (at most a pickup in it, nothing in the bar before),
    - 0.05 per second away from 80 s."""
    bars = [beats[i] for i in range(len(beats)) if down[i]]
    if len(beats) >= 2:
        beat = float(np.median(np.diff(beats)))
    else:
        beat = 0.5
    bars.append(bars[-1] + 4 * beat if bars else 0.0)
    nb = len(bars) - 1
    sig = [_bar_signature(mel, bars[b], bars[b + 1], beat) for b in range(nb)]
    hi = [np.mean([n["midi"] for n in mel if bars[b] <= n["on"] < bars[b + 1]] or [np.nan]) for b in range(nb)]
    valid = [h for h in hi if np.isfinite(h)]
    thr = np.percentile(valid, 66.7) if valid else 1e9
    rep = []
    for b in range(nb):
        r = 0
        for c in range(nb):
            if abs(c - b) >= 4 and sig[b] and sig[c]:
                j = len(sig[b] & sig[c]) / len(sig[b] | sig[c])
                r += j >= 0.7
        rep.append(r)
    # a quiet bar (nothing in its first three beats: at most a pickup) leading into a phrase is a good start
    early = [any(bars[b] <= n["on"] < bars[b] + 3 * beat for n in mel) for b in range(nb)]
    chorus = [bool(rep[b] >= 1 and np.isfinite(hi[b]) and hi[b] >= thr) for b in range(nb)]
    best = None
    for s in range(nb):
        for e in range(s + 1, nb + 1):
            L = bars[e] - bars[s]
            if L < min_s:
                continue
            if L > max_s:
                break
            n_ch = sum(chorus[s:e])
            n_mel = sum(1 for b in range(s, e) if sig[b])
            phrase = 2.0 if (s == 0 or not early[s]) and s + 1 < nb and sig[s + 1] and not sig[s - 1 if s else s] \
                else 0.0
            n_empty = (e - s) - n_mel
            score = n_ch + 0.25 * n_mel - 0.5 * n_empty + phrase - 0.05 * abs(L - target_s)
            if best is None or score > best[0]:
                best = (score, s, e, n_ch, n_mel, phrase)
    if best is None:                                 # a song shorter than 70 s: all of it, bar-aligned
        s, e = 0, nb
        how = "the whole song (shorter than the excerpt range)"
        return float(bars[s]), float(bars[e]), {"how": how, "bars": [s, e]}
    score, s, e, n_ch, n_mel, phrase = best
    chorus_bars = [b for b in range(nb) if chorus[b]]
    how = (f"bars {s}..{e - 1} of {nb}: {n_ch} of the song's {len(chorus_bars)} chorus-like bars (melody repeated "
           f"elsewhere and in the top third by pitch), {n_mel} of {e - s} bars with melody"
           + (", starts on the quiet bar before a phrase (its pickup kept)" if phrase else "") + f"; {bars[e] - bars[s]:.1f} s")
    return float(bars[s]), float(bars[e]), {"how": how, "bars": [s, e], "chorus_bars": chorus_bars,
                                            "score": round(float(score), 2)}


def _window(notes, t0, t1, shift=0.0):
    """Notes that start inside [t0, t1), cut at t1, moved to start at 0."""
    out = []
    for n in notes:
        if t0 <= n["on"] < t1:
            out.append(dict(n, on=n["on"] - t0 + shift, off=min(n["off"], t1) - t0 + shift))
    return out


def _pedal_extend(notes, pedal, t0, t1):
    """Sounding end of each note under the sustain pedal (end = the next pedal-up after its note-off)."""
    ups = sorted(t for t, d in pedal if not d)
    downs = sorted(pedal)
    out = []
    for n in notes:
        state = False
        for t, d in downs:
            if t <= n["off"]:
                state = d
            else:
                break
        end = n["off"]
        if state:
            nxt = [u for u in ups if u > n["off"]]
            end = nxt[0] if nxt else n["off"] + 2.0
        out.append(dict(n, sound_end=min(end, t1)))
    return out


def harmony_on_grid(mel, bt, M=4, tonic=None):
    """The project's path on a given beat grid: key from v1_analyze.analyze_notes (melody only), chords from
    v1_hmm.chords_from_obs on the melody time per beat (melody mode), raw tension from v1_tension."""
    sk0 = v1_analyze.analyze_notes(mel, tonic=tonic, name="midi melody", M=M)
    K = len(bt) - 1
    skl = v1_analyze._skyline(mel)
    melody = v1_analyze._finish_melody(skl, bt)
    t = int(sk0["tonic"])
    pos = [k % M for k in range(K)]
    sk = dict(sk0, beat_times=list(bt), melody=melody, chroma=[], pos=pos)
    obs = v1_hmm.beat_obs([[n["b_on"], n["b_off"], (n["midi"] - t) % 12] for n in melody], K)
    model = v1_hmm.load_model()
    z, belief = v1_hmm.chords_from_obs(obs, M, pos=pos, model=model)
    tension, _s, _t = v1_tension.tension_curve(sk, z, belief, model)
    return sk, [int(v) for v in z], [float(v) for v in tension]


def score_against(bt, z, tonic, key_name, chords_ann, key_ann, t_offset):
    """Per beat (at the beat's middle, in source time = excerpt time + t_offset): HMM root vs the annotation's root,
    root + quality (maj / min / dim; beats annotated N or other qualities are left out of that count), and the key."""
    same_root = same_rq = n_root = n_rq = base_root = diatonic = 0
    dia = {((tonic + MAJOR[i]) % 12, "maj" if i in (0, 3, 4) else "dim" if i == 6 else "min") for i in range(7)}
    for k in range(len(bt) - 1):
        tm = 0.5 * (bt[k] + bt[k + 1]) + t_offset
        lab = next((c[2] for c in chords_ann if c[0] <= tm < c[1]), None)
        pc, q = label_root_quality(lab)
        if pc is None:
            continue
        zz = z[k]
        root = (tonic + MAJOR[zz]) % 12
        qual = "maj" if zz in (0, 3, 4) else "dim" if zz == 6 else "min"
        n_root += 1
        same_root += root == pc
        base_root += pc == tonic % 12                # baseline: always the tonic chord
        diatonic += (pc, q) in dia                    # ceiling: the HMM's 7 chords can only say these
        if q in ("maj", "min", "dim"):
            n_rq += 1
            same_rq += root == pc and qual == q
    ours_pc, ours_q = label_root_quality(key_name.replace(" major", ":maj").replace(" minor", ":min")) \
        if key_name else (None, None)
    ann_pc, ann_q = label_root_quality(key_ann)
    rel = (lambda pc, q: None if pc is None else (pc + 3) % 12 if q == "min" else pc)
    return {"beats_scored": n_root,
            "same_root": round(same_root / n_root, 3) if n_root else None,
            "beats_scored_quality": n_rq,
            "same_root_and_quality": round(same_rq / n_rq, 3) if n_rq else None,
            "baseline_always_tonic_root": round(base_root / n_root, 3) if n_root else None,
            "annotation_diatonic_triad_share": round(diatonic / n_root, 3) if n_root else None,
            "key_ours": key_name, "key_annotation": key_ann,
            "key_same": bool(ours_pc == ann_pc and ours_q == ann_q),
            "key_same_signature": bool(rel(ours_pc, ours_q) == rel(ann_pc, ann_q)),
            "rule": "per beat at its middle; HMM chord = the Viterbi path before the third guard (diatonic triad); "
                    "annotation = chord_midi.txt root, quality maj (incl. 7 / 9 / maj7) / min (incl. min7) / dim; "
                    "slash bass ignored; key = key_audio.txt vs v1_analyze's key (also counted as the same when the "
                    "relative major / minor matches)"}


def _render_timebase(mel, piano_notes, bt, z, tension, tonic, bank, n_out, sr, seed):
    """Stems of one timebase (unscaled): {vocal id: array}, {acc id: array}, events, segments."""
    segs = third_guard(segments_of(bt, z, tonic), mel)
    events = arrange(bt, z, tension, mel, tonic, segs, seed=seed)
    pc, _ = synth_backing(events, bank, n_out)
    pop = synth_backing([{"inst": "piano", "role": "pop909_piano", "midi": n["midi"], "t": n["on"], "end": n["off"],
                          "vel": n["vel"], "k": 0, "release": n["sound_end"]} for n in piano_notes], bank, n_out)[0]
    pmel = synth_backing([{"inst": "piano", "role": "melody", "midi": n["midi"], "t": n["on"], "end": n["off"],
                           "vel": n.get("vel", 80), "k": 0, "release": n["off"] + PIANO_MELODY_RELEASE_S}
                          for n in mel], bank, n_out)[0]
    wav = synth_melody(mel, n_out, sr)
    return {"orig": wav, "piano": pmel}, {"piano_cello": pc, "pop909_piano": pop}, events, segs


def _level_timebase(vocals, accs, sr):
    """Bundle rules: vocals at MELODY_LUFS, backings at vocal - 6.32 LU, then one gain for the timebase so every
    vocal + backing pair peaks at or below -1 dBFS. Returns (vocals, accs, gain_db, measures)."""
    meas = {}
    for d, target in ((vocals, MELODY_LUFS), (accs, MELODY_LUFS + BACKING_OFFSET_LU)):
        for k in list(d):
            g, lv = _gain_to(d[k], sr, target)
            d[k] = (d[k] * g).astype(np.float32)
    nf = int(END_FADE_S * sr)
    fade = (0.5 + 0.5 * np.cos(np.pi * np.arange(nf) / nf)).astype(np.float32)
    ni = int(0.02 * sr)
    for d in (vocals, accs):
        for k in d:
            d[k][-nf:] *= fade
            d[k][:ni] *= np.linspace(0, 1, ni, dtype=np.float32)
    peak = max(float(np.max(np.abs(v.astype(np.float64) + a))) for v in vocals.values() for a in accs.values())
    g = min(1.0, 10 ** (PEAK_CEIL_DB / 20.0) / peak) if peak > 0 else 1.0
    for d in (vocals, accs):
        for k in d:
            d[k] = (d[k] * g).astype(np.float32)
            meas[k] = round(lufs(d[k], sr), 2)
    meas["pair_peak_max_dbfs"] = round(20 * math.log10(max(1e-9, peak * g)), 2)
    return vocals, accs, round(20 * math.log10(g), 2), meas


def pop909_index(root):
    """index.xlsx (inline strings, no library needed) -> [{song_id, name, artist, beats_per_measure}]."""
    import xml.etree.ElementTree as ET
    import zipfile
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    z = zipfile.ZipFile(str(Path(root) / "index.xlsx"))
    rows = []
    for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(f"{{{ns['m']}}}row"):
        cells = []
        for c in row.findall("m:c", ns):
            cells.append("".join(t.text or "" for t in c.iter(f"{{{ns['m']}}}t")))
        rows.append(cells)
    head = rows[0]
    out = []
    for r in rows[1:]:
        d = dict(zip(head, r))
        if d.get("song_id"):
            out.append({"song_id": d["song_id"], "name": d.get("name", ""), "artist": d.get("artist", ""),
                        "beats_per_measure": d.get("num_beats_per_measure")})
    return out


def _ascii_title(name, sid):
    a = "".join(ch for ch in name if ch.isascii() and (ch.isalnum() or ch == " ")).strip()
    return (a or f"POP909 {sid}")[:21]


def render_midi_song(pop_root, song_id, out_dir=None, *, songs_dir=None, bank_dir=None, night=True, seed=0,
                     index=None, entry_id=None, excerpt=None):
    t_start = time.perf_counter()
    pop_root = Path(pop_root)
    sid = f"{int(song_id):03d}"
    folder = pop_root / sid
    idx = index if index is not None else pop909_index(pop_root)
    meta = next((r for r in idx if r["song_id"] == sid), {"name": sid, "artist": ""})
    eid = entry_id or f"pop909_{sid}"
    out = Path(out_dir) if out_dir else Path(songs_dir or SONGS) / "library" / eid
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already holds files: a library song is never overwritten (choose another id)")
    bank_path = Path(bank_dir) if bank_dir else find_bank(songs_dir)
    if bank_path is None:
        raise FileNotFoundError("no note bank found")
    bank = Bank(bank_path)
    sr = bank.sr
    tracks = midi_tracks(folder / f"{sid}.mid")
    mel_all = tracks.get("MELODY", {}).get("notes", [])
    if not mel_all:
        raise ValueError(f"song {sid} has no MELODY notes")
    piano_tr = tracks.get("PIANO", {"notes": [], "pedal": []})
    beats, down = read_beats(folder / "beat_midi.txt")
    M = 4
    if str(meta.get("beats_per_measure")) == "3":
        M = 3                                       # noted; the arranger's patterns assume 4/4
    if excerpt:
        t0, t1 = float(excerpt[0]), float(excerpt[1])
        how = {"how": f"given on the command line: {t0:.2f}..{t1:.2f} s"}
    else:
        t0, t1, how = choose_excerpt(mel_all, beats, down)
    # beat grid of the excerpt: the dataset's beats from the first bar line on, extended past t1 by one beat
    bt = [b - t0 for b in beats if t0 - 1e-6 <= b <= t1 + 1e-6]
    if len(bt) < 2:
        raise ValueError("excerpt has fewer than two beats")
    period = float(np.median(np.diff(bt)))
    mel = _window(mel_all, t0, t1)
    pno = _pedal_extend(_window(piano_tr["notes"], t0, t1), [(t - t0, d) for t, d in piano_tr["pedal"]], 0.0,
                        t1 - t0 + LIB_TAIL_S)
    sk, z, tension = harmony_on_grid(mel, bt, M=M)
    tonic = int(sk["tonic"])
    ann = score_against(bt, z, tonic, sk["key_name"], read_chords(folder / "chord_midi.txt"),
                        read_key(folder / "key_audio.txt") if (folder / "key_audio.txt").is_file() else None, t0)
    out.mkdir(parents=True, exist_ok=True)
    tbs, analysis_chords = [], None
    variants = [("orig", 1.0, 0)] + ([("night", NIGHT_RATIO, NIGHT_SEMITONES)] if night else [])
    sizes = 0
    for tid, ratio, semi in variants:
        sc = 1.0 / ratio
        btv = [b * sc for b in bt]
        melv = [dict(n, on=n["on"] * sc, off=n["off"] * sc, midi=n["midi"] + semi) for n in mel]
        pnov = [dict(n, on=n["on"] * sc, off=n["off"] * sc, sound_end=n["sound_end"] * sc, midi=n["midi"] + semi)
                for n in pno]
        n_out = int(round(((t1 - t0) * sc + LIB_TAIL_S) * sr))
        vocals, accs, events, segs = _render_timebase(melv, pnov, btv, z, tension, (tonic + semi) % 12, bank,
                                                      n_out, sr, seed)
        vocals, accs, gain_db, meas = _level_timebase(vocals, accs, sr)
        if tid == "orig":
            analysis_chords = segs
        files = {}
        for k, y in vocals.items():
            rel = f"{tid}/vocal_{k}.flac"
            _write_flac(out / rel, y, sr)
            files[("v", k)] = rel
        for k, y in accs.items():
            rel = f"{tid}/acc_{k}.flac"
            _write_flac(out / rel, y, sr, stereo=True)
            files[("a", k)] = rel
        sizes += sum((out / r).stat().st_size for r in files.values())
        lab = ({"label_zh": "原速原调", "label_en": "Original tempo and key"} if tid == "orig" else
               {"label_zh": "深夜慢版（慢 12%、低两个半音，音符直接重排，没有拉伸）",
                "label_en": "Night: 12 % slower, 2 semitones down (notes re-rendered, no time-stretching)"})
        tbs.append(dict(lab, id=tid, tempo_ratio=ratio, semitones=semi, frames=n_out, duration_s=round(n_out / sr, 3),
                        gain_db=gain_db, loudness=meas,
                        vocals=[{"id": "orig", "kind": "synth", "label_zh": "旋律（合成器，像板子的音色）",
                                 "label_en": "Melody (synth, the board-like wavetable)", "file": files[("v", "orig")],
                                 "synth": "wavetable061", "note": "no singing: the MELODY track played by a synth"},
                                {"id": "piano", "kind": "synth", "label_zh": "旋律（钢琴采样）",
                                 "label_en": "Melody (piano samples)", "file": files[("v", "piano")],
                                 "synth": "note bank piano", "note": "no singing: the MELODY track played on the "
                                                                     "note bank's piano"}],
                        accompaniments=[{"id": "piano_cello", "kind": "rendered", "aligned": True,
                                         "label_zh": "钢琴 + 大提琴（我们的模型配的和弦）",
                                         "label_en": "Piano and cello (our model's chords)",
                                         "file": files[("a", "piano_cello")],
                                         "model": "duet-hmm chords from the melody alone + note bank"},
                                        {"id": "pop909_piano", "kind": "dataset", "aligned": True,
                                         "label_zh": "数据集里人编的钢琴伴奏",
                                         "label_en": "The dataset's human-made piano arrangement",
                                         "file": files[("a", "pop909_piano")],
                                         "model": "POP909 PIANO track played with the note bank's piano"}],
                        layers=[], stems_extra=[]))
    name = meta.get("name") or sid
    pct = (lambda v: "?" if v is None else f"{100 * v:.0f} %")
    score_en = (f"Our HMM against the dataset's annotations on this excerpt ({ann['beats_scored']} beats): same root "
                f"{pct(ann['same_root'])}, same root and quality {pct(ann['same_root_and_quality'])}; key ours "
                f"{ann['key_ours']}, annotation {ann['key_annotation']}"
                + (" (same)" if ann["key_same"] else " (same key signature)" if ann["key_same_signature"] else
                   " (different)") + ".")
    score_zh = (f"我们的 HMM 和数据集的人工标注比（这一段 {ann['beats_scored']} 拍）：根音相同 {pct(ann['same_root'])}，"
                f"根音和大小调性质都相同 {pct(ann['same_root_and_quality'])}；调：我们 {ann['key_ours']}，"
                f"标注 {ann['key_annotation']}。")
    note_en = ("Instrumental version: no singing. The tune is POP909's MELODY track (a transcription of the sung "
               "line) played by a synth voice (the board-like wavetable) or by piano samples. Backings: piano and cello "
               "arranged by our project from its own HMM chords (from the melody alone), or the dataset's own "
               "human-made PIANO track; both are played with single-note samples (FluidSynth + MuseScore General, "
               "rendered once), not a recording. " + score_en)
    note_zh = ("纯器乐版：没有人声。旋律是 POP909 的 MELODY 轨（演唱旋律的扒谱），用合成器（像板子的波表音色）或钢琴采样演奏。"
               "伴奏两种：我们项目用自己的 HMM 只根据旋律配的钢琴 + 大提琴；或数据集里人编的 PIANO 轨。两种都用单音采样拼出来"
               "（FluidSynth + MuseScore General 预先渲染），不是录音。" + score_zh)
    beats_rel = [round(float(b), 4) for b in bt[:-1]]
    entry = {
        "id": eid, "title": name, "title_ascii": _ascii_title(name, sid), "artist": meta.get("artist", ""),
        "origin": "dataset", "license": POP909_LICENSE, "source": f"POP909 song {sid}", "sr": sr,
        "bpm": round(60.0 / period, 2), "key": sk["key_name"], "meter_assumed": f"{M}/4",
        "excerpt_in_source": [round(t0, 3), round(t1, 3)], "timebases": tbs,
        "chords": [c["name"] for c in analysis_chords],
        "note": note_en, "notes_en": [note_en], "notes_zh": [note_zh],
        "analysis": {"beats": beats_rel, "downbeats": beats_rel[::M], "beat_end": round(float(bt[-1]), 4),
                     "chords": [{"t": round(c["t"], 4), "dur": round(c["dur"], 4), "k0": c["k0"], "k1": c["k1"],
                                 "z": c["z"], "roman": c["roman"], "hmm_name": c["hmm_name"], "name": c["name"],
                                 "label": c["name"], "third": c["third"]} for c in analysis_chords],
                     "chord_method": "v1_analyze key + v1_hmm.chords_from_obs on the melody per beat of the dataset's "
                                     "beat grid (melody mode); third guard of c3_lib.third_evidence, melody half",
                     "hmm_vs_annotation": ann, "excerpt_choice": how,
                     "tracks": {"tune": "MELODY", "bridge": "not merged: BRIDGE holds the instrumental lines "
                                "(intro / interlude riffs and fills between sung phrases), not the sung tune",
                                "pop909_piano": "PIANO track with its sustain pedal"},
                     "melody": [{"t": round(n["on"], 4), "dur": round(n["off"] - n["on"], 4), "midi": n["midi"]}
                                for n in mel]},
        "render": {"bank": str(bank.folder), "bank_sr": sr, "tempo_bpm_midi": tracks.get("_tempo_bpm"),
                   "melody_notes": len(mel), "piano_track_notes": len(pno),
                   "transposed_from_nearest_bank_pitch": bank.fallbacks, "reverb": {"reverb": False},
                   "bytes": sizes, "seconds": None},
    }
    if M != 4:
        entry["render"]["warning"] = "the song is in 3/4: the arranger's patterns assume 4/4"
    entry["render"]["seconds"] = round(time.perf_counter() - t_start, 2)
    (out / "song.json").write_text(json.dumps(entry, indent=1, ensure_ascii=False), encoding="utf-8")
    bundle = {"schema": 1, "revision": 1, "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
              "source": "library", "sr": sr, "songs": [entry], "notes_en": [note_en], "notes_zh": [note_zh]}
    (out / "bundle.json").write_text(json.dumps(bundle, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "DONE").write_text(json.dumps({"time": bundle["created"]}), encoding="utf-8")
    entry["folder"] = str(out)
    return entry
