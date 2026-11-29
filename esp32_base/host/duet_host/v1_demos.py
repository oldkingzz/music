"""Duet 1.0 built-in demo songs (contract V1_CONTRACT.md section 4, `v1_demos.py`).

Three demos, each a real input that the engine sends through `v1_analyze.analyze_audio` like any uploaded song:

- ``bach``: J. S. Bach, chorale "Ein feste Burg ist unser Gott", **BWV 302** (public domain), D major, 4/4.
  The first section (Stollen, phrases 1-2) with all four of Bach's voices, played twice as the chorale form
  does (A A B; the B section is not included). Notes were taken from the music21 corpus encoding
  ``bach/bwv302`` (soprano, alto, tenor, bass; offsets in quarter notes) and are hard-coded below, so nothing
  is imported at run time. The encoding starts on the upbeat: beat 0 of the demo is the pickup quarter, so bar
  lines downstream (M = 4 from beat 0) are one beat off the printed score.
- ``pop``: an ORIGINAL lyrical pop tune written for Duet (not a known song), G major, 96 bpm, 12 bars:
  G D Em C | G D C D | Em C D G.  Soft pad chords, root bass, soft kick / clap / hat.
- ``jazz``: an ORIGINAL late-night jazz motif written for Duet, F major, 88 bpm, swung eighths, 12 bars:
  Fmaj7 Dm7 Gm7 C7 | Am7 Bbmaj7 Gm7 C7 | Fmaj7 Bbmaj7 Gm7-C7 F6.  Rootless-ish mid voicings, two-feel bass,
  a soft ride with hi-hat chick on 2 and 4.

Public functions
- ``list_demos() -> [dict]``  id, title_zh, title_en, bpm, key_name, M, source
- ``demo_notes(name) -> (notes, bpm, tonic, M)``  melody notes ``[{"on", "off", "midi"}]`` in seconds
- ``demo_parts(name) -> dict``  all parts in beats (melody, backing voices, percussion), for tests / display
- ``demo_audio(name) -> (y, sr)``  plain neutral rendering, mono float32 at 22050 Hz, synthesized here with numpy

The rendering is deliberately neutral (no reverb, no effects): melody a little louder and brighter than the
backing so the audio path (HPSS, chroma, pyin) has a clear lead line to find. All envelopes start and end at
zero (no clicks); the mix is peak-normalised to -3 dBFS.
"""
from functools import lru_cache

import numpy as np

SR = 22050

# ---------------------------------------------------------------------------------------------------------------
# Bach, BWV 302, first section (quarter-note offsets from the music21 corpus, `bach/bwv302`): (on, dur, midi)
_BWV302_S = [(0, 1, 74), (1, 1, 74), (2, 1, 74), (3, .5, 69), (3.5, .5, 71), (4, 1, 73), (5, .5, 74),
             (5.5, .5, 73), (6, 1, 71), (7, 1, 69), (8, 1, 74), (9, 1, 73), (10, 1, 71), (11, 1, 69),
             (12, 1, 71), (13, .5, 67), (13.5, .5, 66), (14, 1, 64), (15, 1, 62)]
_BWV302_A = [(0, 1, 69), (1, 1, 62), (2, .5, 62), (2.5, .5, 64), (3, 1, 66), (4, 1, 67), (5, 1, 69), (6, 1, 68),
             (7, 1, 64), (8, 1, 71), (9, 1, 64), (10, 1, 62), (11, 1, 61), (12, 1, 59), (13, .5, 61),
             (13.5, 1, 62), (14.5, .5, 61), (15, 1, 62)]
_BWV302_T = [(0, 1, 66), (1, 1, 66), (2, .5, 59), (2.5, .5, 61), (3, 1, 62), (4, 1, 64), (5, 1.5, 66),
             (6.5, .25, 64), (6.75, .25, 62), (7, 1, 61), (8, .5, 54), (8.5, .5, 56), (9, 1, 58), (10, 1, 59),
             (11, .5, 66), (11.5, .5, 64), (12, 1, 62), (13, .5, 64), (13.5, 1, 57), (14.5, .5, 55), (15, 1, 54)]
_BWV302_B = [(0, .5, 62), (.5, .5, 61), (1, 1, 59), (2, .5, 57), (2.5, .5, 55), (3, 1, 54), (4, 1, 52),
             (5, 1, 50), (6, 1, 52), (7, 1, 45), (8, 1, 47), (9, 1, 49), (10, .5, 50), (10.5, .5, 52),
             (11, 1, 54), (12, .5, 55), (12.5, .5, 54), (13, .5, 52), (13.5, .5, 50), (14, 1, 45), (15, 1, 50)]


def _twice(part, length=16, last_hold=1.0):
    """The Stollen played twice (A A); the very last note is held `last_hold` beats longer."""
    out = [(on, d, m) for on, d, m in part] + [(on + length, d, m) for on, d, m in part]
    on, d, m = out[-1]
    out[-1] = (on, d + last_hold, m)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Pop (original). G major. One chord per bar; melody as (duration_beats, midi or None for a rest), bar by bar.
_POP_CHORDS = [  # (bass root midi, chord tones midi)
    (43, [59, 62, 67]),   # G
    (38, [57, 62, 66]),   # D
    (40, [59, 64, 67]),   # Em
    (36, [60, 64, 67]),   # C
    (43, [59, 62, 67]),   # G
    (38, [57, 62, 66]),   # D
    (36, [60, 64, 67]),   # C
    (38, [57, 62, 66]),   # D
    (40, [59, 64, 67]),   # Em
    (36, [60, 64, 67]),   # C
    (38, [57, 62, 66]),   # D
    (43, [59, 62, 67]),   # G
]
_POP_MELODY = [
    [(1.5, 74), (.5, 71), (1, 71), (.5, 69), (.5, 71)],            # D. B B A B
    [(1.5, 69), (.5, 66), (2, 69)],                                # A. F# A--
    [(.5, 67), (.5, 69), (1, 71), (1, 76), (.5, 74), (.5, 71)],    # G A B E D B
    [(1, 72), (.5, 71), (.5, 69), (2, 67)],                        # C B A G--
    [(1.5, 74), (.5, 71), (1, 71), (.5, 69), (.5, 71)],            # (again)
    [(1, 69), (1, 74), (.5, 76), (1.5, 78)],                       # A D E F#--
    [(1.5, 79), (.5, 76), (1, 76), (.5, 74), (.5, 72)],            # G. E E D C
    [(3, 74), (1, None)],                                          # D--- (half cadence)
    [(.5, 71), (.5, 71), (.5, 71), (.5, 72), (1, 74), (1, 71)],    # B B B C D B
    [(1.5, 76), (.5, 74), (1, 72), (.5, 71), (.5, 69)],            # E. D C B A
    [(1, 69), (.5, 71), (.5, 72), (1, 69), (1, 66)],               # A B C A F#
    [(3, 67), (1, None)],                                          # G---
]

# Jazz (original). F major, swung. Chords as (start_beat_in_bar, beats, bass roots [beat1, beat3], voicing).
_JAZZ_BARS = [
    [(0, 4, [41, 48], [53, 57, 60, 64])],       # Fmaj7   (F A C E)
    [(0, 4, [38, 45], [57, 60, 65])],           # Dm7     (A C F)
    [(0, 4, [43, 50], [58, 62, 65])],           # Gm7     (Bb D F)
    [(0, 4, [36, 43], [58, 64, 67])],           # C7      (Bb E G)
    [(0, 4, [45, 52], [55, 60, 64])],           # Am7     (G C E)
    [(0, 4, [46, 53], [57, 62, 65])],           # Bbmaj7  (A D F)
    [(0, 4, [43, 50], [58, 62, 65])],           # Gm7
    [(0, 4, [36, 43], [58, 64, 67])],           # C7
    [(0, 4, [41, 48], [53, 57, 60, 64])],       # Fmaj7
    [(0, 4, [46, 53], [57, 62, 65])],           # Bbmaj7  (A D F)
    [(0, 2, [43], [58, 62, 65]), (2, 2, [36], [58, 64, 67])],   # Gm7 | C7
    [(0, 4, [41, 48], [53, 57, 60, 62])],       # F6 (F A C D)
]
_JAZZ_MELODY = [
    [(1, None), (.5, 69), (.5, 72), (1.5, 76), (.5, 74)],          # - A C E. D
    [(2, 72), (1, 69), (1, None)],                                 # C-- A -
    [(.5, None), (.5, 70), (.5, 74), (.5, 77), (1, 76), (1, 74)],  # - Bb D F E D
    [(1.5, 70), (.5, 67), (2, 64)],                                # Bb. G E--
    [(1, None), (.5, 72), (.5, 76), (1.5, 79), (.5, 76)],          # - C E G. E
    [(2, 77), (1, 74), (1, 72)],                                   # F-- D C
    [(.5, 70), (.5, 69), (.5, 70), (.5, 74), (1.5, 77), (.5, 74)], # Bb A Bb D F. D
    [(2, 76), (1, 72), (1, None)],                                 # E-- C -
    [(1, None), (.5, 69), (.5, 72), (1.5, 76), (.5, 74)],          # (motif returns)
    [(1.5, 74), (.5, 72), (1, 69), (1, 65)],                       # D. C A F
    [(.5, 67), (.5, 70), (1, 74), (.5, 72), (.5, 70), (.5, 67), (.5, 64)],   # G Bb D C Bb G E
    [(.5, 72), (.5, 69), (3, 65)],                                 # C A F---
]


def _seq(bars, beats_per_bar=4):
    """Bar-by-bar (duration, midi|None) lists -> [(on_beat, dur_beat, midi)] (rests dropped)."""
    out, t = [], 0.0
    for b, bar in enumerate(bars):
        t = b * beats_per_bar
        for d, m in bar:
            if m is not None:
                out.append((t, d, m))
            t += d
    return out


def _swing(b, ratio=2.0 / 3.0):
    """Swung time of a straight beat position: the off-beat eighth (x.5) moves to x + ratio."""
    i = np.floor(b + 1e-9)
    f = b - i
    if f <= 0.5:
        return i + f * (ratio / 0.5)
    return i + ratio + (f - 0.5) * ((1 - ratio) / 0.5)


def _swing_part(part):
    out = []
    for on, d, m in part:
        a, z = _swing(on), _swing(on + d)
        out.append((a, z - a, m))
    return out


@lru_cache(maxsize=None)
def _build(name):
    """All parts of one demo in beats: dict(meta..., parts={name: [(on, dur, midi)]}, perc=[(beat, kind, vel)])."""
    if name == "bach":
        parts = {"melody": _twice(_BWV302_S), "alto": _twice(_BWV302_A), "tenor": _twice(_BWV302_T),
                 "bass": _twice(_BWV302_B)}
        return dict(name="bach", bpm=84.0, tonic=2, mode="major", M=4, n_beats=33, parts=parts, perc=[], pickup=1,
                    title_zh="巴赫 众赞歌《坚固保障》BWV 302", title_en="Bach chorale 'Ein feste Burg', BWV 302",
                    source="J. S. Bach, BWV 302 (public domain), first section twice; notes from music21 corpus")
    if name == "pop":
        mel = _seq(_POP_MELODY)
        pad, bass, perc = [], [], []
        for b, (root, tones) in enumerate(_POP_CHORDS):
            t0 = 4 * b
            for m in tones:
                pad.append((t0, 4.0, m))
            bass += [(t0, 1.75, root), (t0 + 2, 1.5, root), (t0 + 3.5, .5, root + 7)]
            for k in range(8):
                perc.append((t0 + .5 * k, "hat", .55 if k % 2 == 0 else .35))
            perc += [(t0, "kick", 1.0), (t0 + 2, "kick", .85), (t0 + 2.5, "kick", .5),
                     (t0 + 1, "clap", .6), (t0 + 3, "clap", .6)]
        return dict(name="pop", bpm=96.0, tonic=7, mode="major", M=4, n_beats=48,
                    parts={"melody": mel, "pad": pad, "bass": bass}, perc=perc,
                    title_zh="原创流行 《晨光》", title_en="Original pop 'Morning Light'",
                    source="original tune written for Duet 1.0")
    if name == "jazz":
        mel = _swing_part(_seq(_JAZZ_MELODY))
        comp, bass, perc = [], [], []
        for b, bar in enumerate(_JAZZ_BARS):
            t0 = 4 * b
            for st, ln, roots, voicing in bar:
                # comping: a short stab on the "and" of the first beat of the chord, a longer one on beat 3
                hits = [(st, min(ln, 2) - .1)] if ln <= 2 else [(st, 1.4), (st + 2.0 + 2 / 3, 1.2)]
                for h, hl in hits:
                    for m in voicing:
                        comp.append((t0 + h, hl, m))
                step = ln / len(roots)
                for i, r in enumerate(roots):
                    bass.append((t0 + st + i * step, step * .9, r))
            for k in range(4):
                perc.append((t0 + k, "ride", .5 if k % 2 == 0 else .62))
                if k % 2 == 1:
                    perc.append((t0 + k + 2 / 3, "ride", .32))
                    perc.append((t0 + k, "chick", .5))
        return dict(name="jazz", bpm=88.0, tonic=5, mode="major", M=4, n_beats=48,
                    parts={"melody": mel, "comp": comp, "bass": bass}, perc=perc,
                    title_zh="原创爵士 《深夜动机》", title_en="Original jazz 'Late-Night Motif'",
                    source="original tune written for Duet 1.0")
    raise KeyError(f"unknown demo {name!r}; known: bach, pop, jazz")


DEMO_IDS = ("bach", "pop", "jazz")
_KEY_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def list_demos():
    out = []
    for d in DEMO_IDS:
        s = _build(d)
        out.append({"id": d, "title_zh": s["title_zh"], "title_en": s["title_en"], "bpm": s["bpm"],
                    "key_name": f"{_KEY_NAMES[s['tonic']]} {s['mode']}", "M": s["M"], "source": s["source"]})
    return out


def demo_parts(name):
    """Every part in beats: {"bpm", "tonic", "M", "parts": {part: [(on, dur, midi)]}, "perc": [(beat, kind, vel)]}."""
    s = _build(name)
    return {"bpm": s["bpm"], "tonic": s["tonic"], "M": s["M"], "n_beats": s["n_beats"],
            "parts": {k: list(v) for k, v in s["parts"].items()}, "perc": list(s["perc"])}


def demo_pickup_beats(name):
    """Beats before the first downbeat of the score (bach: BWV 302 starts on its upbeat quarter -> 1; others 0)."""
    return int(_build(name).get("pickup", 0))


def demo_notes(name):
    """(notes, bpm, tonic, M): the melody as [{"on", "off", "midi"}] in seconds (beat 0 at t = 0)."""
    s = _build(name)
    spb = 60.0 / s["bpm"]
    notes = [{"on": round(on * spb, 6), "off": round((on + d) * spb, 6), "midi": int(m)}
             for on, d, m in s["parts"]["melody"]]
    return notes, s["bpm"], s["tonic"], s["M"]


# ---------------------------------------------------------------------------------------------------------------
# synthesis

def _midi_hz(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def _env(n_on, n_rel, sr, attack, decay=0.0, sustain=1.0):
    """Attack / decay-to-sustain while held, then a cosine release to exactly zero. Length n_on + n_rel."""
    n_att = max(int(attack * sr), 8)
    n_att = min(n_att, max(n_on, 8))
    t = np.arange(n_on) / sr
    held = np.ones(n_on)
    if decay > 0:
        held = sustain + (1 - sustain) * np.exp(-t / decay)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(n_att) / n_att)
    held[:n_att] *= ramp[:min(n_att, n_on)]
    last = held[-1] if n_on else 0.0
    rel = last * (0.5 + 0.5 * np.cos(np.pi * np.arange(n_rel) / max(n_rel, 1)))
    out = np.concatenate([held, rel])
    out[-1] = 0.0
    return out


def _tone(out, t0, dur, midi, amp, harm, sr, attack=0.012, release=0.06, decay=0.0, sustain=1.0,
          vibrato=0.0, gate=0.92):
    """Add one additive-synth note into `out` (in place)."""
    i0 = int(round(t0 * sr))
    n_on = max(int(dur * gate * sr), 16)
    n_rel = int(release * sr)
    n = n_on + n_rel
    if i0 >= len(out):
        return
    n = min(n, len(out) - i0)
    t = np.arange(n) / sr
    f = _midi_hz(midi)
    if vibrato > 0:
        depth = vibrato * np.clip((t - 0.18) / 0.25, 0, 1)            # delayed vibrato, in semitones
        inst = f * 2.0 ** (depth * np.sin(2 * np.pi * 5.0 * t) / 12.0)
        phase = 2 * np.pi * np.cumsum(inst) / sr
    else:
        phase = 2 * np.pi * f * t
    wave = np.zeros(n)
    for k, a in enumerate(harm, start=1):
        if f * k < sr * 0.45:
            wave += a * np.sin(k * phase)
    env = _env(n_on, n_rel, sr, attack, decay, sustain)[:n]
    out[i0:i0 + n] += amp * wave * env


def _perc(out, t0, kind, vel, sr, rng):
    i0 = int(round(t0 * sr))
    if i0 >= len(out):
        return
    if kind == "kick":
        n = int(0.32 * sr)
        t = np.arange(n) / sr
        f = 48 + 70 * np.exp(-t / 0.035)
        w = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / 0.16)
        a = 0.55
    elif kind == "clap":
        n = int(0.16 * sr)
        t = np.arange(n) / sr
        noise = rng.standard_normal(n)
        noise = np.diff(noise, prepend=0.0)                               # tilt up
        w = noise * np.exp(-t / 0.045) * 0.35
        a = 0.16
    elif kind == "hat":
        n = int(0.07 * sr)
        t = np.arange(n) / sr
        noise = np.diff(np.diff(rng.standard_normal(n + 2)))              # crude high-pass
        w = noise * np.exp(-t / 0.018) * 0.25
        a = 0.10
    elif kind == "ride":
        n = int(0.45 * sr)
        t = np.arange(n) / sr
        noise = np.diff(rng.standard_normal(n + 1))
        bell = sum(np.sin(2 * np.pi * fr * t) for fr in (3150.0, 4420.0, 5230.0)) / 3
        w = (0.25 * noise + 0.35 * bell) * np.exp(-t / 0.16)
        a = 0.07
    elif kind == "chick":
        n = int(0.05 * sr)
        t = np.arange(n) / sr
        w = np.diff(np.diff(rng.standard_normal(n + 2))) * np.exp(-t / 0.012) * 0.25
        a = 0.08
    else:
        return
    n_att = int(0.002 * sr)
    w[:n_att] *= np.linspace(0, 1, n_att)
    fade = int(0.01 * sr)
    w[-fade:] *= np.linspace(1, 0, fade)
    n = min(len(w), len(out) - i0)
    out[i0:i0 + n] += a * vel * w[:n]


_LEAD = (1.0, 0.45, 0.28, 0.16, 0.09, 0.05)       # brighter lead
_SOFT = (1.0, 0.22, 0.06)                          # soft backing
_ORGAN = (1.0, 0.35, 0.12, 0.05)                   # chorale inner voices


@lru_cache(maxsize=None)
def _render(name):
    s = _build(name)
    sr = SR
    spb = 60.0 / s["bpm"]
    total = s["n_beats"] * spb + 1.2
    out = np.zeros(int(total * sr))
    p = s["parts"]
    rng = np.random.default_rng(1234)
    for on, d, m in p["melody"]:
        _tone(out, on * spb, d * spb, m, 0.30, _LEAD, sr, attack=0.012, release=0.07, vibrato=0.12, gate=0.9)
    if name == "bach":
        for part, amp in (("alto", 0.085), ("tenor", 0.08), ("bass", 0.11)):
            for on, d, m in p[part]:
                _tone(out, on * spb, d * spb, m, amp, _ORGAN, sr, attack=0.03, release=0.08, gate=0.95)
    elif name == "pop":
        for on, d, m in p["pad"]:
            _tone(out, on * spb, d * spb, m, 0.05, _SOFT, sr, attack=0.08, release=0.25, gate=0.97)
        for on, d, m in p["bass"]:
            _tone(out, on * spb, d * spb, m, 0.16, (1.0, 0.3, 0.08), sr, attack=0.008, release=0.06,
                  decay=0.5, sustain=0.6, gate=0.95)
    elif name == "jazz":
        for on, d, m in p["comp"]:
            _tone(out, on * spb, d * spb, m, 0.055, (1.0, 0.3, 0.1, 0.04), sr, attack=0.006, release=0.18,
                  decay=0.35, sustain=0.35, gate=0.95)
        for on, d, m in p["bass"]:
            _tone(out, on * spb, d * spb, m, 0.17, (1.0, 0.25, 0.06), sr, attack=0.01, release=0.08,
                  decay=0.6, sustain=0.5, gate=0.95)
    for b, kind, vel in s["perc"]:
        _perc(out, b * spb, kind, vel, sr, rng)
    # master: fade the very end, normalise to -3 dBFS
    fade = int(0.4 * sr)
    out[-fade:] *= np.linspace(1, 0, fade)
    peak = float(np.max(np.abs(out))) or 1.0
    y = (out * (0.708 / peak)).astype(np.float32)
    return y


def demo_audio(name):
    """(y, sr): the demo rendered to mono float32 at 22050 Hz (a fresh copy each call)."""
    return _render(name).copy(), SR
