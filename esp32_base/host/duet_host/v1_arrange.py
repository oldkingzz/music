"""Duet 1.0 arranger: Skeleton + Harmony + Settings -> four note stems in BEATS (V1_CONTRACT.md 3.3).

    arrange(skeleton, harmony, settings, model=None, cycle=0) -> {"stems": {...}, "style": {...}}

Stems (each a list of {"b_on", "b_off", "midi", "vel"}, sorted by onset):

- ``melody``  the skeleton melody (made monophonic), velocity shaped a little by the beat's tension.
- ``harmony`` a second voice BELOW the melody. For every stretch of a melody note with one chord (a melody note
  is split where the chord changes under it) the voice takes a chord tone of that beat's chord z in the alto range
  F3..F5 (53..77; extended down to G2 = 43 only when the melody itself is too low) that is consonant with the
  melody. Two-part consonances used (melody minus harmony, in semitones): minor/major 3rd (3, 4) and their
  compounds (15, 16), minor/major 6th (8, 9), perfect 5th (7) and the octave (12). Unison, 2nds, the 4th, the
  tritone and 7ths are never used. A Viterbi pass over the segments picks the line with the lowest total cost:
  3rds/6ths cheap, 5th/octave dearer, small steps cheap and leaps dear, contrary motion rewarded, parallel 5ths /
  octaves forbidden, direct (similar-motion) 5ths/octaves penalised. A melody note with no consonant chord tone
  below it (e.g. F over C-E-G: F-E is a 2nd, F-C a 4th, F-G a 7th) gets an explicit rest in the harmony stem.
  If a model is given and ``v1_hmm.Filter`` exists, its causal alto note is used only as a small bonus for the
  matching candidate: the Filter infers its own chords, so every note still passes the checks above.
- ``chords``  the chord of each span by ``settings["texture"]``: block / arp / epiano / pad / sparse.
  7ths (and 9ths for I ii IV V vi) are added only when the span's mean tension is moderate (0.3..0.7) and density
  allows; they are diatonic by construction (scale degrees z+6, z+1).
- ``bass``    the root on every chord change (always, at every density and cycle); with more density re-struck
  roots, fifths, octave moves and a stepwise approach note into the next root on the beat before a change.

``density`` 0..1 scales the note count of every stem; at 0 every stem still plays (roots, one chord per span,
one harmony note per melody segment). ``cycle`` (Infinite Hold) is a deterministic variation: cycle 0 is the plain
version; cycle c > 0 drifts the density, shifts the chord register, inverts every chord voicing (odd cycles raise
the lowest voice an octave, even cycles drop the top voice), perturbs the harmony line choice and drops a few
non-structural notes (never a bass root on a change beat). The random source is ``random.Random`` seeded with an
integer from (seed, cycle), so the same input + cycle gives the same output in every process.

``voice == "cdr061"``: harmony = ``harmonizers.ThirdBelow`` on every melody note (the 0.6.1 rule, called
directly), chords and bass empty; density and cycle do not change this mode.

Times are beats; ``tempo`` and ``transpose`` are applied at render, not here, so the 28..96 MIDI bound holds
before transpose. Every stem passes one final normaliser: clamp to [0, K], drop zero-length notes, fold MIDI into
28..96, truncate same-pitch overlaps, cast to plain int/float (JSON-able).

Theory constants are local on purpose (no dependency on v1_theory): z = 0..6 = I ii iii IV V vi vii (major key),
pitch class relative to the tonic = (midi - tonic) % 12.
"""
from __future__ import annotations

import math
import random

try:                                    # package import (engine, tests with host/ on sys.path)
    from .harmonizers import ThirdBelow
except ImportError:                     # pragma: no cover - run as a loose module
    from harmonizers import ThirdBelow  # type: ignore

MAJOR = (0, 2, 4, 5, 7, 9, 11)
ALTO = (53, 77)
MIDI_LO, MIDI_HI = 28, 96
EPS = 1e-6
NINTH_OK = (0, 1, 3, 4, 5)          # I ii IV V vi: the diatonic 9th is a whole step above the root
TEXTURES = ("block", "arp", "epiano", "pad", "sparse")

DEFAULTS = {"tempo": 1.0, "transpose": 0, "warmth": 0.5, "perc": 1.0, "density": 0.5, "space": 0.3, "air": 0.0,
            "air_kind": "none", "texture": "block", "voice": "v1", "source_level": 0.6, "seed": 0}


# ----------------------------------------------------------------------------------------------- theory helpers

def degree_pc(z, step):
    """Relative pitch class of scale degree z + step (step 0 = root, 2 = third, 4 = fifth, 6 = 7th, 1 = 9th)."""
    return MAJOR[(z + step) % 7]


def triad_rel(z):
    return [degree_pc(z, 0), degree_pc(z, 2), degree_pc(z, 4)]


def _abs_pcs(rel, tonic):
    return [(tonic + r) % 12 for r in rel]


def _fold(m, lo=MIDI_LO, hi=MIDI_HI):
    m = int(m)
    while m < lo:
        m += 12
    while m > hi:
        m -= 12
    return m


def _nearest(pc, target, lo, hi):
    """MIDI with pitch class pc nearest to target inside [lo, hi] (folded if needed)."""
    best = None
    for m in range(lo, hi + 1):
        if m % 12 == pc and (best is None or abs(m - target) < abs(best - target)):
            best = m
    return best if best is not None else _fold(target - ((target - pc) % 12))


# ----------------------------------------------------------------------------------------------- normaliser

def _normalise(events, K):
    """Clamp to [0, K], fold midi, drop zero-length notes, truncate same-pitch overlaps, plain types, sorted."""
    clean = []
    for e in events:
        a = max(0.0, float(e["b_on"]))
        b = min(float(K), float(e["b_off"]))
        if b - a < 1e-3:
            continue
        clean.append({"b_on": round(a, 6), "b_off": round(b, 6), "midi": _fold(e["midi"]),
                      "vel": round(min(1.0, max(0.0, float(e.get("vel", 0.6)))), 4)})
    clean.sort(key=lambda e: (e["b_on"], e["midi"], e["b_off"]))
    last = {}
    out = []
    for e in clean:
        p = last.get(e["midi"])
        if p is not None and e["b_on"] < p["b_off"]:
            p["b_off"] = e["b_on"]
        out.append(e)
        last[e["midi"]] = e
    return [e for e in out if e["b_off"] - e["b_on"] >= 1e-3]


# ----------------------------------------------------------------------------------------------- inputs

def _settings(settings):
    s = dict(DEFAULTS)
    for k, v in (settings or {}).items():
        s[k] = v
    s["density"] = min(1.0, max(0.0, float(s.get("density", 0.5))))
    if s.get("texture") not in TEXTURES:
        s["texture"] = "block"
    if s.get("voice") not in ("v1", "cdr061"):
        s["voice"] = "v1"
    try:
        s["seed"] = int(s.get("seed", 0))
    except (TypeError, ValueError):
        s["seed"] = 0
    return s


class _Song:
    """Beat grid view of the inputs: K beats, z and tension per beat (padded if the lists are short)."""

    def __init__(self, skeleton, harmony):
        bt = list(skeleton.get("beat_times") or [])
        chords = list((harmony or {}).get("chords") or [])
        self.bt = [float(x) for x in bt]
        if len(bt) >= 2:
            self.K = len(bt) - 1
        else:
            self.K = len(chords)
        self.tonic = int(skeleton.get("tonic", 0)) % 12
        self.gated = 0
        try:
            M = int(skeleton.get("M") or 4)
        except (TypeError, ValueError):
            M = 4
        self.M = M if M in (3, 4) else 4
        zs = [int(c.get("z", 0)) % 7 for c in chords]
        if not zs:
            zs = [0]
        self.z = [zs[min(k, len(zs) - 1)] for k in range(self.K)]
        ten = [float(x) for x in ((harmony or {}).get("tension") or [])]
        if not ten:
            ten = [0.3]
        self.t = [min(1.0, max(0.0, ten[min(k, len(ten) - 1)])) for k in range(self.K)]
        # evidence (audio input only): per-beat support of each relative pc in the ORIGINAL recording, from the
        # skeleton chroma with the 3rd-harmonic leakage removed, divided by the row maximum (0..1). None per beat
        # without evidence (silent beat, or no audio: then nothing is gated).
        self.sup = [None] * self.K
        ch = skeleton.get("chroma") if skeleton.get("has_audio") else None
        if ch:
            for k in range(min(self.K, len(ch))):
                row = [max(0.0, float(x)) for x in ch[k]]
                fixed = [max(0.0, row[p] - LEAK5 * row[(p - 7) % 12]) for p in range(12)]
                mx = max(fixed)
                if mx > 1e-9:
                    self.sup[k] = [x / mx for x in fixed]
        self.has_evidence = any(x is not None for x in self.sup)
        self.p = [1.0] * self.K
        for k in range(min(self.K, len(chords))):
            try:
                self.p[k] = min(1.0, max(0.0, float(chords[k].get("p", 1.0))))
            except (TypeError, ValueError):
                pass
        # spans: maximal runs of equal z -> (b0, b1, z)
        self.spans = []
        k = 0
        while k < self.K:
            j = k
            while j + 1 < self.K and self.z[j + 1] == self.z[k]:
                j += 1
            self.spans.append((k, j + 1, self.z[k]))
            k = j + 1

    def beat(self, b):
        return min(self.K - 1, max(0, int(math.floor(b + EPS))))

    def z_at(self, b):
        return self.z[self.beat(b)]

    def t_at(self, b):
        return self.t[self.beat(b)]

    def span_t(self, b0, b1):
        return sum(self.t[b0:b1]) / max(1, b1 - b0)

    def span_sup(self, b0, b1):
        """Mean evidence support (12 values) over the beats b0..b1-1 that have evidence, or None."""
        rows = [self.sup[k] for k in range(max(0, b0), min(self.K, b1)) if self.sup[k] is not None]
        if not rows:
            return None
        return [sum(r[p] for r in rows) / len(rows) for p in range(12)]

    def seg_sup(self, a, b):
        """Evidence support over the beats that the stretch [a, b) touches, or None."""
        return self.span_sup(int(math.floor(a + EPS)), max(int(math.floor(a + EPS)) + 1, int(math.ceil(b - EPS))))

    def sec_to_beat(self, s):
        bt = self.bt
        if len(bt) < 2:
            return 0.0
        if s <= bt[0]:
            return 0.0
        for k in range(len(bt) - 1):
            if s < bt[k + 1]:
                return k + (s - bt[k]) / max(1e-9, bt[k + 1] - bt[k])
        return float(len(bt) - 1)


def _melody(song, skeleton):
    """Monophonic melody in beats: each note ends no later than the next onset."""
    notes = []
    for n in skeleton.get("melody") or []:
        try:
            if "b_on" in n and "b_off" in n:
                a, b = float(n["b_on"]), float(n["b_off"])
            else:
                a, b = song.sec_to_beat(float(n["on"])), song.sec_to_beat(float(n["off"]))
            m = _fold(int(round(float(n["midi"]))))
        except (KeyError, TypeError, ValueError):
            continue
        a, b = max(0.0, a), min(float(song.K), b)
        if b - a >= 1e-3:
            notes.append([a, b, m])
    notes.sort(key=lambda x: (x[0], -x[2]))
    mono = []
    for n in notes:
        if mono and n[0] < mono[-1][1]:
            if n[0] - mono[-1][0] < 1e-3:       # same onset: keep the first (highest) only
                continue
            mono[-1][1] = n[0]
        mono.append(n)
    return [n for n in mono if n[1] - n[0] >= 1e-3]


# ----------------------------------------------------------------------------------------------- harmony voice

# Evidence gating (audio input): an arrangement note on a pitch class the recording does not play at that moment is
# heard as a wrong note against the `source` stem. Measured in tests/test_v1_quality.py (clash table).
LEAK5 = 0.2                      # same overtone-leak correction as v1_hmm.audio_loglik
SUP_TRIAD = 0.15                 # a triad tone needs this support to be played by chords / harmony
SUP_COLOUR = 0.35                # a 7th / 9th colour tone needs this much (it is only colour)
WEAK_COST = 6.0                  # harmony-voice cost of an unsupported chord tone (rest costs REST_COST)

PERFECT = (0, 7)
REST_COST = 40.0                 # dearer than any finite leap: rest only when forced
INF = float("inf")


def _interval_cost(i):
    """Cost of melody - harmony = i semitones, or None if not a usable two-part consonance."""
    if i in (3, 4):
        return 0.0
    if i in (8, 9):
        return 0.3
    if i in (15, 16):
        return 0.9
    if i == 7:
        return 1.3
    if i == 12:
        return 2.2
    return None


def _segments(song, mel):
    """Split each melody note where the chord changes under it: [(s0, s1, m, z, note_index)]."""
    segs = []
    for idx, (a, b, m) in enumerate(mel):
        cuts = [a]
        k = int(math.floor(a + EPS)) + 1
        while k < b - EPS:
            if 0 < k < song.K and song.z[k] != song.z[k - 1]:
                cuts.append(float(k))
            k += 1
        cuts.append(b)
        for s0, s1 in zip(cuts, cuts[1:]):
            if s1 - s0 >= 1e-3:
                segs.append((s0, s1, m, song.z_at(s0), idx))
    return segs


def _filter_hints(model, song, mel):
    """Causal alto notes of v1_hmm.Filter per melody note, or None (module missing / any error)."""
    if model is None or not mel:
        return None
    try:
        from . import v1_hmm  # noqa: WPS433 (optional, written by another agent)
        f = v1_hmm.Filter(model)
        f.start({"tonic": song.tonic, "M": song.M, "K": song.K, "pos": [k % song.M for k in range(song.K)]})
        hints = []
        prev_dur = 0.0
        for i, (a, b, m) in enumerate(mel):
            h = f.step(i, a, m, prev_dur)
            hints.append(int(h) if h is not None else -1)
            prev_dur = b - a
        return hints
    except Exception:   # noqa: BLE001 - the Filter is optional; any failure means "no hint"
        return None


def _harmony(song, mel, density, rng, cycle, model):
    segs = _segments(song, mel)
    if not segs:
        return [], False
    hints = _filter_hints(model, song, mel)
    step_w = 0.25 + 0.45 * (1.0 - density)          # low density: the voice moves less (and merges more)
    cands = []                                        # per segment: [(h or None, local cost)]
    for (s0, s1, m, z, idx) in segs:
        pcs = set(_abs_pcs(triad_rel(z), song.tonic))
        sup = song.seg_sup(s0, s1)
        opts = []
        for lo, extra in ((ALTO[0], 0.0), (43, 1.5)):
            for h in range(lo, ALTO[1] + 1):
                if h % 12 not in pcs or h >= m:
                    continue
                c = _interval_cost(m - h)
                if c is None:
                    continue
                c += extra + 0.02 * abs(h - 65)
                if sup is not None and sup[(h - song.tonic) % 12] < SUP_TRIAD:
                    c += WEAK_COST
                if hints is not None and hints[idx] == h:
                    c -= 0.8
                if cycle > 0:
                    c += rng.random() * 0.9
                opts.append((h, c))
            if opts:
                break
        opts.append((None, REST_COST))
        cands.append(opts)

    def trans(p, q, i):
        """Cost from candidate p of segment i-1 to candidate q of segment i."""
        hp, hq = p[0], q[0]
        if hp is None or hq is None:
            return 0.0
        sp, sq = segs[i - 1], segs[i]
        if sq[0] - sp[1] > 1.0 + EPS:        # far apart: no voice-leading relation
            return 0.0
        mp, mq = sp[2], sq[2]
        ip, iq = (mp - hp) % 12, (mq - hq) % 12
        dm, dh = mq - mp, hq - hp
        if ip == iq and iq in PERFECT and dm != 0 and dh != 0:
            return INF                                 # parallel 5ths / octaves
        c = step_w * abs(dh)
        if abs(dh) > 4:
            c += 0.6
        if abs(dh) > 7:
            c += 2.0
        if iq in PERFECT and dm != 0 and dh != 0 and (dm > 0) == (dh > 0):
            c += 0.8                                   # direct 5th/octave
        if dm != 0 and dh != 0 and (dm > 0) != (dh > 0):
            c -= 0.3                                   # contrary motion
        if hq >= mp:
            c += 0.5                                   # overlaps the previous melody note
        return c

    n = len(segs)
    cost = [[c for (_, c) in cands[0]]]
    back = [[-1] * len(cands[0])]
    for i in range(1, n):
        row, brow = [], []
        for q in cands[i]:
            best, bj = INF, 0
            for j, p in enumerate(cands[i - 1]):
                v = cost[i - 1][j] + trans(p, q, i)
                if v < best:
                    best, bj = v, j
            row.append(best + q[1])
            brow.append(bj)
        cost.append(row)
        back.append(brow)
    j = min(range(len(cost[-1])), key=lambda x: cost[-1][x])
    path = [0] * n
    for i in range(n - 1, -1, -1):
        path[i] = j
        j = back[i][j]

    events = []
    for i, (s0, s1, m, z, idx) in enumerate(segs):
        h = cands[i][path[i]][0]
        if h is None:
            continue
        vel = 0.42 + 0.18 * song.t_at(s0)
        if events and events[-1]["midi"] == h and abs(events[-1]["b_off"] - s0) < EPS:
            events[-1]["b_off"] = s1                   # held under a moving melody (oblique motion)
        else:
            events.append({"b_on": s0, "b_off": s1, "midi": h, "vel": vel})
    if cycle > 0 and len(events) > 2:
        events = [e for i, e in enumerate(events) if i == 0 or rng.random() > 0.08]
    return events, hints is not None


# ----------------------------------------------------------------------------------------------- chords

def _colour(z, tension, density, allow_ninth):
    """Relative pcs of the chord: triad, + 7th / 9th only for moderate tension and enough density."""
    rel = triad_rel(z)
    moderate = 0.3 <= tension <= 0.7
    if moderate and density >= 0.35:
        rel = rel + [degree_pc(z, 6)]
        if allow_ninth and density >= 0.6 and z in NINTH_OK:
            rel = [rel[0], rel[1], rel[3], degree_pc(z, 1)]    # drop the 5th for the 9th
    return rel


def _voicings(pcs, lo, hi, max_span):
    """All voicings with each pc exactly once inside [lo, hi], span <= max_span, sorted ascending."""
    opts = [[m for m in range(lo, hi + 1) if m % 12 == pc] for pc in pcs]
    out = [[]]
    for o in opts:
        out = [v + [m] for v in out for m in o]
    res = []
    for v in out:
        v = sorted(v)
        if len(set(v)) == len(v) and v[-1] - v[0] <= max_span:
            res.append(v)
    return res


def _lead_cost(prev, v):
    if not prev:
        return 0.0
    return sum(min(abs(m - p) for p in prev) for m in v) + sum(min(abs(p - m) for m in v) for p in prev) * 0.5


def _choose_voicing(pcs, prev, lo, hi, center, max_span, mel_floor=None):
    cands = _voicings(pcs, lo, hi, max_span) or _voicings(pcs, lo - 12, hi + 12, max_span + 7)
    if not cands:
        return sorted(_nearest(pc, center, lo, hi) for pc in pcs)

    def cost(v):
        c = _lead_cost(prev, v) + 0.35 * abs(sum(v) / len(v) - center)
        if len(v) > 1 and v[1] - v[0] < 3 and v[0] < 55:
            c += 2.0                                   # muddy close interval low down
        if mel_floor is not None and v[-1] >= mel_floor:
            c += 1.5                                   # keep the chord top under the melody
        return c
    return min(cands, key=lambda v: (cost(v), v))


def _invert(v, cycle):
    """Cycle variation of a voicing: odd cycles raise the lowest voice an octave, even cycles drop the top one."""
    if cycle <= 0 or len(v) < 2:
        return v
    v = list(v)
    if cycle % 2 == 1:
        v[0] += 12
    else:
        v[-1] -= 12
    return sorted(set(v))


def _mel_floor(mel, b0, b1):
    ms = [m for (a, b, m) in mel if a < b1 and b > b0]
    return min(ms) if ms else None


def _span_voicings(song, mel, density, texture, cycle, lo, hi, center, max_span, upper=False):
    """One voicing per span, voice-led from the previous one."""
    out = []
    prev = None
    for (b0, b1, z) in song.spans:
        t = song.span_t(b0, b1)
        sup = song.span_sup(b0, b1)
        if upper:
            rel = [degree_pc(z, 2), degree_pc(z, 4)]
            moderate = 0.3 <= t <= 0.7
            if moderate:
                rel.append(degree_pc(z, 6))
                if z in NINTH_OK and density >= 0.5:
                    rel.append(degree_pc(z, 1))
            else:
                rel.append(degree_pc(z, 0))
            if density < 0.5:
                rel = rel[:2] if len(rel) > 2 else rel
        else:
            rel = _colour(z, t, density, allow_ninth=texture in ("epiano", "pad", "sparse"))
        if sup is not None:
            triad = triad_rel(z)
            rel = [r for r in rel if sup[r] >= (SUP_TRIAD if r in triad else SUP_COLOUR)]
            song.gated += 1
        if not rel:                                    # nothing of this chord is in the recording: rest
            out.append([])
            continue
        pcs = _abs_pcs(rel, song.tonic)
        v = _choose_voicing(pcs, prev, lo, hi, center, max_span, _mel_floor(mel, b0, b1))
        prev = v
        out.append(_invert(v, cycle))
    return out


def _bar_starts(song, b0, b1):
    return [b for b in range(b0, b1) if b % song.M == 0]


def _chords_block(song, mel, d, cycle, rng, center):
    vs = _span_voicings(song, mel, d, "block", cycle, 48, 72, center, 12)
    ev = []
    held = {}
    for (b0, b1, z), v in zip(song.spans, vs):
        strikes = {b0}
        if d >= 0.4:
            strikes.update(_bar_starts(song, b0, b1))
        if d >= 0.75:
            strikes.update(b for b in range(b0, b1) if b % song.M == (2 if song.M == 4 else 1))
        if d >= 0.95:
            strikes.update(range(b0, b1))
        strikes = sorted(strikes)
        if cycle > 0:
            strikes = [s for s in strikes if s == b0 or rng.random() > 0.15]
        t = song.span_t(b0, b1)
        new_held = {}
        for si, s in enumerate(strikes):
            end = strikes[si + 1] - 0.08 if si + 1 < len(strikes) else b1
            for m in v:
                if si == 0 and d < 0.7 and m in held:
                    held[m]["b_off"] = end                      # common tone held across the change
                    new_held[m] = held[m]
                    continue
                e = {"b_on": s, "b_off": end, "midi": m, "vel": 0.36 + 0.14 * t}
                ev.append(e)
                new_held[m] = e
        held = {m: e for m, e in new_held.items() if abs(e["b_off"] - b1) < EPS}
    return ev


def _chords_pad(song, mel, d, cycle, rng, center):
    vs = _span_voicings(song, mel, d, "pad", cycle, 45, 76, center - 2, 19)
    ev = []
    held = {}
    for (b0, b1, z), v in zip(song.spans, vs):
        notes = list(v)
        if not notes:
            held = {}
            continue
        if d >= 0.5 and notes[-1] + 12 <= 84:
            notes.append(notes[-1] + 12)                         # airy doubling on top
        strikes = [b0]                                           # one tied chord per same-z span
        t = song.span_t(b0, b1)
        new_held = {}
        for si, s in enumerate(strikes):
            end = strikes[si + 1] if si + 1 < len(strikes) else b1
            for m in notes:
                if si == 0 and d < 0.6 and m in held:
                    held[m]["b_off"] = end                       # tie common tones across changes
                    new_held[m] = held[m]
                    continue
                e = {"b_on": s, "b_off": end, "midi": m, "vel": 0.3 + 0.1 * t}
                ev.append(e)
                new_held[m] = e
        held = new_held
    return ev


def _chords_arp(song, mel, d, cycle, rng, center):
    vs = _span_voicings(song, mel, d, "arp", cycle, 50, 76, center, 14)
    n = 1 if d < 0.3 else (2 if d < 0.7 else 4)
    step = 1.0 / n
    ev = []
    for (b0, b1, z), v in zip(song.spans, vs):
        if not v:
            continue
        pat = list(v) + [v[0] + 12]
        if d >= 0.5:
            pat = pat + pat[-2:0:-1]                             # up-down
        if cycle % 2 == 1:
            pat = pat[::-1]
        t = song.span_t(b0, b1)
        i = 0
        pos = float(b0)
        while pos < b1 - EPS:
            m = pat[i % len(pat)]
            skip = cycle > 0 and i > 0 and rng.random() < 0.08
            if not skip:
                ev.append({"b_on": pos, "b_off": min(float(b1), pos + step * 1.8), "midi": m,
                           "vel": (0.4 if i % n == 0 else 0.32) + 0.12 * t})
            i += 1
            pos = b0 + i * step
    return ev


def _comp_hits(M, d):
    if M == 3:
        return [0.0, 1.5] if d < 0.4 else ([0.0, 1.5, 2.5] if d < 0.75 else [0.0, 1.0, 1.5, 2.5])
    return [0.0, 2.5] if d < 0.4 else ([0.0, 1.5, 2.5] if d < 0.75 else [0.0, 1.5, 2.5, 3.5])


def _chords_epiano(song, mel, d, cycle, rng, center):
    vs = _span_voicings(song, mel, d, "epiano", cycle, 52, 74, center + 1, 13)
    span_of = [0] * song.K
    for si, (b0, b1, z) in enumerate(song.spans):
        for k in range(b0, b1):
            span_of[k] = si
    hits = set()
    for bar in range(0, song.K, song.M):
        for h in _comp_hits(song.M, d):
            if bar + h < song.K - EPS:
                hits.add(bar + h)
    starts = {b0 for (b0, b1, z) in song.spans}
    for s in starts:                                    # every change is played (on it or pushed half a beat)
        if s not in hits and (s - 0.5) not in hits:
            hits.add(float(s))
    hits = sorted(hits)
    if cycle > 0:
        hits = [h for h in hits if (h in starts or (h + 0.5) in starts) or rng.random() > 0.15]
    ev = []
    for i, h in enumerate(hits):
        k = song.beat(h)
        si = span_of[k]
        if h - math.floor(h) > EPS and (k + 1) in starts and k + 1 < song.K and not song.has_evidence:
            si = span_of[k + 1]                          # anticipation: the push plays the next chord
            # (not over a recording: the source still plays the current chord there -> wrong notes)
        nxt = hits[i + 1] if i + 1 < len(hits) else float(song.K)
        dur = 0.9 if h - math.floor(h) < EPS else 0.45
        end = min(nxt, h + dur)
        t = song.t_at(h)
        accent = 0.06 if h - math.floor(h) > EPS else 0.0
        for m in vs[si]:
            ev.append({"b_on": h, "b_off": end, "midi": m, "vel": 0.34 + 0.12 * t + accent})
    return ev


def _chords_sparse(song, mel, d, cycle, rng, center):
    vs = _span_voicings(song, mel, d, "sparse", cycle, 62, 86, center + 12, 14, upper=True)
    ev = []
    for (b0, b1, z), v in zip(song.spans, vs):
        L = b1 - b0
        dur = min(L * 0.6, 1.0 + 1.2 * d)
        t = song.span_t(b0, b1)
        for m in v:
            ev.append({"b_on": b0, "b_off": b0 + dur, "midi": m, "vel": 0.26 + 0.1 * t})
    return ev


CHORD_FN = {"block": _chords_block, "pad": _chords_pad, "arp": _chords_arp, "epiano": _chords_epiano,
            "sparse": _chords_sparse}


# ----------------------------------------------------------------------------------------------- bass

def _bass(song, d, cycle, rng):
    lo, hi = 33, 52
    target = 41 + (3 if cycle % 3 == 1 else (-3 if cycle % 3 == 2 and cycle > 0 else 0))
    roots = []
    prev = None
    for (b0, b1, z) in song.spans:
        pc = (song.tonic + degree_pc(z, 0)) % 12
        r = _nearest(pc, prev if prev is not None else target, lo, hi)
        if prev is not None and abs(r - target) > 7:      # do not drift out of the register
            r = _nearest(pc, (prev + target) // 2, lo, hi)
        roots.append(r)
        prev = r
    onsets = []                                            # (beat, midi, vel, structural)
    scale_abs = set((song.tonic + p) % 12 for p in MAJOR)
    for si, ((b0, b1, z), r) in enumerate(zip(song.spans, roots)):
        t = song.span_t(b0, b1)
        fifth = r + 7 if r + 7 <= 55 else r - 5
        octave = r + 12 if r + 12 <= 60 else r - 12
        onsets.append((b0, r, 0.72 + 0.12 * t, True))
        for b in range(b0 + 1, b1):
            pos = b % song.M
            last = (b == b1 - 1) and si + 1 < len(song.spans)
            if last and d >= 0.7:
                nr = roots[si + 1]
                cands = [nr + 2, nr - 2, nr + 1, nr - 1]
                cands = [c for c in cands if c % 12 in scale_abs and c != nr] or [nr - 1]
                if cycle % 2 == 1 and d >= 0.85:
                    cands = [nr - 1] + cands                 # chromatic approach from below
                a = min(cands, key=lambda c: (abs(c - (onsets[-1][1])), c))
                onsets.append((b, _fold(a, lo - 5, hi + 5), 0.55 + 0.1 * t, False))
            elif pos == 0 and d >= 0.25:
                onsets.append((b, r, 0.66 + 0.1 * t, False))
            elif song.M == 4 and pos == 2 and d >= 0.45:
                onsets.append((b, fifth, 0.58 + 0.1 * t, False))
            elif d >= 0.7 and pos in (1, 3) or (song.M == 3 and d >= 0.7 and pos == 2):
                onsets.append((b, octave if pos == 1 else fifth, 0.52 + 0.1 * t, False))
            elif d >= 0.9:
                onsets.append((b, r, 0.5 + 0.1 * t, False))
    if cycle > 0:
        onsets = [o for o in onsets if o[3] or rng.random() > 0.12]
    ends = {b1 for (b0, b1, z) in song.spans}
    ev = []
    for i, (b, m, v, s) in enumerate(onsets):
        nxt = onsets[i + 1][0] if i + 1 < len(onsets) else song.K
        end = nxt - 0.04 if nxt in ends or i + 1 == len(onsets) else nxt - 0.02
        if d < 0.25:
            end = nxt                                       # low density: legato, roots held
        ev.append({"b_on": b, "b_off": max(b + 0.25, end), "midi": m, "vel": v})
    return ev, roots


# ----------------------------------------------------------------------------------------------- main

def _cycle_rng(seed, cycle):
    return random.Random((int(seed) & 0xFFFFFFFF) * 1000003 + int(cycle) * 7919 + 17)


def arrange(skeleton, harmony, settings=None, model=None, cycle=0):
    """Skeleton + Harmony + Settings -> Arrangement (V1_CONTRACT.md 3.3). Deterministic in (inputs, cycle)."""
    s = _settings(settings)
    cycle = max(0, int(cycle or 0))
    song = _Song(skeleton or {}, harmony or {})
    style = dict(s)
    style["cycle"] = cycle
    empty = {"melody": [], "harmony": [], "chords": [], "bass": []}
    if song.K <= 0:
        style["arrange"] = {"K": 0}
        return {"stems": empty, "style": style}

    mel = _melody(song, skeleton or {})
    rng = _cycle_rng(s["seed"], cycle)
    d = s["density"]
    if cycle > 0 and s["voice"] != "cdr061":
        d = min(1.0, max(0.0, d + 0.18 * math.sin(1.7 * cycle + 0.3 * s["seed"])))
    center = 60 + ((0, 4, -3, 6, -5)[cycle % 5] if cycle > 0 else 0)

    mel_ev = []
    for (a, b, m) in mel:
        t = song.t_at(a)
        accent = 0.05 if abs(a - round(a)) < EPS and int(round(a)) % song.M == 0 else 0.0
        mel_ev.append({"b_on": a, "b_off": b, "midi": m, "vel": 0.6 + 0.25 * t + accent})

    info = {"K": song.K, "density_eff": round(d, 4), "spans": len(song.spans), "filter_hint": False,
            "evidence": any(x is not None for x in song.sup)}
    if s["voice"] == "cdr061":
        tb = ThirdBelow()
        tb.start({"tonic": song.tonic, "M": song.M, "K": song.K, "pos": [k % song.M for k in range(song.K)]})
        harm = []
        prev_dur = 0.0
        for i, e in enumerate(mel_ev):
            h = tb.step(i, e["b_on"], e["midi"], prev_dur)
            prev_dur = e["b_off"] - e["b_on"]
            if h is not None and h >= 0:
                harm.append({"b_on": e["b_on"], "b_off": e["b_off"], "midi": int(h), "vel": e["vel"] * 0.8})
        stems = {"melody": mel_ev, "harmony": harm, "chords": [], "bass": []}
    else:
        harm, used = _harmony(song, mel, d, rng, cycle, model)
        info["filter_hint"] = used
        chords = CHORD_FN[s["texture"]](song, mel, d, cycle, rng, center)
        bass, roots = _bass(song, d, cycle, rng)
        stems = {"melody": mel_ev, "harmony": harm, "chords": chords, "bass": bass}
    stems = {k: _normalise(v, song.K) for k, v in stems.items()}
    style["arrange"] = info
    return {"stems": stems, "style": style}
