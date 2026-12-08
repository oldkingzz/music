"""Duet fast path, harmony after the fact: a second voice made from the singer's own recording.

Not real time, so it can do what the board cannot: look at the whole take, find the key and the chords first, settle
every note with the notes around it in view, and sing the harmony in the singer's own voice instead of a synth tone.

    harm, info = make(voc, an, f0_100)

  voc      the vocal (float32 mono, 44.1 kHz)
  an       c3_lib.analyse()'s dict: tonic_pc (major scale; a minor song is decoded in its relative major), beats,
           chord_per_beat (0..6: the diatonic triad on that scale degree). None: key from the sung notes, no chords.
  f0_100   RMVPE F0 in Hz at 100 frames/s (0 = unvoiced), from c2_vc_lib.f0_track

Steps: (1) notes: F0 -> semitones, the singer's own tuning offset removed, median over 75 ms, runs shorter than
110 ms merged into a neighbour; (2) one harmony note per melody note, below it: a tone of the scale, preferring a
tone of the chord sounding then, a third or sixth, and a small step from the previous harmony note; (3) the WORLD
vocoder re-sings the recording with F0 moved by that interval and the spectral envelope left alone (same vowel,
same person); consonants are turned down so they are not doubled.
"""
import collections

import numpy as np

FS = 22050                 # WORLD runs here: the board's recording has nothing above 8 kHz
FRAME_MS = 5.0
MAJOR = (0, 2, 4, 5, 7, 9, 11)
CHANGE_S = 0.07            # a change of note costs as much as sitting 1 semitone off for this long (so a blip must
                           # last about twice this to become a note)
HARM_DB = -4.0             # harmony level against the lead
HARM_DELAY_MS = 18.0       # a little behind the lead, as a second singer would be
LOW_LIMIT = 40             # E2: never below


def _runs(q):
    """[(start, end, value)] of equal neighbours."""
    out, s = [], 0
    for i in range(1, len(q) + 1):
        if i == len(q) or q[i] != q[s]:
            out.append([s, i, int(q[s])])
            s = i
    return out


def notes_from_f0(f0, hop_s):
    """f0 (Hz, 0 = unvoiced) -> (q, detune): q[i] = the settled MIDI note of frame i (-1 = none)."""
    v = f0 > 1
    m = np.where(v, 69 + 12 * np.log2(np.maximum(f0, 1e-6) / 440.0), 0.0)
    if v.sum() < 10:
        return np.full(len(f0), -1), 0.0
    frac = m[v] - np.round(m[v])
    ang = np.angle(np.mean(np.exp(2j * np.pi * frac)))          # the singer's tuning against A440, circular mean
    detune = float(ang / (2 * np.pi))
    # Settle the notes with the whole line in view: the cheapest path through the semitones, where a frame costs its
    # distance from the note (capped at 2 semitones) and every change of note costs CHANGE. A slide's passing
    # semitone or a vibrato peak is cheaper to sit through than to follow; a real new note is not.
    md = m - detune
    q = np.full(len(f0), -1)
    change = CHANGE_S / hop_s
    idx = np.flatnonzero(v)
    splits = np.flatnonzero(np.diff(idx) > max(1, int(round(0.06 / hop_s)))) + 1     # a rest of 60 ms starts anew
    for seg in np.split(idx, splits):
        x = md[seg]
        lo, hi = int(np.floor(x.min())) - 1, int(np.ceil(x.max())) + 1
        states = np.arange(lo, hi + 1)
        cost = np.minimum(np.abs(x[:, None] - states[None, :]), 2.0)
        acc = cost[0].copy()
        back = np.zeros((len(seg), len(states)), dtype=np.int32)
        for i in range(1, len(seg)):
            j = int(np.argmin(acc))
            stay = acc
            jump = acc[j] + change
            take = jump < stay
            back[i] = np.where(take, j, np.arange(len(states)))
            acc = np.where(take, jump, stay) + cost[i]
        path = np.zeros(len(seg), dtype=np.int32)
        path[-1] = int(np.argmin(acc))
        for i in range(len(seg) - 1, 0, -1):
            path[i - 1] = back[i, path[i]]
        q[seg] = states[path]
    return q, detune


def key_from_notes(q):
    """Tonic pitch class of the major scale that holds most of the sung time."""
    h = np.bincount(q[q >= 0] % 12, minlength=12).astype(float)
    best = max(range(12), key=lambda t: sum(h[(t + d) % 12] for d in MAJOR) + 0.5 * h[t] + 0.25 * h[(t + 7) % 12])
    return int(best)


def choose(mel_runs, tonic, chord_at):
    """One harmony note per melody note. mel_runs: [(t_mid, midi)]. Returns [(midi_h, why)]."""
    scale = {(tonic + d) % 12 for d in MAJOR}
    out, prev = [], None
    for t_mid, n in mel_runs:
        chord = chord_at(t_mid)
        best, best_s, why = None, -1e9, ""
        for iv in range(3, 10):
            h = n - iv
            if h < LOW_LIMIT:
                continue
            s = 0.0
            in_scale, in_chord = (h % 12) in scale, chord is not None and (h % 12) in chord
            # A third below is the sound people call "harmony": it wins whenever it is in the scale. The chord only
            # tips the choice between the two thirds, or picks the sixth when no third fits. (The first version let
            # the chord win outright and sang many fourths and fifths, which read as a second tune, 11-29.)
            s += 0.8 if in_chord else 0.0
            s += 1.0 if in_scale else -3.0
            s += {3: 2.2, 4: 2.2, 8: 0.9, 9: 0.9, 5: -0.6, 7: -1.0, 6: -2.0}[iv]
            if prev is not None:
                s -= 0.18 * abs(h - prev)
            if s > best_s:
                best, best_s, why = h, s, ("chord tone" if in_chord else "scale tone") + f", {iv} below"
        if best is None:
            best, why = n - 12, "octave (too low for a third)"
        out.append((best, why))
        prev = best
    return out


def make(voc, an, f0_100, sr=44100):
    import librosa
    import pyworld as pw
    from scipy.ndimage import uniform_filter1d
    N = len(voc)
    x = librosa.resample(np.asarray(voc, dtype=np.float32), orig_sr=sr, target_sr=FS).astype(np.float64)
    n_fr = int(len(x) / FS * 1000 / FRAME_MS) + 1
    t = np.arange(n_fr) * FRAME_MS / 1000.0
    # F0 on WORLD's frame grid from RMVPE's (10 ms): nearest for voicing, linear for the value inside voiced stretches
    t100 = np.arange(len(f0_100)) * 0.01
    idx = np.clip(np.round(t / 0.01).astype(int), 0, len(f0_100) - 1)
    voiced = f0_100[idx] > 1
    lf = np.where(f0_100 > 1, np.log(np.maximum(f0_100, 1e-6)), np.nan)
    good = ~np.isnan(lf)
    f0 = np.zeros(n_fr)
    if good.sum() >= 2:
        f0[voiced] = np.exp(np.interp(t[voiced], t100[good], lf[good]))
    f0 = pw.stonemask(x, f0, t, FS)                             # refine on the waveform
    f0[~voiced] = 0.0
    sp = pw.cheaptrick(x, f0, t, FS)
    ap = pw.d4c(x, f0, t, FS)

    hop = FRAME_MS / 1000.0
    q, detune = notes_from_f0(f0, hop)
    runs = [r for r in _runs(q) if r[2] >= 0]
    if an and an.get("tonic_pc") is not None:
        # The analysis rounds the singer's tuning its own way; a voice half-way between two semitones can land one
        # semitone off from the notes here. The two grids differ by a rigid shift, so take the neighbour of the
        # analysis key that holds most of the sung time (the chords move with it: they are scale degrees).
        t0 = int(an["tonic_pc"])
        hist = np.bincount(q[q >= 0] % 12, minlength=12).astype(float)
        fit = {d: sum(hist[(t0 + d + x) % 12] for x in MAJOR) for d in (0, -1, 1)}
        best_d = max(fit, key=lambda d: (fit[d], d == 0))
        tonic = (t0 + (best_d if fit[best_d] > 1.15 * fit[0] else 0)) % 12
    else:
        tonic = key_from_notes(q)
    beats = np.asarray(an.get("beats") or [], dtype=float) if an else np.zeros(0)
    cpb = list(an.get("chord_per_beat") or []) if an else []

    def chord_at(tm):
        if not len(beats) or not cpb:
            return None
        k = int(np.clip(np.searchsorted(beats, tm, side="right") - 1, 0, min(len(beats), len(cpb)) - 1))
        z = int(cpb[k])
        if not 0 <= z <= 6:
            return None
        return {(tonic + MAJOR[(z + d) % 7]) % 12 for d in (0, 2, 4)}

    picks = choose([((s + e) / 2 * hop, n) for s, e, n in runs], tonic, chord_at)
    shift = np.zeros(n_fr)
    last = -4.0
    cursor = 0
    for (s, e, n), (h, _) in zip(runs, picks):
        shift[cursor:s] = last                                   # unvoiced gap: hold (it is not heard)
        last = float(h - n)
        shift[s:e] = last
        cursor = e
    shift[cursor:] = last
    shift = uniform_filter1d(shift, size=max(1, int(round(0.04 / hop))), mode="nearest")   # 40 ms glide between notes
    f0h = np.where(f0 > 1, f0 * 2.0 ** (shift / 12.0), 0.0)
    y = pw.synthesize(f0h, sp, ap, FS, FRAME_MS)
    # consonants and breaths are not doubled: unvoiced frames down to 30 %, 20 ms ramps
    g = uniform_filter1d(np.where(f0 > 1, 1.0, 0.3), size=max(1, int(round(0.02 / hop))), mode="nearest")
    y = y[: len(x)] * np.interp(np.arange(min(len(y), len(x))) / FS, t, g)
    y = librosa.resample(y.astype(np.float32), orig_sr=FS, target_sr=sr)
    d = int(HARM_DELAY_MS / 1000.0 * sr)
    y = np.concatenate([np.zeros(d, np.float32), y])[:N]
    y = np.pad(y, (0, max(0, N - len(y))))
    rms = lambda a: float(np.sqrt(np.mean(np.asarray(a, dtype=np.float64) ** 2)) + 1e-12)   # noqa: E731
    y = (y * (rms(voc) / rms(y)) * 10 ** (HARM_DB / 20)).astype(np.float32)
    scale = {(tonic + dd) % 12 for dd in MAJOR}
    dur = sum(e - s for s, e, _ in runs) or 1
    iv = collections.Counter(int(n - h) for (_, _, n), (h, _) in zip(runs, picks))
    info = {"notes": len(runs), "tonic_pc": tonic, "detune_cents": round(100 * detune, 1),
            "melody_time_in_scale": round(sum(e - s for s, e, n in runs if n % 12 in scale) / dur, 3),
            "harmony_notes_on_chord_tones": round(sum(1 for _, w in picks if w.startswith("chord")) / max(1, len(picks)), 3),
            "intervals_below": dict(sorted(iv.items())), "shortest_note_ms": round(min((e - s) for s, e, _ in runs) * FRAME_MS) if runs else None,
            "method": "RMVPE F0 -> settled notes -> scale / chord-tone harmony below -> WORLD resynthesis of the same voice"}
    return y, info
