"""Take mode on the Mac side: a Python mirror of what the board does with a recorded take (sketch duet_live 0.4.0
and 0.5.0, firmware/libraries/DuetCore/src/duet_take.h and LiveChain's take part), so checks and tests can say
what the board must play.

    notes = notes_from_events(live_note_dicts)     # her HEARD_ON / HEARD_OFF events while recording -> notes
    clean(notes)                                   # the team's cleanRecording (MIN_NOTE_MS, MERGE_GAP_MS)
    playback_events(notes, harmony, melody=True, harmony_on=True)   # what the playback sends as LIVE_NOTE
    playback_events(notes, harmony, transpose=-3, tempo=50)          # ... with the playback settings (0.5.0)

The playback settings (firmware 0.5.0, duet_take.h): applied only when played, after harmonising: played note =
note + transpose clamped to 0..127 (the "no harmony" -1 is tested before), played time = ms * 100 // tempo.
"""
from typing import List, Optional, Sequence

from . import harmonizers, proto

MIN_NOTE_MS = 100      # the team's constants (quantization_code_4), same as duet_take.h
MERGE_GAP_MS = 120


def notes_from_events(events: Sequence[dict]) -> List[dict]:
    """HEARD_ON / HEARD_OFF LIVE_NOTE dicts of one recording, in order -> [{midi, vel, on_ms, off_ms}]."""
    out, open_ = [], None
    for e in events:
        if e["kind"] == proto.LN_HEARD_ON:
            open_ = {"midi": e["midi"], "vel": e.get("vel", 0), "on_ms": e["t_ms"], "off_ms": None}
            out.append(open_)
        elif e["kind"] == proto.LN_HEARD_OFF and open_ is not None:
            open_["off_ms"] = e["t_ms"]
            open_ = None
    return [n for n in out if n["off_ms"] is not None]


def clean(notes: Sequence[dict]) -> List[dict]:
    """Their cleanRecording: drop notes shorter than MIN_NOTE_MS, then merge same-pitch notes separated by at most
    MERGE_GAP_MS (the earlier note is extended). Returns new dicts."""
    kept = [dict(n) for n in notes if n["off_ms"] - n["on_ms"] >= MIN_NOTE_MS]
    if len(kept) >= 2:   # pass 1b (0.6.1): undo octave errors, as take_clean in duet_take.cpp
        hist = [0] * 128
        for k in kept:
            hist[k["midi"] & 127] += 1
        med, acc = 0, 0
        for m in range(128):
            acc += hist[m]
            if acc * 2 >= len(kept):
                med = m
                break

        def fold(v):
            while v - med > 7:
                v -= 12
            while med - v > 7:
                v += 12
            return v
        for i, k in enumerate(kept):
            f = fold(k["midi"])
            if f == k["midi"] or f < 0 or f > 127:
                continue
            nx = fold(kept[i + 1]["midi"]) if i + 1 < len(kept) else -1
            if (i > 0 and kept[i - 1]["midi"] == f) or nx == f:
                k["midi"] = f
    out: List[dict] = []
    for n in kept:
        if out and out[-1]["midi"] == n["midi"] and n["on_ms"] - out[-1]["off_ms"] <= MERGE_GAP_MS:
            out[-1]["off_ms"] = n["off_ms"]
        else:
            out.append(n)
    return out


def harmonize(notes: Sequence[dict], plugin: Optional[str], tonic: int = 0, bpm: int = 120) -> List[int]:
    """Duet's note per cleaned note, as the board computes it (onset and prev_dur in beats, -1 = no harmony)."""
    if not plugin:
        return [-1] * len(notes)
    h = harmonizers.make(plugin)
    h.start({"tonic": tonic, "M": 4, "K": 0, "pos": []})
    out = []
    for i, n in enumerate(notes):
        onset = proto.f32(n["on_ms"] / 1000 * bpm / 60)
        prev = None if i == 0 else proto.f32((notes[i - 1]["off_ms"] - notes[i - 1]["on_ms"]) / 1000 * bpm / 60)
        m = h.step(i, onset, n["midi"], prev)
        out.append(m if m is not None and 0 <= m <= 127 else -1)
    return out


def level(info: dict) -> int:
    """INFO take=N as a number: 0 = no take mode, 1 = take mode (0.4.x), 2 = with transpose / tempo (0.5.0)."""
    try:
        return int(info.get("take", 0))
    except (TypeError, ValueError):
        return 0


def play_note(midi: int, transpose: int) -> int:
    """duet_take.h take_play_note: note + transpose, clamped to 0..127."""
    return max(0, min(127, int(midi) + int(transpose)))


def play_ms(ms: int, tempo: int) -> int:
    """duet_take.h take_play_ms: recorded ms * 100 // tempo (tempo 0 counts as 100)."""
    return min(0xFFFFFFFF, int(ms) * 100 // (int(tempo) or proto.TEMPO_DEFAULT))


def playback_events(notes: Sequence[dict], harmony: Sequence[int], melody: bool = True,
                    harmony_on: bool = True, transpose: int = 0, tempo: int = 100) -> List[tuple]:
    """The LIVE_NOTE events of a playback: (kind, midi, t_ms) per note: her ON, Duet's ON, her OFF, Duet's OFF.
    transpose / tempo are clamped as the board clamps them (-12..+12, 50..200)."""
    tr, tp = proto.clamp_transpose(transpose), proto.clamp_tempo(tempo)
    out = []
    for n, h in zip(notes, harmony):
        m, on, off = play_note(n["midi"], tr), play_ms(n["on_ms"], tp), play_ms(n["off_ms"], tp)
        hh = play_note(h, tr) if h >= 0 else -1
        if melody:
            out.append((proto.LN_HEARD_ON, m, on))
        if harmony_on and h >= 0:
            out.append((proto.LN_SUNG_ON, hh, on))
        if melody:
            out.append((proto.LN_HEARD_OFF, m, off))
        if harmony_on and h >= 0:
            out.append((proto.LN_SUNG_OFF, hh, off))
    return out


def played_ms(dur_ms: int, tempo: int) -> int:
    """The length of a take on the played timeline (TAKE_STATE dur_ms when not recording)."""
    return play_ms(dur_ms, proto.clamp_tempo(tempo))


def paired(events):
    """Every ON has its OFF (same voice, same note) and no OFF comes without an ON: no voice is left sounding."""
    open_ = {}
    for kind, midi, _t in events:
        voice = "duet" if kind in (proto.LN_SUNG_ON, proto.LN_SUNG_OFF) else "her"
        key = (voice, midi)
        if kind in (proto.LN_HEARD_ON, proto.LN_SUNG_ON):
            open_[key] = open_.get(key, 0) + 1
        else:
            open_[key] = open_.get(key, 0) - 1
            if open_[key] < 0:
                return False
    return all(v == 0 for v in open_.values())


def stopped_prefix(got, want):
    """A playback stopped early: got = a prefix of want, then only the OFFs of the notes that were sounding."""
    n = 0
    while n < min(len(got), len(want)) and got[n] == want[n]:
        n += 1
    rest = got[n:]
    return n > 0 and len(rest) <= 2 and all(k in (proto.LN_HEARD_OFF, proto.LN_SUNG_OFF) for k, _m, _t in rest) and \
        paired(got)

