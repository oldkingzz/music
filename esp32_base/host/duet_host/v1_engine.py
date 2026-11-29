"""Duet 1.0 engine: the facade the web layer and the tests use (V1_CONTRACT.md sections 3 and 4, `v1_engine.py`).

    eng = Engine()
    s = eng.open_demo("pop")                  # or open_audio(bytes, name) / open_notes(notes, ...)
    r = eng.render(s["session"], settings, loop=None, cycle=0)
    wav = eng.stem_wav(r["render_id"], "melody")
    ab = eng.ab(s["session"], settings)       # {"cdr061": Render, "v1": Render}
    k = eng.keys_start(7, "v1"); eng.keys_note(k, 67, t)

Analysis (open_*)
  Skeleton from v1_analyze (demos go through analyze_audio like any upload). Chords: v1_hmm.chords_from_obs on an
  observation matrix, then v1_tension.tension_curve.
  - Audio (and demos): obs = OBS_SCALE * per-beat chroma (rows sum to 1). The HMM's evidence is lam * logB @ v with v
    in beats of melody time; one unit-sum chroma row is "one beat of evidence", too weak against the
    stay-inside-the-bar transitions, so the decoder sits on one chord. OBS_SCALE was CALIBRATED on the three demos
    (scale 1..16, also row powers, floors, neighbour pooling and melody mixing; plain scaling was best). Accuracy
    per beat against the intended chords (`tests/test_v1_engine.py --calibrate`), pickup as below:
        scale 1:  bach 0.27  pop 0.83  jazz 0.50   mean 0.535
        scale 3:  bach 0.45  pop 0.83  jazz 0.71   mean 0.665  (jazz alone is best here)
        scale 10: bach 0.70  pop 0.79  jazz 0.60   mean 0.698  (shipped; 10 and 11 give the best mean)
        scale 10 without the bach pickup: bach 0.61
    (bach reference = best diatonic triad of Bach's four voices per beat; pop/jazz = the roots of the chord lists the
    demos were written from.) The demo answers are used only by the calibration in tests/test_v1_engine.py, never
    here.
  - Notes: obs = NOTES_OBS_SCALE (1.0) * melody time per beat: exactly the evidence the tables were trained on.
  - Bar positions: pos[k] = (k - pickup_beats) % M feeds the HMM transitions and tension. `pickup_beats` is an
    optional argument of every open_*; for the built-in demos it comes from v1_demos.demo_pickup_beats(name) (bach: 1, BWV 302 starts on its
    upbeat quarter). Frame `bar`
    and loop bars stay beat // M from beat 0 (that is what the page and the scene compute); only the HMM, tension,
    the arrangement's bar grid and the OLED "bar x.y" label use the pickup.

Render (render)
  settings -> v1_state.clamp_settings; arrangement by v1_arrange.arrange (for a pickup the arranger gets
  (M - pickup) % M empty lead-in beats so its bar starts land on the real downbeats; they are cut off again);
  transpose added to the note stems (folded by octaves into 28..96); beat times / tempo; each note stem by
  v1_synth.render_stem with stem_instrument -> warmth_filter -> reverb(space). source = v1_liquid.reshape (already
  warmed) * source_level -> reverb(space); silent when has_audio is false. air = ambience(air_kind) * air.
  voice "cdr061": source and air silent (the bare 0.6.1 sound; the arranger leaves chords and bass empty).
  One gain on all six stems: the render is normalised to TARGET_LUFS (-16, v1_synth.integrated_lufs of the summed
  mix) but never above a -1 dBFS sum peak; a loop render is normalised on its own audio (deterministic: the same
  request gives the same bytes in every process; Hold cycles differ in level by well under 1 dB). The melody stem is ducked over a recording
  (melody_gain: it doubles the melody the source already sings). Render["mix"] reports these gains.
  All six stems have exactly the same length.
  Full render length = (max(duration, last beat) + END_TAIL_S) / tempo.
  Loop render (loop = {"bar0", "bar1"}, bar1 EXCLUSIVE, bars = beats bar*M from beat 0): exactly the length of those
  beats after tempo. Note events overlapping the window are clipped to it (so a chord tied in from before bar0 is
  struck again at the loop start); the stems are rendered into a long buffer with LOOP_TAIL_S of room, warmed and
  reverberated there, and the tail is folded back onto the start (sum of all periods = the steady state of endless
  repetition, so nothing jumps at the seam). source: the reshaped audio of the window with the audio after the
  window equal-power crossfaded into the start (XF_S), then a circular reverb. air: ambience crossfaded the same way.
  The render's `loop` carries the seam measurements (jump vs typical sample step, RMS dB difference of the last and
  first 50 ms) of the summed mix.
  Render dict = contract 3.5 plus `arrangement` (stems after transpose, beats, absolute), `loop` (null when not
  looping), `cycle`, `pickup_beats`, `timing`.

Frames (contract 3.6) at 20 Hz, n = ceil(samples * 20 / sr): beat / phase from the render's beat times, chord of the
beat, tension and surprise interpolated between beat centres, levels = RMS of each stem over 50 ms around t divided
by the loudest stem-window of the render, servo = 90 + 20 (2 tension - 1) - 3 cos(2 pi phase) clamped 70..110 (the swing peaks mid-beat, where the
beat's tension is sampled),
(tension = the per-piece RELATIVE tension of relative_tension(); tension_raw = the v1_tension value; harmony carries
both too; the arranger and the live keys use the raw scale),
oled = 4 ASCII lines <= 21 chars.

Live keys: keys_start / keys_note with the causal v1_hmm.Filter (see Keys).

Memory: renders are kept as 16-bit WAV bytes in an LRU capped at LRU_CAP_BYTES; sessions (with their audio) in an
LRU of MAX_SESSIONS. Thread-safe: one engine lock for the tables, one lock per render key so the same request is
computed once while concurrent callers wait for it.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import math
import threading
import time
import wave

import numpy as np

from . import harmonizers, v1_analyze, v1_arrange, v1_demos, v1_hmm, v1_liquid, v1_state, v1_synth, v1_tension
from .v1_theory import CT, MAJOR, chord_name, roman

SR = 22050
STEMS = ["melody", "harmony", "chords", "bass", "source", "air"]
NOTE_STEMS = ["melody", "harmony", "chords", "bass"]
FRAMES_HZ = 20
OBS_SCALE = 10.0                 # chroma evidence scale (calibrated, see module docstring)
NOTES_OBS_SCALE = 1.0            # melody-time evidence: the tables' native unit
DEMO_PICKUP_BEATS = {n: None for n in ("bach", "pop", "jazz")}  # kept for importers; values: v1_demos.demo_pickup_beats
END_TAIL_S = 1.5                 # room for the last release and reverb (in original seconds; / tempo)
LOOP_TAIL_S = 6.0                # long-buffer room for loop renders (note release 1.6 s + reverb <= 3.6 s)
XF_S = 0.08                      # crossfade at the loop seam for audio-like stems
LEVEL_WIN_S = 0.05
LRU_CAP_BYTES = 120 * 1024 * 1024
MAX_SESSIONS = 8
MIDI_LO, MIDI_HI = 28, 96
MAX_NOTES = 4000
TARGET_LUFS = -16.0              # every render is normalised to this integrated loudness (peak-capped at -1 dBFS)
MEL_DUCK = 0.8                   # melody stem gain over a recording: 1 - MEL_DUCK * min(1, source_level / MEL_KNEE)
BASS_GAIN = 0.7                  # bass stem trim: with the source at 0.3 the bass took >1/3 of the energy below 120 Hz
MEL_KNEE = 0.18                  # every prism (source_level >= 0.18) gets the full duck
TENSION_LO, TENSION_HI, TENSION_FLAT = 0.08, 0.92, 0.05     # relative tension scale, see relative_tension()
MIDI_MAX_S = 90.0
KEYS_MAX = 64
KEYS_GAP_BEATS = 8.0             # a pause longer than this starts a new phrase (fresh Filter)
KEYS_SPB = 0.6                   # live keys: seconds per beat (100 bpm) unless keys_start gets a bpm


class NotFound(KeyError):
    """Unknown session / render / keys id (the web layer answers 404)."""


def _sha(*parts):
    h = hashlib.sha1()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode())
    return h.hexdigest()[:12]


def _ascii(s):
    s = str(s).replace("°", "o").replace("♭", "b").replace("♯", "#")
    return s.encode("ascii", "replace").decode("ascii").replace("?", "")


def _fold(m):
    m = int(m)
    while m < MIDI_LO:
        m += 12
    while m > MIDI_HI:
        m -= 12
    return m


def _fit(y, n):
    y = np.asarray(y, dtype=np.float32)
    if len(y) >= n:
        return y[:n].copy()
    return np.concatenate([y, np.zeros(n - len(y), np.float32)])


def _fold_tail(y, n):
    """Sum all n-sample periods of y onto the first one (circular wrap of tails)."""
    y = np.asarray(y, dtype=np.float64)
    out = np.zeros(n)
    for i in range(0, len(y), n):
        seg = y[i:i + n]
        out[:len(seg)] += seg
    return out


def melody_gain(settings, over_audio):
    """Gain of the melody stem. Over a recording the `source` stem already sings the melody, so a second copy at
    full level is a detuned doubling with small timing offsets (measured 6 ms median, up to ~40 ms): it is kept
    only as a quiet shimmer while the source is up, and comes back as the source is turned down
    (source_level 0 -> 1.0, 0.09 -> 0.6, >= 0.18 -> 0.2). Note / keys input (no recording) and cdr061 keep 1.0."""
    if not over_audio or settings.get("voice") == "cdr061":
        return 1.0
    lvl = float(settings.get("source_level", 0.6))
    return float(1.0 - MEL_DUCK * min(1.0, max(0.0, lvl) / MEL_KNEE))


def relative_tension(raw):
    """Per-piece relative tension: the piece's own 5th percentile -> TENSION_LO (0.08), 95th -> TENSION_HI (0.92),
    linear in between, clipped to 0..1 (monotonic, so the order of beats by tension is kept). A flat piece (5-95 %
    range under TENSION_FLAT = 0.05) is returned unchanged rather than blown up. The raw v1_tension values of the
    demos span only ~0.02..0.75 (median 0.2-0.26), too small to swing the servo or light the scene's arcs."""
    r = np.asarray(raw, dtype=float)
    if r.size == 0:
        return r
    lo, hi = np.percentile(r, 5), np.percentile(r, 95)
    if hi - lo < TENSION_FLAT:
        return np.clip(r, 0.0, 1.0)
    return np.clip(TENSION_LO + (r - lo) * (TENSION_HI - TENSION_LO) / (hi - lo), 0.0, 1.0)


def midi_to_notes(data, max_s=MIDI_MAX_S):
    """Standard MIDI File bytes -> (notes [{"on","off","midi"}] seconds, bpm, M). Tempo map applied by mido;
    drum channel (10, index 9) ignored; melody = skyline: in every stretch between note events the highest sounding
    note, consecutive stretches of one note merged, fragments under 80 ms dropped; capped at max_s seconds."""
    import mido
    try:
        mf = mido.MidiFile(file=io.BytesIO(bytes(data)))
    except Exception as e:  # noqa: BLE001 - any parse failure is a bad upload
        raise ValueError(f"could not read MIDI file: {e}")
    bpm, M = None, 4
    t = 0.0
    active = {}                # (ch, note) -> on time
    spans = []                 # (on, off, midi)
    for msg in mf:             # merged tracks, msg.time = seconds since the previous message (tempo map applied)
        t += float(msg.time)
        if t > max_s + 30:
            break
        if msg.type == "set_tempo" and bpm is None:
            bpm = 60e6 / float(msg.tempo)
        elif msg.type == "time_signature" and t <= 0.01 and msg.numerator in (3, 6):
            M = 3 if msg.numerator == 3 else 4
        elif msg.type in ("note_on", "note_off"):
            if msg.channel == 9:
                continue
            key = (msg.channel, msg.note)
            if msg.type == "note_on" and msg.velocity > 0:
                if key in active:
                    spans.append((active.pop(key), t, msg.note))
                active[key] = t
            elif key in active:
                spans.append((active.pop(key), t, msg.note))
    for (ch, n), on in active.items():
        spans.append((on, t, n))
    spans = [(a, min(b, max_s), m) for a, b, m in spans if a < max_s and b > a]
    if not spans:
        raise ValueError("MIDI file has no notes outside the drum channel")
    cuts = sorted({x for a, b, _ in spans for x in (a, b)})
    notes = []
    for a, b in zip(cuts, cuts[1:]):
        top = None
        for i, (on, off, m) in enumerate(spans):
            if on <= a + 1e-9 and off >= b - 1e-9 and (top is None or m > top[1]):
                top = (i, m)
        if top is None:
            continue
        if notes and notes[-1]["_i"] == top[0] and abs(notes[-1]["off"] - a) < 1e-6:
            notes[-1]["off"] = b
        else:
            notes.append({"on": a, "off": b, "midi": int(top[1]), "_i": top[0]})
    out = [{"on": round(n["on"], 5), "off": round(n["off"], 5), "midi": n["midi"]}
           for n in notes if n["off"] - n["on"] >= 0.08]
    bpm = float(np.clip(bpm or 120.0, 30.0, 300.0))
    return out[:MAX_NOTES], bpm, M


def _peak_of(stems):
    n = max(len(y) for y in stems.values())
    acc = np.zeros(n)
    for y in stems.values():
        acc[:len(y)] += np.asarray(y, dtype=np.float64)
    p = float(np.max(np.abs(acc))) if n else 0.0
    return p if np.isfinite(p) and p > 1e-9 else 0.0


def wav_bytes(y, sr=SR):
    """float -> 16-bit mono WAV bytes (clipped to +-1)."""
    a = np.clip(np.nan_to_num(np.asarray(y, dtype=np.float64)), -1.0, 1.0)
    pcm = np.round(a * 32767.0).astype("<i2").tobytes()
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm)
    return bio.getvalue()


def wav_to_array(data):
    """16-bit mono WAV bytes -> float32 array (tests / levels)."""
    with wave.open(io.BytesIO(data), "rb") as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0


def seam_metrics(y, sr=SR):
    """How seamless a loop is: jump between the last and first sample vs the typical sample step, and the RMS
    difference (dB) between the last and first 50 ms."""
    y = np.asarray(y, dtype=np.float64)
    d = np.abs(np.diff(y))
    typical = float(np.percentile(d, 99.9)) if len(d) else 0.0
    jump = float(abs(y[0] - y[-1])) if len(y) else 0.0
    w = max(1, int(0.05 * sr))
    r_end = float(np.sqrt(np.mean(y[-w:] ** 2)) + 1e-9)
    r_beg = float(np.sqrt(np.mean(y[:w] ** 2)) + 1e-9)
    return {"jump": round(jump, 6), "step_p999": round(typical, 6),
            "rms_db_diff": round(20 * math.log10(r_end / r_beg), 3)}


# ------------------------------------------------------------------------------------------------ live keys
class Keys:
    """One live-keyboard session: the causal v1_hmm.Filter over the notes played so far.

    t is the client's clock in seconds (any origin). onset in beats = (t - t_first) / spb; the previous note is
    taken to last until this one (there are no key-ups on this path). Non-monotonic t is clamped; a pause longer
    than KEYS_GAP_BEATS starts a new phrase (fresh Filter), so the Filter never loops over a huge gap.
    voice v1: the Filter's note + chord tones of the believed chord voiced below it (2-3 notes).
    voice cdr061: harmonizers.ThirdBelow (the 0.6.1 rule), one note. Chord and tension come from the Filter in both.
    """

    def __init__(self, model, tonic, voice, bpm=None):
        self.model = model
        self.tonic = int(tonic) % 12
        self.voice = voice if voice in ("v1", "cdr061") else "v1"
        self.spb = 60.0 / float(bpm) if bpm else KEYS_SPB
        self.lock = threading.Lock()
        self._restart()

    def _restart(self):
        self.f = v1_hmm.Filter(self.model)
        self.f.start({"tonic": self.tonic, "M": 4})
        self.tb = harmonizers.ThirdBelow()
        self.tb.start({"tonic": self.tonic, "M": 4, "K": 1 << 20, "pos": []})
        self.t0 = None
        self.last_on = None
        self.i = 0
        self.prev_z = None
        self.recent = collections.deque(maxlen=6)

    def note(self, midi, t):
        midi = int(midi)
        t = float(t)
        if self.t0 is not None:
            on = (t - self.t0) / self.spb
            if on - self.last_on > KEYS_GAP_BEATS:
                self._restart()
        if self.t0 is None:
            self.t0 = t
        on = max((t - self.t0) / self.spb, self.last_on + 1e-3 if self.last_on is not None else 0.0)
        prev = None if self.last_on is None else on - self.last_on
        h = self.f.step(self.i, on, midi, prev)
        b = self.f.last_belief
        b = np.asarray(b if b is not None else self.model.pi, dtype=float)
        z = int(np.argmax(b))
        if self.voice == "cdr061":
            hb = self.tb.step(self.i, on, midi, prev)
            harm = [int(hb)] if hb is not None and hb >= 0 else []
        else:
            harm = [int(h)] if h is not None and h >= 0 else []
            top = harm[0] if harm else midi
            used = {top % 12, midi % 12}
            floor = max(12, min(MIDI_LO, top - 12))          # very low keys may go below 28 to keep 2-3 notes
            for pc_rel in sorted(CT[z], key=lambda p: (p != MAJOR[z], p)):     # root first
                pc = (self.tonic + pc_rel) % 12
                if pc in used:
                    continue
                m = top - ((top - pc) % 12 or 12)
                while m < floor:
                    m += 12
                if m < top and m not in harm:
                    harm.append(m)
                    used.add(pc)
                if len(harm) >= 3:
                    break
        # tension of this moment with the v1_tension formula (pc distribution of the recent notes)
        self.recent.append((midi - self.tonic) % 12)
        d = np.zeros(12)
        for j, p in enumerate(self.recent):
            d[p] += 0.6 ** (len(self.recent) - 1 - j)
        d /= d.sum()
        stab = 0.5 * float(d @ v1_tension.W_PC) + 0.5 * float(b @ v1_tension.W_Z)
        tri = min(1.0, 4.0 * float(sum(d[p] * d[p + 6] for p in range(6))))
        lead = min(1.0, 2.0 * d[11] + 4.0 * d[5] * d[11])
        row = self.model.pi if self.prev_z is None else self.model.A[v1_hmm.tkey(int(on) % 4, 4)][self.prev_z]
        worst = -math.log(float(row.min()))
        trans = -math.log(float(row[z])) / worst if worst > 0 else 0.0
        c = v1_tension.COEF
        ten = float(np.clip(c["stability"] * stab + c["tritone"] * tri + c["leading"] * lead
                            + c["transition"] * trans, 0, 1))
        self.prev_z = z
        self.last_on = on
        self.i += 1
        return {"harmony": harm, "chord": {"z": z, "roman": roman(z), "name": chord_name(z, self.tonic)},
                "tension": round(ten, 4), "beat": round(on, 3)}


# ------------------------------------------------------------------------------------------------ engine
class Engine:
    def __init__(self, lru_cap_bytes=LRU_CAP_BYTES, max_sessions=MAX_SESSIONS):
        self.model = v1_hmm.load_model()
        self.lru_cap = int(lru_cap_bytes)
        self.max_sessions = int(max_sessions)
        self._lock = threading.RLock()
        self._sessions = collections.OrderedDict()
        self._renders = collections.OrderedDict()   # rid -> {"meta", "wav", "bytes"}
        self._render_bytes = 0
        self._key_locks = {}
        self._open_locks = {}
        self._keys = collections.OrderedDict()
        self._demo_sid = {}
        self.stats = {"renders_computed": 0, "renders_evicted": 0, "sessions_opened": 0}
        self._warm_lock = threading.Lock()
        self.warm_state = "cold"                     # cold | warming | warm | failed
        self.warm_seconds = None

    # ------------------------------------------------------------------ sessions
    def _store_session(self, sess):
        with self._lock:
            self._sessions[sess["id"]] = sess
            self._sessions.move_to_end(sess["id"])
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
            self.stats["sessions_opened"] += 1

    def _session(self, sid):
        with self._lock:
            s = self._sessions.get(str(sid))
            if s is None:
                raise NotFound(f"unknown session {sid!r}")
            self._sessions.move_to_end(s["id"])
            return s

    def _once(self, key, fn):
        """Run fn() once per key at a time (concurrent identical opens wait for the first)."""
        with self._lock:
            lk = self._open_locks.setdefault(key, threading.Lock())
        with lk:
            return fn()

    @staticmethod
    def _public(sess):
        return {"session": sess["id"], "skeleton": sess["skeleton"], "harmony": sess["harmony"],
                "pickup_beats": sess["pickup_beats"], "timing": sess["timing"]}

    @staticmethod
    def _audio_ll(sk, sa):
        """Chord evidence of an audio skeleton: v1_hmm.audio_loglik on its chroma + the bass rows of SkeletonAudio."""
        K = len(sk["beat_times"]) - 1
        ch = np.zeros((K, 12))
        c = np.asarray(sk["chroma"], dtype=float).reshape(-1, 12)[:K]
        ch[:len(c)] = c
        bass = ratio = None
        if sa is not None and getattr(sa, "bass_chroma", None) is not None:
            b = np.asarray(sa.bass_chroma, dtype=float).reshape(-1, 12)
            r = np.asarray(sa.bass_ratio, dtype=float).reshape(-1)
            if len(b) == K and len(r) == K:
                bass, ratio = np.roll(b, -int(sk["tonic"]), axis=1), r
        return v1_hmm.audio_loglik(ch, bass, ratio)

    def _finish_open(self, sk, sa, obs, pickup, t_an, ll=None):
        t1 = time.perf_counter()
        M = int(sk.get("M", 4))
        K = len(sk["beat_times"]) - 1
        pickup = int(pickup or 0) % M
        pos = [(k - pickup) % M for k in range(K)]
        sk = dict(sk, pos=pos, pickup_beats=pickup)
        harm = self._harmony(sk, obs, pos, ll)
        sid = _sha(sk["id"], pickup)
        sess = {"id": sid, "skeleton": sk, "harmony": harm, "audio": sa, "pickup_beats": pickup,
                "timing": {"analysis_s": round(t_an, 3), "harmony_s": round(time.perf_counter() - t1, 3)},
                "src_cache": collections.OrderedDict(), "src_lock": threading.Lock()}
        self._store_session(sess)
        return self._public(sess)

    def _harmony(self, sk, obs, pos, ll=None):
        M = int(sk.get("M", 4))
        K = len(sk["beat_times"]) - 1
        if ll is not None:
            z, belief = v1_hmm.chords_from_ll(ll, M, pos=pos, model=self.model)
        else:
            obs = np.asarray(obs, dtype=float).reshape(-1, 12)[:K]
            if len(obs) < K:
                obs = np.vstack([obs, np.zeros((K - len(obs), 12))])
            z, belief = v1_hmm.chords_from_obs(obs, M, pos=pos, model=self.model)
        tension, surprise, terms = v1_tension.tension_curve(sk, z, belief, self.model)
        tonic = int(sk["tonic"])
        chords = [{"k": k, "z": int(z[k]), "roman": roman(z[k]), "name": chord_name(z[k], tonic),
                   "p": round(float(belief[k, z[k]]), 4), "belief": [round(float(x), 4) for x in belief[k]]}
                  for k in range(K)]
        rel = relative_tension(tension)
        return {"chords": chords, "tension": [round(float(x), 4) for x in rel],
                "tension_raw": [round(float(x), 4) for x in tension],
                "surprise": [round(float(x), 4) for x in surprise],
                "parts": {"tension_terms": [{k: round(float(v), 4) for k, v in t.items()} for t in terms],
                          "obs_scale": float(OBS_SCALE if sk.get("has_audio") else NOTES_OBS_SCALE),
                          "emission": "audio_template" if ll is not None else "melody_table",
                          "pos": list(pos)}}

    def open_demo(self, name, pickup_beats=None):
        if name not in v1_demos.DEMO_IDS:
            raise NotFound(f"unknown demo {name!r}; known: {', '.join(v1_demos.DEMO_IDS)}")

        def go():
            sid = self._demo_sid.get((name, pickup_beats))
            if sid is not None:
                with self._lock:
                    sess = self._sessions.get(sid)
                if sess is not None:              # already analysed: the same input gives the same session
                    return self._public(sess)
            t0 = time.perf_counter()
            y, sr = v1_demos.demo_audio(name)
            _, bpm, _, M = v1_demos.demo_notes(name)
            sk, sa = v1_analyze.analyze_audio(y, sr, name, kind="demo", M=M)
            t_an = time.perf_counter() - t0
            p = pickup_beats
            if p is None:
                p = 0
                pk = v1_demos.demo_pickup_beats(name)
                if pk:
                    # the demo's first downbeat (score beat pk) -> the nearest beat of the analysed grid
                    bt = np.asarray(sk["beat_times"])
                    p = int(np.argmin(np.abs(bt[:-1] - pk * 60.0 / bpm)))
            obs = OBS_SCALE * np.asarray(sk["chroma"], dtype=float)
            out = self._finish_open(sk, sa, obs, p, t_an, ll=self._audio_ll(sk, sa))
            self._demo_sid[(name, pickup_beats)] = out["session"]
            return out
        return self._once(("demo", name, pickup_beats), go)

    def open_audio(self, data, name="upload", pickup_beats=0, M=4):
        if not data:
            raise ValueError("empty upload")
        t0 = time.perf_counter()
        sk, sa = v1_analyze.analyze_file(bytes(data), name, M=int(M) if int(M) in (3, 4) else 4)
        t_an = time.perf_counter() - t0
        obs = OBS_SCALE * np.asarray(sk["chroma"], dtype=float)
        return self._finish_open(sk, sa, obs, pickup_beats, t_an, ll=self._audio_ll(sk, sa))

    def open_midi(self, data, name="upload.mid", pickup_beats=0):
        """A Standard MIDI File -> open_notes on its skyline melody (midi_to_notes); source.kind "notes"."""
        notes, bpm, M = midi_to_notes(data)
        if not notes:
            raise ValueError("MIDI file has no melody notes")
        return self.open_notes(notes, bpm=bpm, name=name, M=M, pickup_beats=pickup_beats,
                               note=f"from MIDI: skyline melody of the non-drum channels, {len(notes)} notes, "
                                    f"tempo {bpm:.1f} bpm from the file, first {MIDI_MAX_S:.0f} s at most")

    def open_notes(self, notes, bpm=None, tonic=None, name="notes", M=4, pickup_beats=0, mode=None, note=""):
        if not isinstance(notes, list) or not notes:
            raise ValueError("notes must be a non-empty list of {on, off, midi}")
        if len(notes) > MAX_NOTES:
            raise ValueError(f"too many notes (max {MAX_NOTES})")
        clean = []
        for n in notes:
            try:
                on, off, m = float(n["on"]), float(n["off"]), float(n["midi"])
            except (KeyError, TypeError, ValueError):
                raise ValueError("every note needs numeric on, off (seconds) and midi")
            if not (math.isfinite(on) and math.isfinite(off) and math.isfinite(m)) or off <= on or on < 0 \
                    or off > 600 or not 0 <= m <= 127:
                raise ValueError(f"bad note {n!r}")
            clean.append({"on": on, "off": off, "midi": int(round(m))})
        if bpm is not None:
            bpm = float(bpm)
            if not 30 <= bpm <= 300:
                raise ValueError("bpm must be 30..300")
        if tonic is not None:
            tonic = int(tonic) % 12
        M = int(M) if int(M) in (3, 4) else 4
        t0 = time.perf_counter()
        sk = v1_analyze.analyze_notes(clean, bpm=bpm, tonic=tonic, name=str(name)[:80], M=M, mode=mode)
        if note:
            sk["source"] = dict(sk["source"], note=str(note))
        t_an = time.perf_counter() - t0
        K = len(sk["beat_times"]) - 1
        t = int(sk["tonic"])
        obs = NOTES_OBS_SCALE * v1_hmm.beat_obs([[n["b_on"], n["b_off"], (n["midi"] - t) % 12]
                                                 for n in sk["melody"]], K)
        return self._finish_open(sk, None, obs, pickup_beats, t_an)

    def session(self, sid):
        return self._public(self._session(sid))

    # ------------------------------------------------------------------ arrangement
    def _arrangement(self, sess, s, cycle):
        sk, harm = sess["skeleton"], sess["harmony"]
        if "tension_raw" in harm:                      # the arranger's colour / velocity rules are on the raw scale
            harm = dict(harm, tension=harm["tension_raw"])
        M = int(sk.get("M", 4))
        K = len(sk["beat_times"]) - 1
        g = (M - sess["pickup_beats"]) % M
        if g:
            bt = list(sk["beat_times"])
            d0 = bt[1] - bt[0] if len(bt) > 1 else 0.6
            sk2 = dict(sk, beat_times=[bt[0] - d0 * (g - i) for i in range(g)] + bt,
                       melody=[dict(n, b_on=n["b_on"] + g, b_off=n["b_off"] + g) for n in sk["melody"]])
            ch = harm["chords"]
            harm2 = dict(harm, chords=[ch[0]] * g + list(ch), tension=[harm["tension"][0]] * g + list(harm["tension"]))
        else:
            sk2, harm2 = sk, harm
        arr = v1_arrange.arrange(sk2, harm2, s, self.model, cycle=cycle)
        tr = int(s["transpose"])
        stems = {}
        for name in NOTE_STEMS:
            out = []
            for e in arr["stems"].get(name, []):
                a, b = float(e["b_on"]) - g, float(e["b_off"]) - g
                if b <= 1e-3:
                    continue
                a = max(0.0, a)
                b = min(float(K), b)
                if b - a < 1e-3:
                    continue
                out.append({"b_on": round(a, 6), "b_off": round(b, 6), "midi": _fold(int(e["midi"]) + tr),
                            "vel": float(e["vel"])})
            stems[name] = out
        return {"stems": stems, "style": arr.get("style", {})}

    # ------------------------------------------------------------------ source
    def _source_full(self, sess, s):
        """reshape() of the session audio for this tempo/transpose/perc/warmth (small per-session cache)."""
        sa = sess["audio"]
        if sa is None or not sess["skeleton"].get("has_audio"):
            return None
        key = (round(s["tempo"], 4), int(s["transpose"]), round(s["perc"], 4), round(s["warmth"], 4))
        with sess["src_lock"]:
            c = sess["src_cache"]
            if key in c:
                c.move_to_end(key)
                return c[key]
            y = v1_liquid.reshape(sa, {"tempo": s["tempo"], "transpose": s["transpose"], "perc": s["perc"],
                                       "warmth": s["warmth"]})
            c[key] = y
            while len(c) > 2:
                c.popitem(last=False)
            return y

    # ------------------------------------------------------------------ render
    def _check_loop(self, sess, loop):
        if loop is None or loop == {} or loop is False:
            return None
        if not isinstance(loop, dict):
            raise ValueError("loop must be {bar0, bar1}")
        try:
            b0, b1 = int(loop["bar0"]), int(loop["bar1"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("loop needs integer bar0 and bar1 (bar1 exclusive)")
        M = int(sess["skeleton"].get("M", 4))
        K = len(sess["skeleton"]["beat_times"]) - 1
        nbars = int(math.ceil(K / M))
        if not (0 <= b0 < b1 <= nbars):
            raise ValueError(f"loop bars must satisfy 0 <= bar0 < bar1 <= {nbars} (got {b0}, {b1})")
        return (b0, b1)

    def render(self, session_id, settings=None, loop=None, cycle=0):
        sess = self._session(session_id)
        s = v1_state.clamp_settings(settings)
        try:
            cycle = max(0, min(10 ** 6, int(cycle or 0)))
        except (TypeError, ValueError):
            raise ValueError("cycle must be an integer")
        lp = self._check_loop(sess, loop)
        rid = _sha(json.dumps([sess["id"], s, lp, cycle], sort_keys=True))
        with self._lock:
            hit = self._renders.get(rid)
            if hit is not None:
                self._renders.move_to_end(rid)
                return hit["meta"]
            lk = self._key_locks.setdefault(rid, threading.Lock())
        with lk:
            with self._lock:
                hit = self._renders.get(rid)
                if hit is not None:
                    self._renders.move_to_end(rid)
                    return hit["meta"]
            meta, wavs = self._compute(sess, s, lp, cycle, rid)
            nbytes = sum(len(w) for w in wavs.values())
            with self._lock:
                self.stats["renders_computed"] += 1
                self._renders[rid] = {"meta": meta, "wav": wavs, "bytes": nbytes}
                self._render_bytes += nbytes
                while self._render_bytes > self.lru_cap and len(self._renders) > 1:
                    _, old = self._renders.popitem(last=False)
                    self._render_bytes -= old["bytes"]
                    self.stats["renders_evicted"] += 1
                self._key_locks.pop(rid, None)
        return meta

    def _compute(self, sess, s, lp, cycle, rid):
        t0 = time.perf_counter()
        sk, harm = sess["skeleton"], sess["harmony"]
        M = int(sk.get("M", 4))
        K = len(sk["beat_times"]) - 1
        tempo = float(s["tempo"])
        cdr = s["voice"] == "cdr061"
        arr = self._arrangement(sess, s, cycle)
        t_arr = time.perf_counter()
        bt_abs = np.asarray(sk["beat_times"], dtype=float) / tempo
        mel_gain = melody_gain(s, bool(sk.get("has_audio")) and sess.get("audio") is not None)
        stems = {}
        if lp is None:
            end = (max(float(sk["duration"]), float(sk["beat_times"][-1])) + END_TAIL_S) / tempo
            n = int(round(end * SR))
            for name in NOTE_STEMS:
                y = v1_synth.render_stem(arr["stems"][name], list(bt_abs), v1_synth.stem_instrument(name, s), s,
                                         n_samples=n)
                if name == "melody":
                    y = y * mel_gain
                elif name == "bass":
                    y = y * BASS_GAIN
                y = v1_synth.warmth_filter(y, s["warmth"])
                stems[name] = v1_synth.reverb(y, s["space"])
            src = None if cdr else self._source_full(sess, s)
            if src is None:
                stems["source"] = np.zeros(n, np.float32)
            else:
                stems["source"] = v1_synth.reverb(_fit(src, n) * float(s["source_level"]), s["space"])
            if cdr or s["air"] <= 0 or s["air_kind"] == "none":
                stems["air"] = np.zeros(n, np.float32)
            else:
                stems["air"] = v1_synth.ambience(s["air_kind"], n, s["seed"]) * float(s["air"])
            beat_times = [round(float(x), 6) for x in bt_abs]
            B0, B1 = 0, K
            arrangement = arr["stems"]
            loop_info = None
        else:
            B0, B1 = lp[0] * M, min(lp[1] * M, K)
            bt_loop = (bt_abs[B0:B1 + 1] - bt_abs[B0])
            L = float(bt_loop[-1])
            n = int(round(L * SR))
            n_long = n + int(LOOP_TAIL_S * SR)
            arrangement = {}
            for name in NOTE_STEMS:
                evs, rel = [], []
                for e in arr["stems"][name]:
                    if e["b_off"] <= B0 + 1e-6 or e["b_on"] >= B1 - 1e-6:
                        continue
                    a, b = max(e["b_on"], float(B0)), min(e["b_off"], float(B1))
                    if b - a < 1e-3:
                        continue
                    evs.append(dict(e, b_on=a, b_off=b))
                    rel.append(dict(e, b_on=a - B0, b_off=b - B0))
                arrangement[name] = evs
                y = v1_synth.render_stem(rel, list(bt_loop), v1_synth.stem_instrument(name, s), s,
                                         n_samples=n_long, tail=1.0)
                if name == "melody":
                    y = y * mel_gain
                elif name == "bass":
                    y = y * BASS_GAIN
                y = v1_synth.warmth_filter(y, s["warmth"])
                y = v1_synth.reverb(y, s["space"])
                stems[name] = _fold_tail(y, n).astype(np.float32)
            xf = max(1, min(int(XF_S * SR), n // 4))
            fade_in = np.sin(0.5 * np.pi * (np.arange(xf) + 0.5) / xf)
            fade_out = np.cos(0.5 * np.pi * (np.arange(xf) + 0.5) / xf)
            src = None if cdr else self._source_full(sess, s)
            if src is None:
                stems["source"] = np.zeros(n, np.float32)
            else:
                i0 = int(round(bt_abs[B0] * SR))
                lvl = float(s["source_level"])
                seg = _fit(src[i0:], n + xf).astype(np.float64) * lvl
                y = seg[:n].copy()
                if i0 + n + xf <= len(src):
                    # the audio after the window flows into the loop start
                    y[:xf] = seg[:xf] * fade_in + seg[n:n + xf] * fade_out
                elif i0 >= xf:
                    # window at the end of the song: the loop end flows into the audio just before the window
                    pre = src[i0 - xf:i0].astype(np.float64) * lvl
                    y[n - xf:] = seg[n - xf:n] * fade_out + pre * fade_in
                else:
                    y[:xf] *= fade_in
                    y[n - xf:] *= fade_out
                wet = v1_synth.reverb(y, s["space"], tail=True)
                stems["source"] = _fold_tail(wet, n).astype(np.float32)
            if cdr or s["air"] <= 0 or s["air_kind"] == "none":
                stems["air"] = np.zeros(n, np.float32)
            else:
                a = v1_synth.ambience(s["air_kind"], n + 2 * xf + 1, s["seed"]).astype(np.float64)
                y = a[xf:xf + n].copy()
                y[:xf] = a[xf:2 * xf] * fade_in + a[xf + n:xf + n + xf] * fade_out
                stems["air"] = (y * float(s["air"])).astype(np.float32)
            beat_times = [round(float(x), 6) for x in bt_loop]
            loop_info = {"bar0": lp[0], "bar1": lp[1], "beat0": B0, "beat1": B1}
        raw_peak = _peak_of(stems)
        peak_gain = (10.0 ** (-1.0 / 20.0)) / raw_peak if raw_peak > 0 else 1.0      # sum peak <= -1 dBFS
        lufs_raw = v1_synth.integrated_lufs(sum(stems[k].astype(np.float64) for k in STEMS))
        loud_gain = 10.0 ** ((TARGET_LUFS - lufs_raw) / 20.0) if lufs_raw > -69.0 else 1.0
        gain = float(min(loud_gain, peak_gain)) if peak_gain > 0 else 1.0
        for k in STEMS:
            stems[k] = np.nan_to_num(_fit(stems[k], n) * gain).astype(np.float32)
        if loop_info is not None:
            mix = sum(stems[k].astype(np.float64) for k in STEMS)
            loop_info["seam"] = seam_metrics(mix)
        t_syn = time.perf_counter()
        frames = self._frames(sess, s, stems, n, beat_times, B0, B1)
        wavs = {k: wav_bytes(stems[k]) for k in STEMS}
        meta = {
            "render_id": rid, "session": sess["id"], "settings": s, "sr": SR, "duration": n / SR,
            "stems": list(STEMS), "frames_hz": FRAMES_HZ, "frames": frames, "beat_times": beat_times,
            "arrangement": {"stems": arrangement}, "loop": loop_info, "cycle": cycle,
            "pickup_beats": sess["pickup_beats"], "M": M, "gain": round(float(gain), 5),
            "mix": {"melody_gain": round(float(mel_gain), 4), "target_lufs": TARGET_LUFS,
                    "loudness_gain": round(float(loud_gain), 5), "peak_gain": round(float(peak_gain), 5)},
            "timing": {"arrange_s": round(t_arr - t0, 3), "synth_s": round(t_syn - t_arr, 3),
                       "total_s": round(time.perf_counter() - t0, 3)},
        }
        return meta, wavs

    # ------------------------------------------------------------------ frames
    def _frames(self, sess, s, stems, n, beat_times, B0, B1):
        sk, harm = sess["skeleton"], sess["harmony"]
        M = int(sk.get("M", 4))
        K = len(sk["beat_times"]) - 1
        pk = sess["pickup_beats"]
        nf = (n * FRAMES_HZ + SR - 1) // SR
        t = np.arange(nf) / FRAMES_HZ
        bt = np.asarray(beat_times, dtype=float)
        idx = np.arange(len(bt), dtype=float)
        x = B0 + np.interp(t, bt, idx)                      # clamps before the first / after the last beat
        x = np.clip(x, 0.0, K - 1e-6)
        beat = np.clip(np.floor(x).astype(int), 0, K - 1)
        phase = np.clip(x - beat, 0.0, 0.9999)
        centres = np.arange(K) + 0.5
        ten = np.interp(x, centres, np.asarray(harm["tension"], dtype=float))
        ten_raw = np.interp(x, centres, np.asarray(harm.get("tension_raw", harm["tension"]), dtype=float))
        sur = np.interp(x, centres, np.asarray(harm["surprise"], dtype=float))
        # levels: RMS over LEVEL_WIN_S around t, / the loudest stem window of this render
        half = int(LEVEL_WIN_S * SR / 2)
        ci = np.clip(np.round(t * SR).astype(int), 0, n)
        lo, hi = np.clip(ci - half, 0, n), np.clip(ci + half, 0, n)
        lev = {}
        for k in STEMS:
            cs = np.concatenate([[0.0], np.cumsum(stems[k].astype(np.float64) ** 2)])
            lev[k] = np.sqrt(np.maximum(cs[hi] - cs[lo], 0) / np.maximum(hi - lo, 1))
        ref = max(float(v.max()) if len(v) else 0.0 for v in lev.values())
        ref = ref if ref > 1e-9 else 1.0
        for k in STEMS:
            lev[k] = np.clip(lev[k] / ref, 0, 1)
        servo = np.clip(np.round(90 + 20 * (2 * ten - 1) - 3 * np.cos(2 * np.pi * phase)), 70, 110).astype(int)
        key = _ascii(sk.get("key_name", "")).replace(" major", " maj").replace(" minor", " min")
        head = ("Duet 0.6.1 " if s["voice"] == "cdr061" else "Duet 1.0  ") + key
        tail = self._settings_line(s)
        chords = harm["chords"]
        frames = []
        for i in range(nf):
            k = int(beat[i])
            c = chords[k]
            mb = k - pk
            bar_l, beat_l = (mb // M + 1, mb % M + 1)
            if mb < 0:
                bar_l, beat_l = 0, M + mb + 1
            pct = int(round(100 * ten[i]))
            nbar = int(round(6 * ten[i]))
            oled = [head[:21],
                    f"{_ascii(c['roman']):<4} {_ascii(c['name']):<4} bar {bar_l}.{beat_l}"[:21],
                    f"tension {'#' * nbar}{'.' * (6 - nbar)} {pct}%"[:21],
                    tail[:21]]
            frames.append({
                "t": round(float(t[i]), 4), "beat": k, "bar": k // M, "phase": round(float(phase[i]), 4),
                "chord": {"z": int(c["z"]), "roman": c["roman"], "name": c["name"]},
                "tension": round(float(ten[i]), 4), "tension_raw": round(float(ten_raw[i]), 4),
                "surprise": round(float(sur[i]), 4),
                "levels": {kk: round(float(lev[kk][i]), 4) for kk in STEMS},
                "servo_deg": int(servo[i]), "oled": oled,
            })
        return frames

    @staticmethod
    def _settings_line(s):
        for name in v1_state.PRISMS:
            p = v1_state.prism_settings(name)
            if all(p[k] == s[k] for k in v1_state.SETTINGS_KEYS if k != "seed"):
                return f"prism {name}"
        return f"{s['texture']} x{s['tempo']:.2f} {int(s['transpose']):+d}st"

    # ------------------------------------------------------------------ outputs
    def stem_wav(self, render_id, stem):
        if stem not in STEMS:
            raise NotFound(f"unknown stem {stem!r}")
        with self._lock:
            r = self._renders.get(str(render_id))
            if r is None:
                raise NotFound(f"unknown render {render_id!r} (evicted or never made)")
            self._renders.move_to_end(str(render_id))
            return r["wav"][stem]

    def stem_array(self, render_id, stem):
        return wav_to_array(self.stem_wav(render_id, stem))

    def ab(self, session_id, settings=None):
        s = v1_state.clamp_settings(settings)
        # Both sides are Duet playing the same melody: the v1 side without the original recording and ambience
        # (otherwise ~75 % of what is heard on "1.0" would be the input's own backing track). Each Render carries
        # the settings actually used.
        return {"cdr061": self.render(session_id, dict(s, voice="cdr061")),
                "v1": self.render(session_id, dict(s, voice="v1", source_level=0.0, air=0.0))}

    def memory(self):
        with self._lock:
            return {"render_bytes": self._render_bytes, "renders": len(self._renders),
                    "sessions": len(self._sessions), "cap": self.lru_cap}

    # ------------------------------------------------------------------ live keys
    def keys_start(self, tonic=0, voice="v1", bpm=None):
        try:
            tonic = int(tonic) % 12
        except (TypeError, ValueError):
            raise ValueError("tonic must be 0..11")
        if voice not in ("v1", "cdr061"):
            raise ValueError("voice must be 'v1' or 'cdr061'")
        if bpm is not None:
            bpm = float(bpm)
            if not 30 <= bpm <= 300:
                raise ValueError("bpm must be 30..300")
        kid = "k" + _sha(time.time_ns(), id(self), len(self._keys), threading.get_ident())
        kk = Keys(self.model, tonic, voice, bpm)
        with self._lock:
            self._keys[kid] = kk
            while len(self._keys) > KEYS_MAX:
                self._keys.popitem(last=False)
        return kid

    def keys_note(self, keys_id, midi, t):
        with self._lock:
            kk = self._keys.get(str(keys_id))
        if kk is None:
            raise NotFound(f"unknown keys session {keys_id!r}")
        try:
            midi = int(midi)
            t = float(t)
        except (TypeError, ValueError):
            raise ValueError("midi must be an integer and t a number (seconds)")
        if not 0 <= midi <= 127 or not math.isfinite(t):
            raise ValueError("midi must be 0..127 and t finite")
        t0 = time.perf_counter()
        with kk.lock:
            out = kk.note(midi, t)
        out["latency_ms"] = round(1000 * (time.perf_counter() - t0), 3)
        return out

    # ------------------------------------------------------------------ warm-up
    def warm(self):
        """First-call warm-up of librosa / numba / scipy paths (analysis of a demo + one small loop render).
        Idempotent; returns the seconds it took (0 when already warm)."""
        with self._warm_lock:
            if self.warm_state == "warm":
                return 0.0
            self.warm_state = "warming"
            t0 = time.perf_counter()
            try:
                s = self.open_demo("pop")
                self.render(s["session"], v1_state.default_settings(), loop={"bar0": 0, "bar1": 1})
                self.keys_note(self.keys_start(0, "v1"), 60, 0.0)
                self.warm_state = "warm"
            except Exception:
                self.warm_state = "failed"
                raise
            self.warm_seconds = round(time.perf_counter() - t0, 3)
            return self.warm_seconds
