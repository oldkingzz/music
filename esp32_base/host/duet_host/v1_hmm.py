"""Chord model of Duet 1.0: an HMM over the 7 diatonic chords, one hidden chord per beat.

Clean port of duet_v0/futures/v3_nolatency/systems/m1_filter_v5lo.py (bench3 "m1_filter_v5lo"), with its
parameters fixed to that file's values and no environment-variable reading. Only the branches that file runs
with those values are kept (first-order transitions, no look-ahead, no robust mode, full history).

Model (tables in v1_data/hmm_tables.json, made by tools/v1_train_hmm.py from bach, folk and pop909 only):
  pi[z]          P(chord of the first labelled beat)
  A[t, z', z]    P(z_k = z | z_{k-1} = z'), t = tkey(bar position of beat k, M): 0..3 for 4/4, 4 (downbeat) or
                 5 (other beats) for 3/4. Chords change mostly on beat 1, so the tables differ by position.
  Bc[z, pc]      P(pitch class pc sounds | chord z), from melody time per beat (pc relative to the tonic).
  logB           log((1 - noise) Bc + noise/12): the heard pitch is wrong 10 % of the time.
Evidence of one beat with pc-duration vector v (beats): ll[z] = lam * (logB @ v)[z].

Uses:
  Filter       causal per-note alto chooser (live keys). Same decisions as the original given the same tables.
  chords_from_obs  offline chord per beat from a K x 12 observation matrix: forward-backward posterior and
               Viterbi path (audio path).
  transition_logp  log P(z | z_prev) at a bar position.
"""
import json
import os

import numpy as np

from .v1_theory import ALTO, ALTO_MID, CONSONANT, CT, MAJOR

S = 7
CTM = np.zeros((S, 12))
for _z in range(S):
    for _p in CT[_z]:
        CTM[_z, _p] = 1.0

# Values of m1_filter_v5lo.P that the kept code paths use (order2=0, robust=0, look=0, below=1, cur_w=1, H=-1).
P = dict(noise=0.1, bal=1, lam=1.5, kappa=0.5, w_step=0.01, w_big=0.4, w_par=0.6, w_mid=0.004, w_oct=0.3,
         w_unis=1.0, cur_w=1.0)

TABLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v1_data', 'hmm_tables.json')


def tkey(pos, M):
    """Transition-table index for a beat at bar position `pos` in metre M."""
    return int(pos) % 4 if M == 4 else (4 if int(pos) % M == 0 else 5)


def beat_obs(sop, K):
    """K x 12: how long (in beats) each pc of sop = [[on, off, pc_or_midi], ...] (times in beats) sounded per beat."""
    obs = np.zeros((K, 12))
    for on, off, m in sop:
        k0, k1 = int(on), int(np.ceil(off))
        for k in range(max(k0, 0), min(k1, K)):
            ov = min(off, k + 1) - max(on, k)
            if ov > 0:
                obs[k, m % 12] += ov
    return obs


def fit_tables(train):
    """Count tables from labelled songs, exactly as m1_filter_v5lo.Model.__init__ (first-order part).

    train: ordered {set_name: [song]}, song = {'tonic', 'M', 'beats': [{'pos', 'z'}], 'sop': [[on, off, midi]]}.
    Returns dict of numpy arrays A (6,7,7), Bc (7,12), pi (7,), stat (7,), plus nmax and set weights.
    """
    kap = P['kappa']
    A = np.zeros((6, S, S))
    B = np.zeros((S, 12))
    pi = np.zeros(S)
    nmax = max(len(v) for v in train.values())
    weights = {}
    for name, songs in train.items():
        wd = (nmax / len(songs)) ** P['bal']
        weights[name] = wd
        for s in songs:
            t, M = s['tonic'], s['M']
            z = [b['z'] for b in s['beats']]
            K = len(z)
            rel = [[on, off, (m - t) % 12] for on, off, m in s['sop']]
            obs = beat_obs(rel, K)
            first = True
            for k in range(K):
                if z[k] < 0:
                    continue
                B[z[k]] += wd * obs[k]
                if first:
                    pi[z[k]] += wd
                    first = False
                if k >= 1 and z[k - 1] >= 0:
                    A[tkey(s['beats'][k]['pos'], M), z[k - 1], z[k]] += wd
    An = (A + kap) / (A + kap).sum(-1, keepdims=True)
    Bc = (B + 1.0) / (B + 1.0).sum(-1, keepdims=True)
    pin = (pi + 1) / (pi + 1).sum()
    tot = sum(An[:, i, :].sum(0) for i in range(S))
    stat = tot / tot.sum()
    return {'A': An, 'Bc': Bc, 'pi': pin, 'stat': stat, 'nmax': nmax, 'set_weights': weights}


class Model:
    """Probability tables. Build with load_model() or Model.from_tables(dict of arrays)."""

    def __init__(self, A, Bc, pi, stat=None, provenance=None):
        self.A = np.asarray(A, dtype=float)
        self.Bc = np.asarray(Bc, dtype=float)
        self.pi = np.asarray(pi, dtype=float)
        if stat is None:
            tot = sum(self.A[:, i, :].sum(0) for i in range(S))
            stat = tot / tot.sum()
        self.stat = np.asarray(stat, dtype=float)
        self.logB = np.log((1 - P['noise']) * self.Bc + P['noise'] / 12)
        self.logA = np.log(self.A)
        self.logpi = np.log(self.pi)
        self.provenance = provenance or {}

    @classmethod
    def from_tables(cls, d):
        return cls(d['A'], d['Bc'], d['pi'], d.get('stat'), d.get('provenance'))


_MODEL = None


def load_model(path=None):
    """Read the trained tables (default host/duet_host/v1_data/hmm_tables.json). Cached for the default path."""
    global _MODEL
    if path is None and _MODEL is not None:
        return _MODEL
    with open(path or TABLES) as fh:
        d = json.load(fh)
    m = Model.from_tables(d)
    if path is None:
        _MODEL = m
    return m


def transition_logp(model, k_pos, M, z_prev, z):
    """log P(z_k = z | z_{k-1} = z_prev) for a beat at bar position k_pos; z_prev None = first beat (log pi)."""
    if z_prev is None or z_prev < 0:
        return float(model.logpi[int(z)])
    return float(model.logA[tkey(k_pos, M), int(z_prev), int(z)])


def obs_loglik(model, obs):
    """K x 7 evidence: lam * logB @ obs[k]; an empty beat (row sum 0) gives 0 (no evidence), as _beat_ll."""
    obs = np.asarray(obs, dtype=float)
    ll = P['lam'] * (obs @ model.logB.T)
    ll[obs.sum(1) <= 0] = 0.0
    return ll


# Audio emission (used by the engine for audio input instead of obs_loglik on scaled chroma; measured by the quality
# pass 2026-11-24, see tests/test_v1_quality.py). The B table was trained on MELODY time, so on full-mix chroma it
# mostly says "which melody notes fit"; a chord-template emission reads the accompaniment better:
#   c'      = chroma with overtone leakage removed: c'[p] = max(0, c[p] - LEAK5 * c[p - 7]) (the 3rd harmonic of p - 7
#             lands on p), rows renormalised to sum 1;
#   ll[z]   = AUDIO_SCALE * sum_p c'[p] log q_z[p],  q_z = (1 - AUDIO_EPS) * triad_z / 3 + AUDIO_EPS / 12
#           + BASS_W * min(1, ratio_k / BASS_R0) * log(0.05 + bass_k[root_z])
#   (bass_k = bass-register chroma of the beat, ratio_k = share of the beat's CQT power in C1..B3).
# Per-beat accuracy against the intended chords (bach / pop / jazz demos; hummed tune and dense mix of
# test_v1_quality): plain chroma x 10 0.70 / 0.79 / 0.60; 0.28 / 1.00 -> this emission 0.88 / 1.00 / 0.69; 0.88 / 1.00.
# The plateau is wide (scale 8..12, eps 0.1..0.15, leak 0.15..0.25, bass weight 2..3 all within 0.02 of it).
AUDIO_SCALE, AUDIO_EPS, LEAK5, BASS_W, BASS_R0 = 10.0, 0.15, 0.2, 2.0, 0.15
BASS_F5, BASS_F3 = 0.0, 0.0       # credit of a fifth / third in the bass (inversions); see _bass_matrix
_TRIAD = np.zeros((S, 12))
_ROOT = np.zeros((S, 12))
for _z in range(S):
    for _i in (0, 2, 4):
        _TRIAD[_z, MAJOR[(_z + _i) % 7]] = 1.0
    _ROOT[_z, MAJOR[_z]] = 1.0


def _bass_matrix():
    m = _ROOT.copy()
    for z in range(S):
        m[z, MAJOR[(z + 4) % 7]] += BASS_F5
        m[z, MAJOR[(z + 2) % 7]] += BASS_F3
    return m


def leak_corrected(chroma):
    """Chroma rows (K x 12) with the 3rd-harmonic leakage (fifth above) removed, renormalised (zero rows stay 0)."""
    c = np.clip(np.asarray(chroma, dtype=float).reshape(-1, 12), 0, None)
    out = np.clip(c - LEAK5 * np.roll(c, 7, axis=1), 0, None)
    s = out.sum(1, keepdims=True)
    return np.divide(out, s, out=np.zeros_like(out), where=s > 0)


def audio_loglik(chroma, bass=None, bass_ratio=None):
    """K x 7 evidence of per-beat audio chroma (relative to the tonic) for the 7 chords, see the comment above.
    bass (K x 12 relative) and bass_ratio (K) are optional; an all-zero chroma row gives 0 (no evidence)."""
    c = np.asarray(chroma, dtype=float).reshape(-1, 12)
    q = np.log((1.0 - AUDIO_EPS) * _TRIAD / 3.0 + AUDIO_EPS / 12.0)
    ll = AUDIO_SCALE * (leak_corrected(c) @ q.T)
    if bass is not None and bass_ratio is not None:
        b = np.asarray(bass, dtype=float).reshape(-1, 12)[:len(c)]
        r = np.asarray(bass_ratio, dtype=float).reshape(-1)[:len(c)]
        if len(b) == len(c) and len(r) == len(c):
            w = BASS_W * np.clip(r / BASS_R0, 0.0, 1.0)
            w[b.sum(1) <= 0] = 0.0
            ll = ll + w[:, None] * np.log(0.05 + b @ _bass_matrix().T)
    ll[c.sum(1) <= 0] = 0.0
    return ll


def chords_from_obs(obs, M, pos=None, model=None):
    """Offline chord per beat. obs: K x 12 pc weights relative to the tonic (e.g. per-beat chroma or melody time).

    Returns (z[K] int array = Viterbi path, belief[K, 7] = forward-backward posterior).
    pos[k] = bar position of beat k (default k % M). Beat 0 uses pi; beat k >= 1 uses A[tkey(pos[k], M)].
    """
    model = model or load_model()
    obs = np.asarray(obs, dtype=float).reshape(-1, 12)
    return chords_from_ll(obs_loglik(model, obs), M, pos, model)


def chords_from_ll(ll, M, pos=None, model=None):
    """chords_from_obs with a given K x 7 log-evidence matrix (e.g. audio_loglik)."""
    model = model or load_model()
    ll = np.asarray(ll, dtype=float).reshape(-1, S)
    K = ll.shape[0]
    if K == 0:
        return np.zeros(0, dtype=int), np.zeros((0, S))
    if pos is None:
        pos = [k % M for k in range(K)]
    E = np.exp(ll - ll.max(1, keepdims=True))
    T = [None] + [model.A[tkey(pos[k], M)] for k in range(1, K)]
    # forward (scaled)
    al = np.zeros((K, S))
    a = model.pi * E[0]
    al[0] = a / a.sum()
    for k in range(1, K):
        a = (al[k - 1] @ T[k]) * E[k]
        al[k] = a / a.sum()
    # backward (scaled)
    be = np.ones((K, S))
    for k in range(K - 2, -1, -1):
        b = T[k + 1] @ (E[k + 1] * be[k + 1])
        be[k] = b / b.sum()
    post = al * be
    post /= post.sum(1, keepdims=True)
    # Viterbi
    d = model.logpi + ll[0]
    bp = np.zeros((K, S), dtype=int)
    for k in range(1, K):
        sc = d[:, None] + np.log(T[k])
        bp[k] = sc.argmax(0)
        d = sc.max(0) + ll[k]
    z = np.zeros(K, dtype=int)
    z[-1] = int(d.argmax())
    for k in range(K - 1, 0, -1):
        z[k - 1] = bp[k, z[k]]
    return z, post


class Filter:
    """Causal chord-belief filter + alto-note chooser (m1_filter_v5lo.Filter with H = -1, order2 = 0).

    start(meta): meta = {'tonic', 'M', 'pos' (bar position per beat, optional), 'K' (optional)}.
    step(i, onset, midi, prev_dur) -> MIDI of the harmony note (or -1): onset in beats, prev_dur = duration in
    beats of the previous note (None for the first note). Returns the note that maximises P(chord tone) under the
    current belief while consonant with `midi` and below it, minus voice-leading costs.
    """

    def __init__(self, model=None):
        self.m = model or load_model()

    def start(self, meta):
        self.t, self.M = int(meta['tonic']), int(meta.get('M', 4))
        self.pos = list(meta.get('pos') or [])
        self.K = int(meta.get('K', len(self.pos)))
        self.notes = []            # [onset, offset or None, relpc]
        self.ev = []
        self.alpha = None          # filtered posterior after the last finished beat
        self.done = 0
        self.prev = None
        self.prev_m = None
        self.last_belief = None

    def _beat_ll(self, k, cur_end=None):
        v = np.zeros(12)
        for on, off, pc in reversed(self.notes):
            e = off if off is not None else (k + 1 if cur_end is None else cur_end)
            if e <= k:
                break
            ov = min(e, k + 1) - max(on, k)
            if ov > 0:
                v[pc] += ov
        if v.sum() <= 0:
            return np.zeros(S)
        return P['lam'] * (self.m.logB @ v)

    def _pos(self, k):
        return self.pos[k] if k < len(self.pos) else k % self.M

    def _advance(self, alpha, k, ll):
        if alpha is None:
            pr = self.m.pi.copy()
        else:
            pr = alpha @ self.m.A[tkey(self._pos(k), self.M)]
        w = pr * np.exp(ll - ll.max())
        return w / w.sum()

    def _finish_beats(self, upto):
        while self.done < upto:
            k = self.done
            ll = self._beat_ll(k)
            self.ev.append(ll)
            self.alpha = self._advance(self.alpha, k, ll)
            self.done += 1

    def belief(self, k):
        """Posterior over the chord of beat k given all notes so far (the current one included)."""
        ll = self._beat_ll(k) * P['cur_w']
        return self._advance(self.alpha, k, ll)

    def step(self, i, onset, midi, prev_dur):
        if self.notes and prev_dur is not None:
            self.notes[-1][1] = self.notes[-1][0] + prev_dur
        k = int(onset)
        self._finish_beats(k)
        self.notes.append([onset, None, (midi - self.t) % 12])
        b = self.belief(k)
        self.last_belief = b
        pfit = b @ CTM
        ref = self.prev if self.prev is not None else ALTO_MID
        hi = min(ALTO[1], midi - 1)
        best, bs = -1, -1e9
        for h in range(ALTO[0], hi + 1):
            iv = abs(midi - h) % 12
            if iv not in CONSONANT:
                continue
            s = pfit[(h - self.t) % 12]
            if iv == 0:
                s -= P['w_oct'] if h != midi else P['w_unis']
            d = abs(h - ref) if self.prev is not None else 0
            s -= P['w_step'] * d + P['w_big'] * (d > 7) + P['w_mid'] * abs(h - ALTO_MID)
            if self.prev is not None and self.prev_m is not None:
                dm, dh = midi - self.prev_m, h - self.prev
                i0 = abs(self.prev_m - self.prev) % 12
                if dm != 0 and dh != 0 and (dm > 0) == (dh > 0) and iv in (0, 7) and i0 == iv:
                    s -= P['w_par']
            if s > bs:
                best, bs = h, s
        if best >= 0:
            self.prev = best
        self.prev_m = midi
        return best
