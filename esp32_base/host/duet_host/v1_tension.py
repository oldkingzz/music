"""Per-beat harmonic tension and surprise for Duet 1.0.

Input per beat k: the pitch-class distribution d_k (12 values summing to 1, relative to the tonic), made from the
skeleton's chroma row and the melody time in that beat (half each when both exist; whichever exists otherwise);
the chord path z_k and the posterior belief_k (7) from v1_hmm.chords_from_obs; the model's transition tables.

Terms, each in 0..1:
  stability   = 0.5 * sum_pc d_k[pc] * W[pc]  +  0.5 * sum_z belief_k[z] * WZ[z]
                W  = instability of a scale degree: 1 (tonic) 0, 5 (sol) 0.1, 3 (mi) 0.2, 6 (la) 0.4, 2 (re) 0.45,
                     4 (fa) 0.6, 7 (ti) 0.7, any non-scale pitch class 1.0.
                WZ = instability of the chord's function: I 0, vi 0.3, IV 0.35, iii 0.4, ii 0.5, V 0.7, vii° 0.9.
  tritone     = min(1, 4 * sum_{p<6} d_k[p] * d_k[p+6])     (4 = the maximum, two pcs of 0.5 a tritone apart)
  leading     = min(1, 2 * d_k[11] + d_k[5] * d_k[11] * 4)  (leading tone, more when fa sounds with it)
  transition  = -log P(z_k | z_{k-1}) / -log min_j P(j | z_{k-1})   (row of A at beat k's bar position;
                beat 0 uses pi). 0 = the most expected kind of move from there, 1 = the least expected.

  tension_k  = clip(0.45 stability + 0.15 tritone + 0.20 leading + 0.20 transition, 0, 1)
  surprise_k = 0.5 * || belief_k - pred_k ||_1,  pred_k = belief_{k-1} @ A[tkey(pos_k)]  (pred_0 = pi):
               how far the evidence moved the chord belief away from what the model expected (total variation, 0..1).

A dominant (V, vii°) beat carries ti / fa and an unstable function, so it scores higher than the tonic it resolves to.
"""
import numpy as np

from .v1_hmm import S, tkey

W_PC = np.ones(12)
for _pc, _w in {0: 0.0, 7: 0.1, 4: 0.2, 9: 0.4, 2: 0.45, 5: 0.6, 11: 0.7}.items():
    W_PC[_pc] = _w
W_Z = np.array([0.0, 0.5, 0.4, 0.35, 0.7, 0.3, 0.9])
COEF = dict(stability=0.45, tritone=0.15, leading=0.20, transition=0.20)


def _melody_obs(skeleton, K):
    obs = np.zeros((K, 12))
    t = int(skeleton.get('tonic', 0))
    for n in skeleton.get('melody') or []:
        on, off = float(n['b_on']), float(n['b_off'])
        pc = (int(n['midi']) - t) % 12
        for k in range(max(int(on), 0), min(int(np.ceil(off)), K)):
            ov = min(off, k + 1) - max(on, k)
            if ov > 0:
                obs[k, pc] += ov
    return obs


def _norm_rows(x):
    s = x.sum(1, keepdims=True)
    return np.divide(x, s, out=np.zeros_like(x), where=s > 0)


def beat_distribution(skeleton, K):
    """K x 12 pc distribution per beat (relative to the tonic) from chroma and melody."""
    ch = skeleton.get('chroma')
    ch = np.zeros((0, 12)) if ch is None else np.asarray(ch, dtype=float).reshape(-1, 12)
    c = np.zeros((K, 12))
    c[:min(K, len(ch))] = ch[:K]
    c = _norm_rows(np.clip(c, 0, None))
    m = _norm_rows(_melody_obs(skeleton, K))
    hc, hm = c.sum(1) > 0, m.sum(1) > 0
    wc = np.where(hc & hm, 0.5, np.where(hc, 1.0, 0.0))[:, None]
    wm = np.where(hc & hm, 0.5, np.where(hm, 1.0, 0.0))[:, None]
    return wc * c + wm * m


def tension_curve(skeleton, z, belief, model):
    """(tension[K], surprise[K], terms[K]) with terms[k] = {'stability','tritone','leading','transition'}."""
    z = [int(v) for v in z]
    K = len(z)
    belief = np.asarray(belief, dtype=float).reshape(K, S) if K else np.zeros((0, S))
    M = int(skeleton.get('M', 4))
    d = beat_distribution(skeleton, K)
    pos = [] if skeleton.get("pos") is None else list(skeleton["pos"])     # bar position per beat if the skeleton has one, else k % M
    tension, surprise, terms = [], [], []
    for k in range(K):
        dk = d[k]
        stab = 0.5 * float(dk @ W_PC) + 0.5 * float(belief[k] @ W_Z)
        tri = min(1.0, 4.0 * float(sum(dk[p] * dk[p + 6] for p in range(6))))
        lead = min(1.0, 2.0 * dk[11] + 4.0 * dk[5] * dk[11])
        if k == 0:
            row = model.pi
            pred = model.pi
        else:
            Tk = model.A[tkey(pos[k] if k < len(pos) else k % M, M)]
            row = Tk[z[k - 1]]
            pred = belief[k - 1] @ Tk
        worst = -np.log(row.min())
        trans = float(-np.log(row[z[k]]) / worst) if worst > 0 else 0.0
        t = (COEF['stability'] * stab + COEF['tritone'] * tri + COEF['leading'] * lead
             + COEF['transition'] * trans)
        tension.append(float(np.clip(t, 0.0, 1.0)))
        surprise.append(float(np.clip(0.5 * np.abs(belief[k] - pred).sum(), 0.0, 1.0)))
        terms.append({'stability': float(stab), 'tritone': float(tri), 'leading': float(lead),
                      'transition': float(trans)})
    return tension, surprise, terms
