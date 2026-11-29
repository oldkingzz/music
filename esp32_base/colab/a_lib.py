"""Agent A, overnight on Colab: POP909 loading, scoring and chord models (OVERNIGHT_CONTRACT.md section 6).

Runs on the VM next to an uploaded copy of host/duet_host (CODE). Paths come from the environment so the same code
can be tried on a small sample elsewhere: A_POP (POP909 folder), A_OUT (R/pop909), A_CODE, A_LOCAL (VM scratch).
"""
import json
import math
import os
import sys
import time

import numpy as np

CODE = os.environ.get("A_CODE", "/content/duet/pop909/code")
sys.path.insert(0, CODE)
from duet_host import v1_analyze, v1_hmm, verify_render as vr  # noqa: E402
from duet_host.v1_theory import MAJOR  # noqa: E402

POP = os.environ.get("A_POP", "/content/duet/pop909/repo/POP909")
R = "/content/drive/MyDrive/duet_colab_run"
OUT = os.environ.get("A_OUT", R + "/pop909")
LOCAL = os.environ.get("A_LOCAL", "/content/duet/pop909")
FAIR_SCORE_NOTE = ("the project's own 'fair score' 0.618 (V1_MORNING_REPORT: consonance of the chosen harmony with the "
                   "melody on the original bench, NOT agreement with annotated chords) - a different measure from the "
                   "agreement numbers here")
QUALS = ("maj", "min")
DIA_Q = {0: "maj", 1: "min", 2: "min", 3: "maj", 4: "maj", 5: "min", 6: "dim"}
TONES = {"maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6)}


class Skip(Exception):
    pass


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ loading
def read_keys(path):
    out = []
    if os.path.isfile(path):
        for line in open(path).read().split("\n"):
            p = line.split()
            if len(p) >= 3:
                out.append((float(p[0]), float(p[1]), p[2]))
    return out


def key_tonic(label):
    """'E:min' -> (relative-major tonic 7, 'min', own root 4); None for unknown."""
    pc, q = vr.label_root_quality(label)
    if pc is None:
        return None
    return ((pc + 3) % 12 if q == "min" else pc), q, pc


def load_song(sid, pop=None):
    pop = pop or POP
    sid = f"{int(sid):03d}"
    d = os.path.join(pop, sid)
    tr = vr.midi_tracks(os.path.join(d, f"{sid}.mid"))
    mel = tr.get("MELODY", {}).get("notes", [])
    if len(mel) < 8:
        raise Skip("no MELODY track")
    beats, down = vr.read_beats(os.path.join(d, "beat_midi.txt"))
    if len(beats) < 16:
        raise Skip("beat file too short")
    di = [i for i, x in enumerate(down) if x]
    gaps = np.diff(di)
    if len(gaps) < 4 or np.mean(gaps == 4) < 0.9:
        raise Skip(f"not 4/4 (bar lengths {sorted(set(gaps.tolist()))[:5]} beats): the arranger assumes 4/4")
    per = float(np.median(np.diff(beats)))
    bt = list(beats) + [beats[-1] + per]
    d0 = di[0]
    pos = [(k - d0) % 4 for k in range(len(bt) - 1)]
    chords = vr.read_chords(os.path.join(d, "chord_midi.txt"))
    ann = []
    j = 0
    for k in range(len(bt) - 1):
        tm = 0.5 * (bt[k] + bt[k + 1])
        while j < len(chords) and chords[j][1] <= tm:
            j += 1
        lab = chords[j][2] if j < len(chords) and chords[j][0] <= tm else None
        ann.append(vr.label_root_quality(lab))
    keys = read_keys(os.path.join(d, "key_audio.txt"))
    tempos = tr.get("_tempo_bpm") or []
    return {"sid": sid, "mel": mel, "bt": bt, "pos": pos, "ann": ann, "keys": keys, "tempos": tempos,
            "piano": tr.get("PIANO", {}).get("notes", []), "first_down": d0}


def key_at(song, t):
    for a, b, lab in song["keys"]:
        if a <= t < b:
            return lab
    return song["keys"][0][2] if song["keys"] else None


def main_key(song):
    if not song["keys"]:
        return None
    return max(song["keys"], key=lambda x: x[1] - x[0])[2]


# ------------------------------------------------------------------------------------------------ features
def melody_beats(song):
    """Skyline melody with b_on / b_off on the song's grid (v1_analyze helpers)."""
    return v1_analyze._finish_melody(v1_analyze._skyline(song["mel"]), song["bt"])


def obs_rel(song, tonic, melody=None):
    melody = melody if melody is not None else melody_beats(song)
    K = len(song["bt"]) - 1
    return v1_hmm.beat_obs([[n["b_on"], n["b_off"], (n["midi"] - tonic) % 12] for n in melody], K)


def onset_rel(song, tonic, melody=None):
    melody = melody if melody is not None else melody_beats(song)
    K = len(song["bt"]) - 1
    x = np.zeros((K, 12))
    for n in melody:
        k = int(n["b_on"])
        if 0 <= k < K:
            x[k, (n["midi"] - tonic) % 12] += 1.0
    return x


def our_key(song):
    sk = v1_analyze.analyze_notes(song["mel"], name=song["sid"], M=4)
    return int(sk["tonic"]), sk["key_name"]


# ------------------------------------------------------------------------------------------------ metrics
def bar_reduce(ann, pos):
    """One chord per bar: the (root, quality) covering most beats of the bar, given to all its beats."""
    out = list(ann)
    k = 0
    K = len(ann)
    while k < K:
        e = k + 1
        while e < K and pos[e] != 0:
            e += 1
        cnt = {}
        for i in range(k, e):
            if ann[i][0] is not None:
                cnt[ann[i]] = cnt.get(ann[i], 0) + 1
        best = max(cnt, key=cnt.get) if cnt else (None, None)
        for i in range(k, e):
            out[i] = best
        k = e
    return out


def clash_share(melody, pred, K):
    """Share of melody time on a pitch class a semitone from a chord tone of the beat's chord (and not itself one)."""
    tot = cl = 0.0
    for n in melody:
        a, b = n["b_on"], n["b_off"]
        for k in range(max(0, int(a)), min(K, int(math.ceil(b)))):
            ov = min(b, k + 1) - max(a, k)
            if ov <= 0:
                continue
            root, q = pred[k]
            tot += ov
            if root is None or q not in TONES:
                continue
            tones = {(root + t) % 12 for t in TONES[q]}
            pc = n["midi"] % 12
            if pc not in tones and ((pc + 1) % 12 in tones or (pc - 1) % 12 in tones):
                cl += ov
    return cl / tot if tot else None


def score(pred, ann):
    """pred / ann: per-beat (root, quality). Returns counts so songs can be pooled."""
    n_r = s_r = n_q = s_q = 0
    for p, a in zip(pred, ann):
        if a[0] is None:
            continue
        n_r += 1
        s_r += p[0] == a[0]
        if a[1] in ("maj", "min", "dim"):
            n_q += 1
            s_q += p[0] == a[0] and p[1] == a[1]
    return {"n_root": n_r, "same_root": s_r, "n_rq": n_q, "same_rq": s_q}


def pool(rows, key):
    n_r = sum(r[key]["n_root"] for r in rows)
    n_q = sum(r[key]["n_rq"] for r in rows)
    return {"beats": n_r, "same_root": round(sum(r[key]["same_root"] for r in rows) / n_r, 4) if n_r else None,
            "same_root_and_quality": round(sum(r[key]["same_rq"] for r in rows) / n_q, 4) if n_q else None,
            "songs": len(rows),
            "song_mean_same_root": round(float(np.mean([r[key]["same_root"] / r[key]["n_root"]
                                                        for r in rows if r[key]["n_root"]])), 4) if rows else None}


# ------------------------------------------------------------------------------------------------ models
def hmm7_predict(song, model, tonic, melody=None):
    obs = obs_rel(song, tonic, melody)
    z, _ = v1_hmm.chords_from_obs(obs, 4, pos=song["pos"], model=model)
    return [((tonic + MAJOR[int(v)]) % 12, DIA_Q[int(v)]) for v in z], [int(v) for v in z]


def ann_z7(ann_rel):
    """(root relative to the tonic, quality) -> diatonic index or -1."""
    r, q = ann_rel
    if r is None:
        return -1
    for i in range(7):
        if MAJOR[i] == r and (DIA_Q[i] == q or (i == 6 and q == "min")):
            return i
    return -1


def to_bench_song(song, tonic):
    """The bench's training shape (v1_hmm.fit_tables): beats [{pos, z}] and sop [[on, off, midi]] in beats."""
    mel = melody_beats(song)
    beats = []
    for k, a in enumerate(song["ann"]):
        rel = ((a[0] - tonic) % 12, a[1]) if a[0] is not None else (None, None)
        beats.append({"pos": song["pos"][k], "z": ann_z7(rel)})
    return {"tonic": tonic, "M": 4, "beats": beats, "sop": [[n["b_on"], n["b_off"], n["midi"]] for n in mel]}


def state24(rel):
    r, q = rel
    if r is None or q not in ("maj", "min", "dim"):
        return -1
    return r * 2 + (0 if q == "maj" else 1)                 # dim folded into minor of the same root


def unstate24(s, tonic):
    return ((tonic + s // 2) % 12, "maj" if s % 2 == 0 else "min")


class HMM24:
    """24-chord HMM (12 roots x major / minor, relative to the tonic), per-beat transitions by bar position, melody
    emission like v1_hmm (lam, noise), trained by counting on the training songs; Viterbi decode (offline)."""
    S = 24

    def __init__(self, kappa=0.5, lam=1.5, noise=0.1):
        self.kappa, self.lam, self.noise = kappa, lam, noise

    def fit(self, songs_rel):
        S = self.S
        A = np.zeros((4, S, S))
        B = np.zeros((S, 12))
        pi = np.zeros(S)
        for s in songs_rel:
            z, obs, pos = s["z24"], s["obs"], s["pos"]
            first = True
            for k in range(len(z)):
                if z[k] < 0:
                    continue
                B[z[k]] += obs[k]
                if first:
                    pi[z[k]] += 1
                    first = False
                if k and z[k - 1] >= 0:
                    A[pos[k] % 4, z[k - 1], z[k]] += 1
        self.A = (A + self.kappa) / (A + self.kappa).sum(-1, keepdims=True)
        self.Bc = (B + 1.0) / (B + 1.0).sum(-1, keepdims=True)
        self.pi = (pi + 1) / (pi + 1).sum()
        self.logB = np.log((1 - self.noise) * self.Bc + self.noise / 12)
        return self

    def emission(self, obs):
        ll = self.lam * (obs @ self.logB.T)
        ll[obs.sum(1) <= 0] = 0.0
        return ll

    def viterbi(self, ll, pos):
        K, S = ll.shape
        logA = np.log(self.A)
        d = np.log(self.pi) + ll[0]
        bp = np.zeros((K, S), dtype=int)
        for k in range(1, K):
            sc = d[:, None] + logA[pos[k] % 4]
            bp[k] = sc.argmax(0)
            d = sc.max(0) + ll[k]
        z = np.zeros(K, dtype=int)
        z[-1] = int(d.argmax())
        for k in range(K - 1, 0, -1):
            z[k - 1] = bp[k, z[k]]
        return z

    def to_json(self):
        return {"A": self.A.tolist(), "Bc": self.Bc.tolist(), "pi": self.pi.tolist(), "kappa": self.kappa,
                "lam": self.lam, "noise": self.noise, "states": "12 roots relative to the tonic x (maj, min)"}


def features(song, tonic, melody=None):
    """Per-beat input of the sequence model: melody pc time (12), onsets (12), bar position (4), has-melody (1)."""
    melody = melody if melody is not None else melody_beats(song)
    o = obs_rel(song, tonic, melody)
    on = onset_rel(song, tonic, melody)
    K = o.shape[0]
    p = np.zeros((K, 4))
    p[np.arange(K), np.asarray(song["pos"]) % 4] = 1
    has = (o.sum(1, keepdims=True) > 0).astype(float)
    on = np.minimum(on, 2.0) / 2.0
    o = np.minimum(o, 1.0)
    return np.concatenate([o, on, p, has], axis=1).astype(np.float32)
