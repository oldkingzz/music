"""Musical quality checks of Duet 1.0 (quality pass, 2026-11-24). Plain unittest, everything in memory, no sound.

    cd host && $PY tests/test_v1_quality.py

1. Clash: per beat, the pitch classes the arrangement sounds (harmony + chords + bass, overlap x velocity) vs the
   notes the demo recording REALLY plays in that beat (truth from v1_demos parts; test-side only). U = share of
   arrangement weight on pitch classes the recording does not play (< 15 % of the beat's strongest), C = the part of
   U that is a semitone or tritone from a strongly sounding (>= 40 %) pitch class. BEFORE = the previous pipeline
   rebuilt here (plain chroma x OBS_SCALE decoding, arrangement without evidence gating); AFTER = the engine.
   Measured: U bach 0.13 -> 0.04, pop 0.11 -> 0.00, jazz 0.07 -> 0.04; chord accuracy 0.70/0.79/0.60 -> 0.88/1.00/0.69.
2/3. Balance per demo x prism: integrated loudness (v1_synth.integrated_lufs), peak, low-end share, melody share,
   rain under the music, cdr061 vs v1 level match.
5. Hard synthetic inputs made here (hummed tune with vibrato/portamento/breath; dense mix with a loud backing, bass,
   drums), a silent input and a 3-second input: open -> render without crashing, melody not empty.
"""
import io
import sys
import unittest
import wave
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))
sys.path.insert(0, str(HOST / "tests"))

import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

from duet_host import v1_demos, v1_engine, v1_state, v1_synth  # noqa: E402
import test_v1_engine as te  # noqa: E402

SR = 22050
STEMS = v1_engine.STEMS
PRISMS = ["default", "morning", "focus", "rainy", "night"]
ARR = ["harmony", "chords", "bass"]


def settings(p):
    return v1_state.default_settings() if p == "default" else v1_state.prism_settings(p)


def truth_rows(name, sk):
    d = v1_demos.demo_parts(name)
    spb = 60.0 / d["bpm"]
    bt = np.asarray(sk["beat_times"])
    K = len(bt) - 1
    R = np.zeros((K, 12))
    for part in d["parts"].values():
        for on, du, m in part:
            a, b = on * spb, (on + du) * spb
            for k in range(K):
                ov = min(b, bt[k + 1]) - max(a, bt[k])
                if ov > 0:
                    R[k, (m - sk["tonic"]) % 12] += ov
    return R


def arr_rows(arr, K, tonic):
    W = np.zeros((K, 12))
    for st in ARR:
        for e in arr["stems"][st]:
            a, b = e["b_on"], e["b_off"]
            for k in range(int(a), min(K, int(np.ceil(b)))):
                ov = min(b, k + 1) - max(a, k)
                if ov > 0:
                    W[k, (e["midi"] - tonic) % 12] += ov * e["vel"]
    return W


def clash(W, R, weak=0.15, strong=0.4):
    tot = W.sum()
    if tot <= 0:
        return 0.0, 0.0
    mx = R.max(1, keepdims=True)
    mx[mx <= 0] = 1
    S = R / mx
    unsup = (S < weak) & (R.sum(1) > 0)[:, None]
    st = S >= strong
    cl = unsup & (np.roll(st, 1, 1) | np.roll(st, -1, 1) | np.roll(st, 6, 1))
    return float((W * unsup).sum() / tot), float((W * cl).sum() / tot)


def wav_of(y):
    pcm = np.round(np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm)
    return bio.getvalue()


def _hz(m): return 440.0 * 2 ** ((np.asarray(m, float) - 69) / 12)

# ---- (a) hummed tune: A major, 104 bpm, 8 bars, chords one per bar (z per bar, relative major degrees)
HUM_TONIC, HUM_BPM = 9, 104.0
HUM_CHORDS = [0, 5, 3, 4, 0, 3, 4, 0]           # I vi IV V I IV V I
HUM_MEL = [  # (dur beats, midi or None)
    [(1, 69), (1, 73), (1, 76), (1, 73)],
    [(1.5, 78), (.5, 76), (1, 73), (1, None)],
    [(1, 74), (1, 78), (1, 81), (1, 78)],
    [(2, 76), (1, 71), (1, 68)],
    [(1, 69), (.5, 71), (.5, 73), (1, 76), (1, 81)],
    [(1.5, 78), (.5, 76), (1, 74), (1, 73)],
    [(1, 71), (1, 73), (1, 74), (1, 68)],
    [(3, 69), (1, None)],
]

def seq(bars, M=4):
    out = []
    for b, bar in enumerate(bars):
        t = b * M
        for d, m in bar:
            if m is not None: out.append((t, d, m))
            t += d
    return out

def hummed(seed=7):
    rng = np.random.default_rng(seed)
    spb = 60.0 / HUM_BPM
    notes = seq(HUM_MEL)
    total = (len(HUM_MEL) * 4 + 1.5) * spb
    n = int(total * SR)
    # per-sample target pitch (midi) with portamento, plus gate
    pitch = np.full(n, np.nan); amp = np.zeros(n)
    true = []
    for i, (on, d, m) in enumerate(notes):
        a = on * spb + rng.normal(0, 0.025); b = (on + d) * spb + rng.normal(0, 0.02) - 0.06
        a = max(a, 0.0)
        true.append({"on": a, "off": b, "midi": m})
        i0, i1 = int(a * SR), int(b * SR)
        pitch[i0:i1] = m
        L = i1 - i0
        env = np.ones(L)
        att = int(0.06 * SR); rel = int(0.09 * SR)
        env[:att] = np.linspace(0, 1, att) ** 1.5
        env[-rel:] *= np.linspace(1, 0, rel)
        amp[i0:i1] = env * (0.8 + 0.2 * rng.uniform())
    # portamento: fill pitch inside notes with a 70 ms glide from the previous note
    filled = pitch.copy()
    last = None
    for (on, d, m), tn in zip(notes, true):
        i0 = int(tn["on"] * SR)
        if last is not None:
            g = int(0.07 * SR)
            filled[i0:i0 + g] = np.linspace(last, m, g)
        last = m
    f = np.where(np.isfinite(filled), filled, 60.0)
    t = np.arange(n) / SR
    vib = 0.3 * np.sin(2 * np.pi * 5.4 * t + 0.7) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.3 * t))   # +-30 cents
    drift = 0.08 * np.sin(2 * np.pi * 0.11 * t)                                                    # slow intonation drift
    hz = _hz(f + vib + drift)
    ph = 2 * np.pi * np.cumsum(hz) / SR
    harm = (1.0, 0.55, 0.32, 0.2, 0.1, 0.06, 0.03)
    y = sum(a * np.sin((k + 1) * ph) for k, a in enumerate(harm) if True)
    y = y * amp
    # breath noise: band-passed, a puff at each onset plus a low bed
    from scipy import signal
    noise = signal.sosfilt(signal.butter(2, [800, 5000], btype="band", fs=SR, output="sos"), rng.standard_normal(n))
    breath = np.full(n, 0.02)
    for tn in true:
        i0 = int(tn["on"] * SR); L = int(0.12 * SR)
        breath[max(0, i0 - L):i0] += np.linspace(0, 0.12, min(L, i0))
    y = 0.3 * y / (np.abs(y).max() + 1e-9) + 0.25 * breath * noise / (np.std(noise) + 1e-9) * 0.3
    y = y / (np.abs(y).max() + 1e-9) * 0.6
    truth = {"tonic": HUM_TONIC, "bpm": HUM_BPM, "notes": true, "chords_per_bar": HUM_CHORDS, "spb": spb}
    return y.astype(np.float32), truth

# ---- (b) dense mix: Bb major, 112 bpm, loud backing, bass line, drums
MIX_TONIC, MIX_BPM = 10, 112.0
MIX_CHORDS = [0, 5, 3, 4, 0, 2, 3, 4, 5, 3, 1, 4]   # I vi IV V I iii IV V vi IV ii V
MIX_MEL = [
    [(1, 74), (1, 72), (1, 70), (1, 74)],
    [(1.5, 77), (.5, 74), (2, 72)],
    [(1, 70), (1, 74), (1, 77), (1, 79)],
    [(2, 77), (1, 74), (1, 72)],
    [(1, 70), (.5, 72), (.5, 74), (1, 77), (1, 74)],
    [(2, 74), (1, 77), (1, 74)],
    [(1, 75), (1, 74), (1, 72), (1, 70)],
    [(3, 72), (1, None)],
    [(1, 74), (1, 77), (1, 79), (1, 77)],
    [(1.5, 75), (.5, 74), (1, 72), (1, 70)],
    [(1, 72), (1, 74), (1, 75), (1, 77)],
    [(3, 74), (1, 72)],
]

def _additive(out, t0, dur, m, a, harm, att=0.01, rel=0.08, decay=None):
    i0 = int(t0 * SR); L = int((dur + rel) * SR)
    if i0 >= len(out): return
    L = min(L, len(out) - i0)
    t = np.arange(L) / SR; f = float(_hz(m))
    y = sum(h * np.sin(2 * np.pi * f * (k + 1) * t) for k, h in enumerate(harm) if f * (k + 1) < 9000)
    env = np.minimum(1, t / att)
    if decay: env = env * np.exp(-t / decay)
    off = int(dur * SR)
    if off < L: env[off:] *= np.linspace(1, 0, L - off)
    out[i0:i0 + L] += a * y * env

def dense_mix(seed=11):
    rng = np.random.default_rng(seed)
    spb = 60.0 / MIX_BPM
    nb = len(MIX_CHORDS)
    n = int((nb * 4 + 1.5) * spb * SR)
    y = np.zeros(n)
    t_ = MIX_TONIC
    MAJ = (0, 2, 4, 5, 7, 9, 11)
    saw = tuple(1.0 / h for h in range(1, 13))
    for b, z in enumerate(MIX_CHORDS):
        root = (t_ + MAJ[z]) % 12
        tri = [(t_ + MAJ[(z + i) % 7]) % 12 for i in (0, 2, 4)]
        voic = sorted(55 + ((p - 55) % 12) for p in tri)          # G3..F#4 close voicing
        for m in voic:
            _additive(y, b * 4 * spb, 4 * spb * 0.97, m, 0.09, saw, att=0.05, rel=0.2)
        # stabs on 2 and 4 an octave up (rhythm guitar-like)
        for bt in (1, 3):
            for m in voic:
                _additive(y, (b * 4 + bt) * spb, 0.25 * spb, m + 12, 0.05, (1, .5, .3, .2), att=0.003, rel=0.05, decay=0.15)
        bass_root = 34 + ((root - 34) % 12)
        fifth = bass_root + 7
        for i, (bt, m) in enumerate([(0, bass_root), (1, bass_root), (1.5, fifth), (2, bass_root + 12), (3, fifth), (3.5, bass_root)]):
            _additive(y, (b * 4 + bt) * spb, 0.45 * spb, m, 0.22, (1, .6, .25, .1), att=0.005, rel=0.04, decay=0.4)
    true = []
    for on, d, m in seq(MIX_MEL):
        a = on * spb + rng.normal(0, 0.01)
        true.append({"on": a, "off": a + d * spb * 0.92, "midi": m})
        _additive(y, a, d * spb * 0.92, m, 0.12, (1, .2, .5, .1, .3, .05), att=0.02, rel=0.06)
    # drums: kick 1, 3; snare 2, 4; hats 8ths
    for b in range(nb):
        for k in range(8):
            i0 = int((b * 4 + 0.5 * k) * spb * SR); L = int(0.05 * SR)
            if i0 + L < n:
                y[i0:i0 + L] += 0.06 * np.diff(rng.standard_normal(L + 1)) * np.exp(-np.arange(L) / (0.012 * SR))
        for bt in (0, 2, 2.5):
            i0 = int((b * 4 + bt) * spb * SR); L = int(0.3 * SR)
            if i0 + L < n:
                tt = np.arange(L) / SR
                y[i0:i0 + L] += 0.5 * np.sin(2 * np.pi * np.cumsum(50 + 90 * np.exp(-tt / 0.03)) / SR) * np.exp(-tt / 0.12)
        for bt in (1, 3):
            i0 = int((b * 4 + bt) * spb * SR); L = int(0.2 * SR)
            if i0 + L < n:
                tt = np.arange(L) / SR
                y[i0:i0 + L] += (0.25 * rng.standard_normal(L) + 0.2 * np.sin(2 * np.pi * 190 * tt)) * np.exp(-tt / 0.06)
    y = y / (np.abs(y).max() + 1e-9) * 0.8
    truth = {"tonic": MIX_TONIC, "bpm": MIX_BPM, "notes": true, "chords_per_bar": MIX_CHORDS, "spb": spb}
    return y.astype(np.float32), truth

def melody_scores(found, true, tol=0.08):
    """recall: share of true notes with a found onset within tol s and pitch within 1 semitone; precision likewise."""
    def match(a, B):
        return any(abs(b["on"] - a["on"]) <= tol and abs(b["midi"] - a["midi"]) <= 1 for b in B)
    rec = np.mean([match(t, found) for t in true]) if true else 0.0
    prec = np.mean([match(f, true) for f in found]) if found else 0.0
    return float(rec), float(prec)

def chord_acc(sk, z, truth):
    bt = sk["beat_times"]; spb = truth["spb"]; cb = truth["chords_per_bar"]
    ok = n = 0
    for k in range(len(bt) - 1):
        bar = int(0.5 * (bt[k] + bt[k + 1]) / spb) // 4
        if 0 <= bar < len(cb):
            n += 1; ok += int(int(z[k]) == cb[bar])
    return ok / max(n, 1)


class TestQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = v1_engine.Engine(lru_cap_bytes=40 * 1024 * 1024)
        cls.sess = {n: cls.eng.open_demo(n) for n in v1_demos.DEMO_IDS}

    def test_1_clash_and_chord_accuracy(self):
        eng = self.eng
        print("\n  clash (truth U / C, mean over 5 prisms) and chord accuracy, BEFORE -> AFTER")
        for n in v1_demos.DEMO_IDS:
            S = eng._session(self.sess[n]["session"])
            sk = S["skeleton"]
            K = len(sk["beat_times"]) - 1
            tr = truth_rows(n, sk)
            obs = v1_engine.OBS_SCALE * np.asarray(sk["chroma"], dtype=float)
            old_h = eng._harmony(sk, obs, sk["pos"], None)                     # previous decoding
            old_sess = dict(S, harmony=old_h, skeleton=dict(sk, has_audio=False))   # no evidence gating
            res = {}
            for label, ss in (("before", old_sess), ("after", S)):
                u, c = [], []
                for p in PRISMS:
                    s = v1_state.clamp_settings(dict(settings(p), transpose=0))
                    arr = eng._arrangement(ss, s, 0)
                    a, b = clash(arr_rows(arr, K, sk["tonic"]), tr)
                    u.append(a)
                    c.append(b)
                acc = te.accuracy(n, sk, [ch["z"] for ch in ss["harmony"]["chords"]])
                res[label] = (float(np.mean(u)), float(np.mean(c)), acc)
            b, a = res["before"], res["after"]
            print(f"  {n:5s} U {b[0]:.3f} -> {a[0]:.3f}   C {b[1]:.3f} -> {a[1]:.3f}   acc {b[2]:.2f} -> {a[2]:.2f}")
            self.assertLessEqual(a[0], 0.07, n)
            self.assertLess(a[0], 0.75 * b[0], n)
            self.assertLessEqual(a[1], b[1] + 1e-9, n)
            self.assertGreaterEqual(a[2], b[2], n)
        self.assertGreaterEqual(te.accuracy("bach", self.sess["bach"]["skeleton"],
                                            [c["z"] for c in self.sess["bach"]["harmony"]["chords"]]), 0.80)
        self.assertGreaterEqual(te.accuracy("pop", self.sess["pop"]["skeleton"],
                                            [c["z"] for c in self.sess["pop"]["harmony"]["chords"]]), 0.95)

    def test_2_3_balance(self):
        eng = self.eng
        print("\n  balance: LUFS  peak  <120Hz  melody%  source%  music/air dB")
        for n in v1_demos.DEMO_IDS:
            sid = self.sess[n]["session"]
            lufs = []
            for p in PRISMS:
                r = eng.render(sid, settings(p))
                st = {k: eng.stem_array(r["render_id"], k).astype(np.float64) for k in STEMS}
                mix = sum(st.values())
                L = v1_synth.integrated_lufs(mix)
                lufs.append(L)
                e = {k: float(np.sum(v ** 2)) for k, v in st.items()}
                tot = sum(e.values())
                X = np.abs(np.fft.rfft(mix)) ** 2
                f = np.fft.rfftfreq(len(mix), 1 / SR)
                low = float(X[f < 120].sum() / X.sum())
                music = mix - st["air"]
                air = float(np.sqrt(np.mean(st["air"] ** 2)))
                m2a = 20 * np.log10(np.sqrt(np.mean(music ** 2)) / air) if air > 0 else None
                print(f"  {n:5s} {p:8s} {L:6.1f} {np.abs(mix).max():5.2f} {low:5.2f} {100 * e['melody'] / tot:6.1f}"
                      f" {100 * e['source'] / tot:7.1f}  {'-' if m2a is None else round(m2a, 1)}")
                self.assertLess(np.abs(mix).max(), 0.9)
                self.assertLess(low, 0.35, (n, p))
                self.assertLess(e["melody"], 0.35 * e["source"], (n, p))   # the doubling stays >= 4.5 dB under the source
                self.assertAlmostEqual(r["mix"]["melody_gain"], v1_engine.melody_gain(r["settings"], True), places=3)
                if p == "rainy":
                    self.assertGreaterEqual(m2a, 12.0)
                    self.assertLessEqual(m2a, 30.0)                        # still audible
                del st, mix
            self.assertLess(max(lufs) - min(lufs), 3.0, n)
            ab = eng.ab(sid, v1_state.default_settings())
            la = [v1_synth.integrated_lufs(sum(eng.stem_array(ab[v]["render_id"], k).astype(np.float64)
                                               for k in STEMS)) for v in ("cdr061", "v1")]
            print(f"  {n:5s} A/B cdr061 {la[0]:.1f} LUFS vs v1 {la[1]:.1f} LUFS")
            self.assertLess(abs(la[0] - la[1]), 1.5, n)
        # source turned down: the melody comes back
        self.assertEqual(v1_engine.melody_gain(dict(v1_state.default_settings(), source_level=0.0), True), 1.0)
        self.assertEqual(v1_engine.melody_gain(v1_state.default_settings(), False), 1.0)

    def test_5_hard_inputs(self):
        eng = self.eng
        print("\n  hard inputs: key, bpm, melody recall/precision (+-0.12 s, +-1 st), chord accuracy")
        for name, gen, min_rec in (("hummed", hummed, 0.8), ("dense", dense_mix, 0.6)):
            y, tr = gen()
            s = eng.open_audio(wav_of(y), name + ".wav")
            sk = s["skeleton"]
            rec, prec = melody_scores(sk["melody"], tr["notes"], tol=0.12)
            z = [c["z"] for c in s["harmony"]["chords"]]
            acc = chord_acc(sk, z, tr) if sk["tonic"] == tr["tonic"] else 0.0
            print(f"  {name:6s} key {sk['key_name']} (true tonic {tr['tonic']}) bpm {sk['bpm']:.1f} (true {tr['bpm']})"
                  f" melody {rec:.2f}/{prec:.2f} chords {acc:.2f}")
            self.assertEqual(sk["tonic"], tr["tonic"], name)
            self.assertGreaterEqual(rec, min_rec, name)
            self.assertGreaterEqual(acc, 0.8, name)
            r = eng.render(s["session"], v1_state.default_settings())
            self.assertGreater(r["duration"], 5.0)
        for name, y in (("silent", np.zeros(5 * SR, np.float32)),
                        ("short", hummed()[0][:3 * SR])):
            s = eng.open_audio(wav_of(y), name + ".wav")
            r = eng.render(s["session"], v1_state.default_settings())
            mix = sum(eng.stem_array(r["render_id"], k).astype(np.float64) for k in STEMS)
            self.assertTrue(np.isfinite(mix).all() and np.abs(mix).max() < 0.9, name)
            if name == "short":
                self.assertGreater(len(s["skeleton"]["melody"]), 0)
            print(f"  {name}: {len(s['skeleton']['melody'])} melody notes, render {r['duration']:.1f} s ok")

    # ---------------------------------------------------------------- round 2
    def test_6_ab_like_for_like(self):
        print("\n  A/B stem RMS (default settings)")
        for n in v1_demos.DEMO_IDS:
            ab = self.eng.ab(self.sess[n]["session"], v1_state.default_settings())
            rm = {v: {k: float(np.sqrt(np.mean(self.eng.stem_array(ab[v]["render_id"], k).astype(np.float64) ** 2)))
                      for k in STEMS} for v in ab}
            print(f"  {n:5s} " + " | ".join(v + " " + " ".join(f"{k[:3]} {x:.3f}" for k, x in rm[v].items())
                                           for v in ("cdr061", "v1")))
            self.assertEqual(ab["v1"]["settings"]["source_level"], 0.0)
            self.assertEqual(ab["v1"]["settings"]["air"], 0.0)
            self.assertEqual(rm["v1"]["source"], 0.0)
            self.assertEqual(rm["v1"]["air"], 0.0)
            self.assertLess(abs(20 * np.log10(rm["v1"]["melody"] / rm["cdr061"]["melody"])), 3.0, n)
            self.assertGreater(rm["v1"]["chords"], 1e-3)
            self.assertGreater(rm["v1"]["bass"], 1e-3)
            self.assertEqual(ab["v1"]["mix"]["melody_gain"], 1.0)

    def test_7_relative_tension(self):
        print("\n  tension per demo (default render): raw >0.6 %, relative >0.6 %, servo range")
        for n in v1_demos.DEMO_IDS:
            h = self.sess[n]["harmony"]
            raw, rel = np.asarray(h["tension_raw"]), np.asarray(h["tension"])
            self.assertTrue(np.all(np.diff(rel[np.argsort(raw, kind="stable")]) >= -1e-4), n)   # order kept
            r = self.eng.render(self.sess[n]["session"], v1_state.default_settings())
            t = np.array([f["tension"] for f in r["frames"]])
            tr = np.array([f["tension_raw"] for f in r["frames"]])
            sv = [f["servo_deg"] for f in r["frames"]]
            hi = float(np.mean(t > 0.6))
            print(f"  {n:5s} raw {100 * np.mean(tr > 0.6):4.0f} %  relative {100 * hi:4.0f} %  servo {min(sv)}..{max(sv)}")
            self.assertTrue(0.08 <= hi <= 0.25, (n, hi))
            self.assertLessEqual(min(sv), 74)
            self.assertGreaterEqual(max(sv), 106)
        flat = np.full(40, 0.3) + np.linspace(0, 0.02, 40)
        self.assertTrue(np.allclose(v1_engine.relative_tension(flat), flat))
        self.assertEqual(len(v1_engine.relative_tension([])), 0)

    def test_8_default_source_share(self):
        print("\n  energy share of the source stem (%), defaults and prisms")
        for n in v1_demos.DEMO_IDS:
            line = []
            for p in PRISMS:
                r = self.eng.render(self.sess[n]["session"], settings(p))
                e = {k: float(np.sum(self.eng.stem_array(r["render_id"], k).astype(np.float64) ** 2)) for k in STEMS}
                share = e["source"] / sum(e.values())
                line.append(f"{p} {100 * share:.0f}")
                if p == "default":
                    self.assertTrue(0.33 <= share <= 0.53, (n, share))
                self.assertLess(share, 0.6, (n, p))
            print(f"  {n:5s} " + "  ".join(line))

    def test_9_notes_key_and_pickup(self):
        from duet_host import v1_analyze
        for n in v1_demos.DEMO_IDS:
            notes, bpm, tonic, M = v1_demos.demo_notes(n)
            sk = v1_analyze.analyze_notes(notes)
            print(f"  notes-only key {n}: {sk['key_name']} (true tonic {tonic})")
            self.assertEqual(sk["tonic"], tonic, n)
        self.assertEqual(v1_demos.demo_pickup_beats("bach"), 1)
        self.assertEqual(v1_demos.demo_pickup_beats("pop"), 0)
        self.assertEqual(self.sess["bach"]["pickup_beats"], 1)


if __name__ == "__main__":
    res = unittest.main(exit=False, verbosity=1).result
    if res.wasSuccessful():
        print("OK")
        sys.exit(0)
    sys.exit(1)
