"""Tests of the Duet 1.0 sound modules: duet_host/v1_synth.py (instruments, ambience, reverb, warmth, mix_safe)
and duet_host/v1_liquid.py (reshape of the original audio). Standard library unittest, all audio in memory.

    cd host && ../../duet_v0/.venv/bin/python tests/test_v1_sound.py

Prints a measurement table (per-instrument level / centroid across MIDI 36-84) and a timing breakdown for a
30 s, 4-stem render + reshape + reverb. Writes no files. Touches no audio device.

Explicit thresholds used below:
  click-free onset   first sample <= 1 % of the note peak, max over the first 1 ms <= 35 % of the note peak
                     (raised-cosine attacks of 3-30 ms; wavetable061 is the firmware's linear 5 ms ramp)
  click-free offset  max over the last 2 ms of the note (end of release) <= 1 % of the note peak, then exact 0
  jumps              max |y[i+1]-y[i]| in the first/last 2 ms <= 1.5 x the max jump in the body of the note
"""
import sys
import time
import unittest
from pathlib import Path

import numpy as np

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))

from duet_host import v1_liquid, v1_synth  # noqa: E402

SR = v1_synth.SR
BT = [i * 0.5 for i in range(13)]  # 120 bpm, 12 beats = 6 s
TONAL = ("epiano", "pad", "bass", "lead", "pluck", "wavetable061")


class _StandinSkeletonAudio:
    """Stand-in for v1_analyze.SkeletonAudio (owned by the analyze agent): .audio .harmonic .percussive .sr"""

    def __init__(self, audio, harmonic=None, percussive=None, sr=SR):
        self.audio = np.asarray(audio, dtype=np.float32)
        self.harmonic = self.audio if harmonic is None else np.asarray(harmonic, dtype=np.float32)
        self.percussive = np.zeros_like(self.audio) if percussive is None else np.asarray(percussive, np.float32)
        self.sr = sr


def note(midi, b_on=1.0, b_off=3.0, vel=1.0):
    return {"b_on": b_on, "b_off": b_off, "midi": midi, "vel": vel}


def centroid(y):
    Y = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    f = np.fft.rfftfreq(len(y), 1.0 / SR)
    return float((Y * f).sum() / (Y.sum() + 1e-12))


def peak_freq(y, lo=50.0, hi=4000.0):
    seg = y * np.hanning(len(y))
    nfft = 1 << 20
    Y = np.abs(np.fft.rfft(seg, nfft))
    fr = np.fft.rfftfreq(nfft, 1.0 / SR)
    Y = np.where((fr > lo) & (fr < hi), Y, 0.0)
    k = int(np.argmax(Y))
    a, b, c = np.log(Y[k - 1:k + 2] + 1e-20)
    p = 0.5 * (a - c) / (a - 2 * b + c)
    return (k + p) * SR / nfft


def env_ms(y, ms=10.0):
    w = max(1, int(ms * 1e-3 * SR))
    return np.sqrt(np.convolve(y.astype(np.float64) ** 2, np.ones(w) / w, "same"))


def harmonic_tone(f0, n):
    t = np.arange(n) / SR
    return sum((0.4 / h) * np.sin(2 * np.pi * h * f0 * t) for h in range(1, 6))


def burst_signal(f0=220.0, total=2.0, start=0.5, dur=1.0):
    x = np.zeros(int(total * SR))
    seg = harmonic_tone(f0, int(dur * SR))
    r = int(0.01 * SR)
    w = np.ones(len(seg))
    w[:r] = np.linspace(0, 1, r)
    w[-r:] = np.linspace(1, 0, r)
    i = int(start * SR)
    x[i:i + len(seg)] = seg * w
    return x.astype(np.float32)


def burst_duration(y):
    """Onset-to-offset of a tone burst: crossings of half the burst's median RMS (40 ms window, several periods
    of the lowest f0 used, so the envelope itself has no period ripple)."""
    e = env_ms(y, 40.0)
    level = np.median(e[e > 0.2 * e.max()])
    idx = np.flatnonzero(e > 0.5 * level)
    return (idx[-1] - idx[0]) / SR


def steady_f0(y, lo=100.0, hi=1000.0):
    e = env_ms(y, 10.0)
    idx = np.flatnonzero(e > 0.5 * e.max())
    seg = y[idx[0] + 2000: idx[-1] - 2000]
    return peak_freq(seg, lo, hi)


def cents(a, b):
    return 1200.0 * np.log2(a / b)


class TestInstruments(unittest.TestCase):
    def test_finite_and_peak_across_range(self):
        for inst in TONAL:
            for m in range(36, 85):
                y = v1_synth.render_stem([note(m, 0.0, 1.0)], BT[:5], inst, {})
                self.assertTrue(np.all(np.isfinite(y)), (inst, m))
                self.assertLessEqual(float(np.abs(y).max()), 1.0, (inst, m))
                self.assertGreater(float(np.abs(y).max()), 0.02, (inst, m))
                self.assertLess(abs(float(y.mean())), 0.01, (inst, m))
            for root in range(36, 82, 4):  # full-velocity triads
                y = v1_synth.render_stem([note(root, 0, 2), note(root + 4, 0, 2), note(root + 7, 0, 2)],
                                         BT[:7], inst, {})
                self.assertLessEqual(float(np.abs(y).max()), 1.0, (inst, root))

    def test_no_clicks(self):
        rows = []
        for inst in TONAL:
            for m in (36, 48, 60, 69, 72, 84):
                for b_off in (1.1, 3.0):  # a short note and a held one
                    y = v1_synth.render_stem([note(m, 1.0, b_off)], BT, inst, {}).astype(np.float64)
                    i0 = int(round(0.5 * SR))
                    self.assertTrue(np.all(y[:i0] == 0.0), (inst, m))
                    nz = np.flatnonzero(y)
                    i1 = nz[-1] + 1
                    self.assertLess(i1, len(y) - 10, (inst, m, "release must end inside the stem"))
                    x = y[i0:i1]
                    pk = np.abs(x).max()
                    n1, n2 = int(0.001 * SR), int(0.002 * SR)
                    d = np.abs(np.diff(x))
                    body = d[n2:-n2].max()
                    first = np.abs(x[0]) / pk
                    head = np.abs(x[:n1]).max() / pk
                    tailv = np.abs(x[-n2:]).max() / pk
                    head2 = np.abs(x[:n2]).max() / pk
                    rows.append((inst, m, first, head, head2, tailv))
                    self.assertLessEqual(first, 0.01, (inst, m, first))
                    self.assertLessEqual(head, 0.35, (inst, m, head))
                    self.assertLessEqual(tailv, 0.01, (inst, m, tailv))
                    self.assertLessEqual(d[:n2].max(), 1.5 * body, (inst, m, "onset jump"))
                    self.assertLessEqual(d[-n2:].max(), 1.5 * body, (inst, m, "offset jump"))
                    self.assertTrue(np.all(y[i1:] == 0.0))
        worst = {}
        for inst, m, *vals in rows:
            w = worst.get(inst, (0, 0, 0, 0))
            worst[inst] = tuple(max(p, q) for p, q in zip(w, vals))
        print("\n  click check, worst over MIDI 36..84 (fraction of note peak):"
              " first sample / first 1 ms / first 2 ms / last 2 ms")
        for inst, (a, b, c, d) in worst.items():
            print("    %-13s %.4f / %.3f / %.3f / %.4f" % (inst, a, b, c, d))

    def test_a4_spectral_peak(self):
        for inst in TONAL:
            y = v1_synth.render_stem([note(69, 0.0, 4.0)], BT[:9], inst, {})
            seg = y[int(0.1 * SR):int(1.6 * SR)]
            f = peak_freq(seg)
            self.assertLess(abs(f - 440.0) / 440.0, 0.01, (inst, f))

    def test_wavetable061_is_static_versus_epiano(self):
        """Partial dynamics: how much the spectral centroid moves over a held note (std / mean of the frame
        centroid). wavetable061 has a fixed table; epiano's FM index decays, so its timbre moves."""
        def centroid_motion(inst):
            y = v1_synth.render_stem([note(60, 0.0, 4.0, 0.9)], BT[:9], inst, {}).astype(np.float64)
            fr, hop = 1024, 512
            cs = []
            for i in range(0, int(1.8 * SR) - fr, hop):
                seg = y[i:i + fr]
                if np.sqrt(np.mean(seg ** 2)) > 1e-3:
                    cs.append(centroid(seg))
            cs = np.array(cs)
            return float(cs.std() / cs.mean()), float(cs[0] / cs[-1])
        cv_e, ratio_e = centroid_motion("epiano")
        cv_w, ratio_w = centroid_motion("wavetable061")
        print("\n  centroid motion over a held C4 (std/mean, first/last): epiano %.3f %.2f, wavetable061 %.4f %.2f"
              % (cv_e, ratio_e, cv_w, ratio_w))
        self.assertGreater(cv_e, 3.0 * cv_w)
        self.assertGreater(cv_e, 0.05)
        self.assertLess(cv_w, 0.03)

    def test_level_table(self):
        print("\n  instrument   peak   rms(1st s) min..max  spread  centroid Hz at MIDI 36 / 60 / 84")
        for inst in TONAL:
            rms, cen, pk = [], {}, 0.0
            for m in range(36, 85, 4):
                y = v1_synth.render_stem([note(m, 0.0, 2.0)], BT[:7], inst, {}).astype(np.float64)
                pk = max(pk, float(np.abs(y).max()))
                rms.append(float(np.sqrt(np.mean(y[:SR] ** 2))))
                cen[m] = centroid(y[:SR])
            y = v1_synth.render_stem([note(84, 0.0, 2.0)], BT[:7], inst, {}).astype(np.float64)
            cen[84] = centroid(y[:SR])
            spread = 20 * np.log10(max(rms) / min(rms))
            print("    %-12s %.3f  %.3f..%.3f  %4.1f dB  %5.0f / %5.0f / %5.0f"
                  % (inst, pk, min(rms), max(rms), spread, cen[36], cen[60], cen[84]))
            self.assertLess(spread, 10.0, inst)

    def test_render_stem_contract(self):
        n = int(round(BT[-1] * SR))
        for inst in TONAL:
            z = v1_synth.render_stem([], BT, inst, {})
            self.assertEqual(len(z), n)
            self.assertEqual(z.dtype, np.float32)
            self.assertFalse(np.any(z))
        self.assertEqual(len(v1_synth.render_stem([note(60)], BT, "epiano", {}, n_samples=12345)), 12345)
        # a note cut by the buffer end is faded to 0 (with and without n_samples), not with a tail
        for kw in ({}, {"n_samples": int(1.2 * SR)}):
            y = v1_synth.render_stem([note(60, 0.0, 20.0)], BT, "lead", {}, **kw)
            self.assertLess(abs(float(y[-1])), 1e-4, kw)
            d = np.abs(np.diff(y.astype(np.float64)))
            self.assertLessEqual(d[-110:].max(), 1.5 * d[-2300:-110].max(), kw)  # no step in the fade
        self.assertEqual(len(v1_synth.render_stem([note(60)], BT, "epiano", {}, tail=1.0)), n + SR)
        a = v1_synth.render_stem([note(60)], BT, "lead", {"tempo": 1.0, "transpose": 0})
        b = v1_synth.render_stem([note(60)], BT, "lead", {"tempo": 0.6, "transpose": 5})
        np.testing.assert_array_equal(a, b)  # tempo/transpose are not render_stem's job
        # non-uniform beat_times: a note at beat 4 starts at beat_times[4]
        bt = [0.0, 0.4, 0.9, 1.5, 2.2, 3.0, 3.9]
        y = v1_synth.render_stem([note(60, 4.0, 5.0)], bt, "pluck", {})
        self.assertAlmostEqual(np.flatnonzero(y)[0] / SR, 2.2, delta=0.002)
        y = v1_synth.render_stem([note(60, 6.5, 7.0)], bt, "pluck", {}, tail=2.0)  # extrapolated past the end
        self.assertAlmostEqual(np.flatnonzero(y)[0] / SR, 3.9 + 0.5 * 0.9, delta=0.002)
        with self.assertRaises(ValueError):
            v1_synth.render_stem([note(60)], BT, "kazoo", {})
        self.assertEqual(v1_synth.stem_instrument("chords", {"texture": "pad"}), "pad")
        self.assertEqual(v1_synth.stem_instrument("melody", {"voice": "cdr061"}), "wavetable061")


class TestEffects(unittest.TestCase):
    def test_ambience(self):
        n = 5 * SR
        for kind in ("rain", "room"):
            a = v1_synth.ambience(kind, n, 3)
            b = v1_synth.ambience(kind, n, 3)
            c = v1_synth.ambience(kind, n, 4)
            self.assertEqual(len(a), n)
            self.assertTrue(np.all(np.isfinite(a)))
            np.testing.assert_array_equal(a, b)
            corr = float(np.corrcoef(a, c)[0, 1])
            self.assertLess(abs(corr), 0.2, (kind, corr))
            self.assertLessEqual(float(np.abs(a).max()), 1.0)
            r = float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
            self.assertTrue(0.01 < r < 0.2, (kind, r))
        rain = v1_synth.ambience("rain", n, 1).astype(np.float64)
        room = v1_synth.ambience("room", n, 1).astype(np.float64)
        self.assertGreater(centroid(rain), 2.0 * centroid(room))
        self.assertGreater(np.abs(rain).max() / np.sqrt(np.mean(rain ** 2)), 4.0)  # droplets stick out of the bed
        self.assertFalse(np.any(v1_synth.ambience("none", n, 1)))

    def _decay_time(self, y, end):
        e = env_ms(y, 20.0)
        ref = e[end - int(0.05 * SR):end].mean()
        after = np.flatnonzero(e[end:] > ref * 10 ** (-30 / 20))
        return (after[-1] if len(after) else 0) / SR

    def test_reverb_increases_decay(self):
        rng = np.random.default_rng(0)
        x = np.zeros(SR)
        x[:int(0.3 * SR)] = 0.3 * rng.standard_normal(int(0.3 * SR))
        x[int(0.3 * SR) - 64:int(0.3 * SR)] *= np.linspace(1, 0, 64)
        end = int(0.3 * SR)
        dry = self._decay_time(np.concatenate([x, np.zeros(4 * SR)]), end)
        d2 = self._decay_time(v1_synth.reverb(x, 0.2, tail=True), end)
        d8 = self._decay_time(v1_synth.reverb(x, 0.8, tail=True), end)
        print("\n  -30 dB decay after a noise burst: dry %.3f s, space 0.2 %.3f s, space 0.8 %.3f s" % (dry, d2, d8))
        self.assertGreater(d2, dry + 0.1)
        self.assertGreater(d8, d2 + 0.3)
        np.testing.assert_allclose(v1_synth.reverb(x, 0.0), x.astype(np.float32))
        y = v1_synth.reverb(x, 0.5)
        self.assertEqual(len(y), len(x))
        ratio = np.sqrt(np.mean(y.astype(np.float64) ** 2) / np.mean(x ** 2))
        self.assertTrue(0.5 < ratio < 2.0, ratio)

    def test_warmth_lowers_centroid(self):
        x = np.random.default_rng(1).standard_normal(2 * SR) * 0.1
        c0 = centroid(v1_synth.warmth_filter(x, 0.0))
        c5 = centroid(v1_synth.warmth_filter(x, 0.5))
        c1 = centroid(v1_synth.warmth_filter(x, 1.0))
        print("\n  white-noise centroid: warmth 0 %.0f Hz, 0.5 %.0f Hz, 1 %.0f Hz" % (c0, c5, c1))
        self.assertLess(c1, 0.75 * c0)
        self.assertLess(c1, c5)
        self.assertLess(c5, c0)

    def test_mix_safe(self):
        a = np.ones(100) * 0.7
        b = np.ones(120) * 0.6
        g = v1_synth.mix_safe({"a": a, "b": b})
        self.assertLessEqual(1.3 * g, 10 ** (-1 / 20) + 1e-9)
        self.assertEqual(v1_synth.mix_safe([np.zeros(10)]), 1.0)
        self.assertEqual(v1_synth.mix_safe({}), 1.0)
        self.assertEqual(v1_synth.mix_safe([np.ones(5) * 0.1]), 1.0)


class TestLiquid(unittest.TestCase):
    def test_stretch_keeps_pitch(self):
        x = burst_signal(220.0)
        for tempo in (0.6, 0.8, 1.25, 1.4):
            y = v1_liquid.reshape(_StandinSkeletonAudio(x), {"tempo": tempo, "warmth": 0.5})
            self.assertEqual(len(y), int(round(len(x) / tempo)))
            d = burst_duration(y)
            self.assertLess(abs(d - 1.0 / tempo) / (1.0 / tempo), 0.02, (tempo, d))
            c = cents(steady_f0(y), 220.0)
            self.assertLess(abs(c), 20.0, (tempo, c))

    def test_transpose_keeps_duration(self):
        x = burst_signal(220.0)
        for st in (3, -5, 7, 12, -12):
            y = v1_liquid.reshape(_StandinSkeletonAudio(x), {"transpose": st})
            self.assertEqual(len(y), len(x))
            d = burst_duration(y)
            self.assertLess(abs(d - 1.0), 0.02, (st, d))
            c = cents(steady_f0(y, 50.0, 1500.0), 220.0 * 2 ** (st / 12))
            self.assertLess(abs(c), 20.0, (st, c))
        y = v1_liquid.reshape(_StandinSkeletonAudio(x), {"tempo": 0.75, "transpose": 4})  # both at once
        self.assertLess(abs(burst_duration(y) - 1 / 0.75) * 0.75, 0.02)
        self.assertLess(abs(cents(steady_f0(y), 220.0 * 2 ** (4 / 12))), 20.0)

    def test_perc_zero_lowers_percussive_band(self):
        import librosa  # only here: the real analyzer splits with librosa HPSS
        n = 3 * SR
        t = np.arange(n) / SR
        x = 0.3 * np.sin(2 * np.pi * 440 * t)
        rng = np.random.default_rng(2)
        for c in np.arange(0.1, 2.9, 0.25):
            i = int(c * SR)
            x[i:i + 200] += 0.8 * rng.standard_normal(200) * np.exp(-np.arange(200) / 30.0)
        h, p = librosa.effects.hpss(x.astype(np.float32))
        sk = _StandinSkeletonAudio(x, h, p)

        def hf_energy(y):
            Y = np.abs(np.fft.rfft(y)) ** 2
            f = np.fft.rfftfreq(len(y), 1.0 / SR)
            return float(Y[f > 3000].sum())
        for tempo in (1.0, 0.8):
            e1 = hf_energy(v1_liquid.reshape(sk, {"perc": 1.0, "tempo": tempo}))
            e0 = hf_energy(v1_liquid.reshape(sk, {"perc": 0.0, "tempo": tempo}))
            print("\n  >3 kHz energy, tempo %.1f: perc 1 %.3g, perc 0 %.3g (ratio %.1f dB)"
                  % (tempo, e1, e0, 10 * np.log10(e0 / e1)))
            self.assertLess(e0, 0.5 * e1)

    def test_both_layers_summed(self):
        """Click + tone through real HPSS, perc=1: the vocoder layer and the WSOLA layer are summed. Leaked tone
        in the percussive layer must not beat against the vocoder layer: ripple of the 440 Hz band between the
        clicks stays small and f0 stays put."""
        import librosa
        from scipy import signal as ss
        n = 4 * SR
        t = np.arange(n) / SR
        x = 0.3 * np.sin(2 * np.pi * 440 * t)
        rng = np.random.default_rng(3)
        clicks = np.arange(0.25, 3.9, 0.5)
        for c in clicks:
            i = int(c * SR)
            x[i:i + 200] += 0.8 * rng.standard_normal(200) * np.exp(-np.arange(200) / 30.0)
        h, p = librosa.effects.hpss(x.astype(np.float32))
        sk = _StandinSkeletonAudio(x, h, p)
        band = ss.butter(4, [380, 520], btype="band", fs=SR, output="sos")
        for tempo, st in ((0.8, 0), (1.0, 3), (1.25, -2)):
            y = v1_liquid.reshape(sk, {"perc": 1.0, "tempo": tempo, "transpose": st, "warmth": 0.5})
            f_exp = 440.0 * 2 ** (st / 12)
            band = ss.butter(4, [f_exp * 0.85, f_exp * 1.15], btype="band", fs=SR, output="sos")
            yb = ss.sosfiltfilt(band, y.astype(np.float64))
            e = env_ms(yb, 20.0)
            rips = []
            for a, b in zip(clicks[1:-2], clicks[2:-1]):  # windows between clicks, away from the edges
                i0, i1 = int((a / tempo + 0.08) * SR), int((b / tempo - 0.06) * SR)
                seg = e[i0:i1]
                rips.append(20 * np.log10(seg.max() / seg.min()))
            c = cents(peak_freq(y[int(0.5 * SR):int(3.0 * SR)].astype(np.float64), 200, 1000), f_exp)
            print("\n  click+tone, both layers, tempo %.2f transpose %+d: tone-band ripple max %.2f dB, f0 %+.1f cents"
                  % (tempo, st, max(rips), c))
            self.assertLess(max(rips), 1.5, (tempo, st))
            self.assertLess(abs(c), 20.0, (tempo, st))

    def test_bypass_and_lengths(self):
        x = burst_signal()
        sk = _StandinSkeletonAudio(x)
        y = v1_liquid.reshape(sk, {"tempo": 1.0, "transpose": 0, "warmth": 0.5})
        np.testing.assert_allclose(y, v1_synth.warmth_filter(x, 0.5), atol=1e-6)
        for tempo in (0.6, 0.73, 0.9, 1.1, 1.37, 1.4):
            for st in (0, 2, -7):
                self.assertEqual(len(v1_liquid.reshape(sk, {"tempo": tempo, "transpose": st})),
                                 int(round(len(x) / tempo)))
        z = v1_liquid.reshape(_StandinSkeletonAudio(np.zeros(SR)), {"tempo": 0.8})
        self.assertEqual(len(z), int(round(SR / 0.8)))
        self.assertFalse(np.any(z))
        self.assertEqual(len(v1_liquid.reshape(
            {"audio": x, "harmonic": x, "percussive": np.zeros_like(x), "sr": SR}, {"tempo": 1.2})),
            int(round(len(x) / 1.2)))

    def test_time_mapping_no_drift(self):
        """Clicks (percussive layer, WSOLA) placed across 30 s land at t / tempo, none lost or doubled; tone
        bursts (harmonic layer, phase vocoder) keep their centre at t / tempo, so the layers do not flam."""
        from scipy.signal import find_peaks
        n = 30 * SR
        times = np.arange(0.5, 29.5, 0.37)
        clk = np.zeros(n)
        for tc in times:
            i = int(tc * SR)
            clk[i:i + 60] += np.exp(-np.arange(60) / 8.0) * np.sign(np.sin(np.arange(60) * 2.1))
        tone = np.zeros(n)
        bts = np.arange(1.0, 28.0, 1.5)
        L = int(0.3 * SR)
        for tb in bts:
            i = int(tb * SR)
            tone[i:i + L] += np.sin(2 * np.pi * 330 * np.arange(L) / SR) * np.hanning(L)
        for tempo, st in ((0.8, 0), (1.3, 0), (0.6, 2), (1.4, -12), (1.2, 5)):
            yc = v1_liquid.stretch_shift(clk, tempo, st, "wsola")
            e = np.convolve(np.abs(yc), np.ones(30), "same")
            pk, _ = find_peaks(e, height=0.3 * e.max(), distance=int(0.1 * SR / tempo))
            self.assertEqual(len(pk), len(times), (tempo, st))
            err = np.abs(pk / SR - times / tempo)
            self.assertLess(err.max(), 0.012, (tempo, st, err.max()))
            for meth in ("pv", "wsola"):
                yt = v1_liquid.stretch_shift(tone, tempo, st, meth).astype(np.float64)
                for tb in bts:
                    c = (tb + 0.15) / tempo
                    a, b = int((c - 0.5 / tempo) * SR), int((c + 0.5 / tempo) * SR)
                    w = yt[a:b] ** 2
                    com = (a + (w * np.arange(len(w))).sum() / w.sum()) / SR
                    self.assertLess(abs(com - c), 0.002, (meth, tempo, st, tb))

    def test_steady_tone_low_ripple(self):
        t = np.arange(4 * SR) / SR
        s = (0.5 * np.sin(2 * np.pi * 110 * t) + 0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        for meth in ("pv", "wsola"):
            for tempo, st in ((0.7, 0), (1.3, 0), (1.0, 3)):
                y = v1_liquid.stretch_shift(s, tempo, st, meth).astype(np.float64)
                seg = y[SR // 2:-SR // 2]
                r = env_ms(seg, 20.0)[500:-500]
                self.assertLess(20 * np.log10(r.max() / r.min()), 1.5, (meth, tempo, st))


class TestSpeed(unittest.TestCase):
    def test_30s_render_budget(self):
        dur = 30.0
        bt = list(np.arange(0.0, dur + 1e-9, 0.5))  # 120 bpm, 60 beats
        rng = np.random.default_rng(5)
        scale = [0, 2, 4, 5, 7, 9, 11]
        mel = [{"b_on": b, "b_off": b + 0.45, "midi": 72 + scale[int(rng.integers(7))], "vel": 0.8}
               for b in np.arange(0, 60, 0.5)]
        har = [{"b_on": e["b_on"], "b_off": e["b_off"], "midi": e["midi"] - 4, "vel": 0.6} for e in mel]
        chords = [{"b_on": b, "b_off": b + 3.9, "midi": 60 + d, "vel": 0.5} for b in range(0, 60, 4)
                  for d in (0, 4, 7)]
        bass = [{"b_on": b, "b_off": b + 0.9, "midi": 36 + scale[(b // 4) % 7], "vel": 0.8} for b in range(60)]
        t = np.arange(int(dur * SR)) / SR
        audio = (0.2 * np.sin(2 * np.pi * 220 * t) + 0.05 * rng.standard_normal(len(t))).astype(np.float32)
        sk = _StandinSkeletonAudio(audio, audio * 0.8, audio * 0.2)
        settings = {"tempo": 0.85, "transpose": 2, "warmth": 0.6, "space": 0.4, "texture": "pad", "seed": 0}
        btt = [b / settings["tempo"] for b in bt]
        report = []
        for label in ("cold", "warm"):
            v1_synth._reverb_ir.cache_clear() if label == "cold" else None
            t0 = time.perf_counter()
            stems = {}
            times = {}
            for name, evs, inst in (("melody", mel, "lead"), ("harmony", har, "epiano"),
                                    ("chords", chords, "pad"), ("bass", bass, "bass")):
                t1 = time.perf_counter()
                stems[name] = v1_synth.render_stem(evs, btt, inst, settings)
                times[name] = time.perf_counter() - t1
            n = len(stems["melody"])
            t1 = time.perf_counter()
            src = v1_liquid.reshape(sk, settings)
            times["reshape"] = time.perf_counter() - t1
            stems["source"] = src[:n] if len(src) >= n else np.pad(src, (0, n - len(src)))
            t1 = time.perf_counter()
            stems["air"] = v1_synth.ambience("rain", n, 0)
            times["ambience"] = time.perf_counter() - t1
            t1 = time.perf_counter()
            for k in list(stems):
                y = stems[k] if k == "source" else v1_synth.warmth_filter(stems[k], settings["warmth"])
                stems[k] = v1_synth.reverb(y, settings["space"])  # source: already warmed by reshape
            times["warmth x5+reverb x6"] = time.perf_counter() - t1
            g = v1_synth.mix_safe(stems)
            total = time.perf_counter() - t0
            mix = sum(s.astype(np.float64) for s in stems.values()) * g
            self.assertLessEqual(np.abs(mix).max(), 10 ** (-1 / 20) + 1e-6)
            for k, s in stems.items():
                self.assertEqual(len(s), n, k)
                self.assertTrue(np.all(np.isfinite(s)), k)
            report.append((label, total, times, g, mix))
        print("\n  30 s render (4 synth stems + reshape tempo 0.85 / +2 st + rain + warmth/reverb on 6 stems):")
        for label, total, times, g, mix in report:
            print("    %-4s total %.2f s  (%s)" % (label, total, ", ".join("%s %.2f" % kv for kv in times.items())))
        mix = report[-1][4]
        print("    mix gain %.2f, mix peak %.1f dBFS, mix RMS %.1f dBFS"
              % (report[-1][3], 20 * np.log10(np.abs(mix).max()), 20 * np.log10(np.sqrt(np.mean(mix ** 2)))))
        t = np.arange(90 * SR) / SR
        a90 = (0.2 * np.sin(2 * np.pi * 220 * t) + 0.05 * rng.standard_normal(len(t))).astype(np.float32)
        sk90 = _StandinSkeletonAudio(a90, a90 * 0.8, a90 * 0.2)
        for st in (12, -12):
            t1 = time.perf_counter()
            y = v1_liquid.reshape(sk90, {"tempo": 0.6, "transpose": st})
            print("    worst case: reshape of 90 s at tempo 0.6, transpose %+d: %.2f s (%d samples out)"
                  % (st, time.perf_counter() - t1, len(y)))
        self.assertLess(report[0][1], 8.0)  # target ~4 s; generous bound against a loaded machine


if __name__ == "__main__":
    t0 = time.perf_counter()
    prog = unittest.main(exit=False, verbosity=1)
    print("elapsed %.1f s" % (time.perf_counter() - t0))
    if prog.result.wasSuccessful():
        print("OK")
        sys.exit(0)
    sys.exit(1)
