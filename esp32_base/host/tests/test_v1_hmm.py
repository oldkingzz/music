"""Tests of the Duet 1.0 chord model (duet_host/v1_hmm.py, v1_tension.py, v1_theory.py, v1_data/hmm_tables.json).

    $PY tests/test_v1_hmm.py            (from esp32_base/host/; standard library unittest + numpy)

Parity: the original m1_filter_v5lo (duet_v0, imported read-only, no bytecode written) is trained in memory on the
train split of bach, folk and pop909 (the `pop` set is never opened), its tables are compared with the shipped json,
and its Filter and ours are fed the same (noisy, as bench3 hears them) validation songs note by note: every alto
note must be identical. Skipped with a message when ../duet_v0 is not present.
"""
import json
import os
import random
import sys
import unittest
import zlib
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))

from duet_host import v1_hmm, v1_tension, v1_theory  # noqa: E402

# V1_TEST_DUET_V0 overrides where duet_v0 is looked for (test-only; used to exercise the skip path)
DUET_V0 = Path(os.environ.get('V1_TEST_DUET_V0', str(HOST.parents[1] / 'duet_v0')))
ORIG_DIR = DUET_V0 / 'futures' / 'v3_nolatency' / 'systems'
THEORY_DIR = DUET_V0 / 'duet_beat'
DATA = {'bach': (THEORY_DIR / 'data' / 'bach_beats.json', ('split',)),
        'folk': (THEORY_DIR / 'bench' / 'data' / 'folk.json', ()),
        'pop909': (THEORY_DIR / 'bench' / 'data' / 'pop909.json', ())}
HAVE_V0 = (ORIG_DIR / 'm1_filter_v5lo.py').exists() and all(p.exists() for p, _ in DATA.values())


def triad_obs(zs):
    """One row per beat: the three chord tones of z, 1/3 each (relative pcs)."""
    obs = np.zeros((len(zs), 12))
    for k, z in enumerate(zs):
        for pc in v1_theory.CT[z]:
            obs[k, pc] = 1.0 / 3
    return obs


def skeleton_from_obs(obs, M=4):
    return {'tonic': 0, 'M': M, 'chroma': obs.tolist(), 'melody': []}


def heard(song, p=0.10):
    """Copy of duet_v0/duet_beat/bench.py heard(): the melody with 10 % mishearings, fixed seed per song."""
    rng = random.Random(zlib.crc32(str(song.get('id', song.get('title', ''))).encode()) ^ 5160)
    sop = []
    for on, off, m in song['sop']:
        if rng.random() < p:
            pc = (m + rng.randint(1, 11)) % 12
            m = min((m + d for d in range(-6, 7) if (m + d) % 12 == pc), key=lambda x: abs(x - m))
        sop.append([on, off, m])
    return sop


def run_song(filt, song, sop):
    """As bench3.run_song: notes one by one, prev_dur = duration of the previous note."""
    notes = sorted(sop, key=lambda n: n[0])
    filt.start({'tonic': song['tonic'], 'M': song['M'], 'K': song['K'], 'pos': [b['pos'] for b in song['beats']]})
    out, prev = [], None
    for i, (on, off, m) in enumerate(notes):
        out.append(int(filt.step(i, float(on), int(m), None if prev is None else float(prev[1] - prev[0]))))
        prev = (on, off)
    return out


class TestTables(unittest.TestCase):
    def test_rows_sum_to_one(self):
        m = v1_hmm.load_model()
        self.assertEqual(m.A.shape, (6, 7, 7))
        self.assertEqual(m.Bc.shape, (7, 12))
        np.testing.assert_allclose(m.A.sum(-1), 1.0, atol=1e-12)
        np.testing.assert_allclose(m.Bc.sum(-1), 1.0, atol=1e-12)
        self.assertAlmostEqual(float(m.pi.sum()), 1.0, places=12)
        self.assertAlmostEqual(float(m.stat.sum()), 1.0, places=12)
        self.assertTrue((m.A > 0).all() and (m.Bc > 0).all() and (m.pi > 0).all())

    def test_provenance_excludes_pop(self):
        with open(v1_hmm.TABLES) as fh:
            d = json.load(fh)
        pv = d['provenance']
        self.assertEqual(pv['sets'], ['bach', 'folk', 'pop909'])
        self.assertNotIn('pop', pv['song_counts'])
        for k in ('licences', 'date', 'parameters', 'song_counts'):
            self.assertIn(k, pv)

    def test_transition_logp(self):
        m = v1_hmm.load_model()
        self.assertAlmostEqual(v1_hmm.transition_logp(m, 0, 4, 4, 0), float(np.log(m.A[0, 4, 0])))
        self.assertAlmostEqual(v1_hmm.transition_logp(m, 0, 3, None, 0), float(np.log(m.pi[0])))
        self.assertAlmostEqual(v1_hmm.transition_logp(m, 1, 3, 2, 5), float(np.log(m.A[5, 2, 5])))


class TestDecode(unittest.TestCase):
    def test_I_IV_V_I(self):
        # one chord per bar of 4/4, chroma-like rows (each sums to 1): I | IV | V | I
        zs = [0] * 4 + [3] * 4 + [4] * 4 + [0] * 4
        z, belief = v1_hmm.chords_from_obs(triad_obs(zs), 4)
        self.assertEqual([int(v) for v in z[::4]], [0, 3, 4, 0])
        self.assertEqual([int(v) for v in z], zs)
        self.assertEqual(belief.shape, (16, 7))
        np.testing.assert_allclose(belief.sum(1), 1.0, atol=1e-9)
        self.assertEqual(list(belief.argmax(1)), zs)
        # one chord per beat: needs a beat's worth of each tone (three voices) to overcome "chords stay in a bar"
        z1, _ = v1_hmm.chords_from_obs(3 * triad_obs([0, 3, 4, 0]), 4)
        self.assertEqual([int(v) for v in z1], [0, 3, 4, 0])

    def test_empty_rows_and_length(self):
        obs = triad_obs([0, 4, 0])
        obs[1] = 0
        z, belief = v1_hmm.chords_from_obs(obs, 3)
        self.assertEqual(len(z), 3)
        self.assertTrue(np.isfinite(belief).all())
        z0, b0 = v1_hmm.chords_from_obs(np.zeros((0, 12)), 4)
        self.assertEqual(len(z0), 0)

    def test_theory_names(self):
        self.assertEqual(v1_theory.roman(4), 'V')
        self.assertEqual(v1_theory.chord_name(4, 0), 'G')
        self.assertEqual(v1_theory.chord_name(1, 0), 'Dm')
        self.assertEqual(v1_theory.chord_name(6, 0), 'B°')
        self.assertEqual(v1_theory.chord_name(3, 7), 'C')
        self.assertEqual(v1_theory.chord_name(0, 10), 'Bb')


class TestFilterLive(unittest.TestCase):
    def test_no_grid_and_consonant_below(self):
        f = v1_hmm.Filter(v1_hmm.load_model())
        f.start({'tonic': 0, 'M': 4})
        prev = None
        for i, (on, m) in enumerate([(0, 72), (1, 76), (2, 79), (3, 77), (4, 76), (5, 74), (6, 72)]):
            h = f.step(i, float(on), m, None if prev is None else 1.0)
            prev = on
            self.assertTrue(53 <= h < m, (m, h))
            self.assertIn(abs(m - h) % 12, v1_theory.CONSONANT)


@unittest.skipUnless(HAVE_V0, 'duet_v0 (original m1_filter_v5lo and its data) not found next to esp32_base: '
                     'parity with the original model not checked')
class TestParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for k in list(os.environ):
            if k.startswith('M1_') or k == 'DUET_HIST':
                del os.environ[k]
        sys.path.insert(0, str(ORIG_DIR))
        sys.path.insert(0, str(THEORY_DIR))
        import m1_filter_v5lo as orig  # noqa: E402  (read-only import, no bytecode written)
        cls.orig = orig
        cls.train, cls.val = {}, {}
        for name, (path, pre) in DATA.items():
            with open(path) as fh:
                d = json.load(fh)
            for k in pre:
                d = d[k]
            cls.train[name] = d['train']
            cls.val[name] = d['val']
        cls.om = orig.Model(cls.train)
        cls.mine = v1_hmm.load_model()

    def test_tables_equal(self):
        for a in ('A', 'Bc', 'pi', 'stat', 'logB'):
            np.testing.assert_allclose(getattr(self.mine, a), getattr(self.om, a), rtol=0, atol=1e-12, err_msg=a)

    def test_same_notes(self):
        songs = self.val['bach'][:17] + self.val['folk'][:30] + self.val['pop909'][:20]
        n_m3 = sum(s['M'] == 3 for s in songs)
        self.assertGreater(n_m3, 0)
        notes = diff = 0
        for s in songs:
            sop = heard(s)
            a = run_song(self.orig.Filter(self.om), s, sop)
            b = run_song(v1_hmm.Filter(self.mine), s, sop)
            notes += len(a)
            diff += sum(x != y for x, y in zip(a, b))
            self.assertEqual(a, b, s.get('id'))
        print(f'\nparity: {len(songs)} val songs ({n_m3} in 3/4), {notes} notes, {diff} different', file=sys.stderr)
        self.assertGreaterEqual(len(songs), 30)


class TestTension(unittest.TestCase):
    def setUp(self):
        self.m = v1_hmm.load_model()

    def curve(self, obs, M=4):
        z, b = v1_hmm.chords_from_obs(obs, M, model=self.m)
        return v1_tension.tension_curve(skeleton_from_obs(obs, M), z, b, self.m)

    def test_V_above_I(self):
        t, s, terms = self.curve(triad_obs([0] * 4 + [3] * 4 + [4] * 4 + [0] * 4))
        for kv in range(8, 12):                   # every V beat above every I beat
            for ki in list(range(0, 4)) + list(range(12, 16)):
                self.assertGreater(t[kv], t[ki], (kv, ki))
        self.assertEqual(len(terms), 16)
        self.assertEqual(set(terms[0]), {'stability', 'tritone', 'leading', 'transition'})

    def test_vii_above_I(self):
        t, _, _ = self.curve(triad_obs([0] * 4 + [6] * 4 + [0] * 4))
        self.assertGreater(min(t[4:8]), max(t[:4] + t[8:]))

    def test_chromatic_tritone_above_tonic(self):
        obs = triad_obs([0, 0, 0, 0])
        obs[2] = 0
        obs[2, [1, 6, 7]] = [0.3, 0.4, 0.3]       # C#, F#, G: chromatic, tritone against C# / C
        t, _, terms = self.curve(obs)
        self.assertGreater(t[2], t[1])
        self.assertGreater(terms[2]['tritone'], terms[1]['tritone'])

    def test_different_inputs_and_range(self):
        t1, s1, _ = self.curve(triad_obs([0, 3, 4, 0, 5, 1, 4, 0]))
        t2, s2, _ = self.curve(triad_obs([0, 0, 5, 5, 3, 3, 4, 4]))
        self.assertNotEqual(np.round(t1, 6).tolist(), np.round(t2, 6).tolist())
        for x in t1 + t2 + s1 + s2:
            self.assertTrue(0.0 <= x <= 1.0)

    def test_numpy_chroma(self):
        obs = triad_obs([0] * 4 + [4] * 4)
        z, b = v1_hmm.chords_from_obs(obs, 4, model=self.m)
        t, _, _ = v1_tension.tension_curve({'tonic': 0, 'M': 4, 'chroma': obs, 'pos': np.arange(8) % 4}, z, b, self.m)
        self.assertEqual(len(t), 8)

    def test_melody_and_empty(self):
        sk = {'tonic': 2, 'M': 4, 'chroma': [[0] * 12] * 3,
              'melody': [{'b_on': 0, 'b_off': 1, 'midi': 62}, {'b_on': 1, 'b_off': 2.5, 'midi': 73}]}
        obs = np.zeros((3, 12))
        z, b = v1_hmm.chords_from_obs(obs, 4, model=self.m)
        t, s, _ = v1_tension.tension_curve(sk, z, b, self.m)
        self.assertEqual(len(t), 3)
        self.assertGreater(t[1], t[0])           # C# in D major is the leading tone
        for x in t + s:
            self.assertTrue(0.0 <= x <= 1.0)


if __name__ == '__main__':
    r = unittest.main(exit=False, verbosity=1).result
    for t, why in r.skipped:
        print(f'SKIPPED: {t.id()}: {why}')
    ok = r.wasSuccessful()
    print('OK' if ok else 'FAIL')
    sys.exit(0 if ok else 1)
