"""Train the Duet 1.0 chord HMM tables and write host/duet_host/v1_data/hmm_tables.json.

Training data: the TRAIN split of three chord-labelled sets from ../duet_v0 (read only):
  bach    duet_v0/duet_beat/data/bach_beats.json  ['split']['train']   (music21 corpus Bach chorales, major keys)
  folk    duet_v0/duet_beat/bench/data/folk.json   ['train']            (Nottingham Music Database ABC)
  pop909  duet_v0/duet_beat/bench/data/pop909.json ['train']            (POP909, MIT)
The `pop` set (Hooktheory, CC BY-NC-SA) is never opened here: it must not shape anything in this repo.
The counting is v1_hmm.fit_tables, the same arithmetic as m1_filter_v5lo.Model (set order bach, folk, pop909,
as bench3.train_sets() orders them minus pop).

    $PY tools/v1_train_hmm.py            (from esp32_base/; writes one ~10 KB json)
"""
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, 'host'))
from duet_host import v1_hmm  # noqa: E402

DUET_V0 = os.path.join(os.path.dirname(BASE), 'duet_v0')
SOURCES = {
    'bach': (os.path.join(DUET_V0, 'duet_beat', 'data', 'bach_beats.json'), ('split', 'train')),
    'folk': (os.path.join(DUET_V0, 'duet_beat', 'bench', 'data', 'folk.json'), ('train',)),
    'pop909': (os.path.join(DUET_V0, 'duet_beat', 'bench', 'data', 'pop909.json'), ('train',)),
}
LICENCES = {
    'bach': 'J. S. Bach chorales (public-domain compositions) from the music21 corpus (music21 10.5.0: BSD-3-Clause, per its dist-info)',
    'folk': 'Nottingham Music Database, jukedeck/nottingham-dataset ABC_cleaned (GPL-3.0 per the data file)',
    'pop909': 'POP909 dataset, music-x-lab (MIT licence)',
}
OUT = os.path.join(BASE, 'host', 'duet_host', 'v1_data', 'hmm_tables.json')


def load_train():
    """Ordered {set: [song]} and {set: source string from the data file}."""
    train, src = {}, {}
    for name, (path, keys) in SOURCES.items():
        with open(path) as fh:
            d = json.load(fh)
        src[name] = d.get('source', '')
        for k in keys:
            d = d[k]
        train[name] = d
    return train, src


def main(out=OUT):
    train, src = load_train()
    assert 'pop' not in train
    t = v1_hmm.fit_tables(train)
    doc = {
        'A': t['A'].tolist(), 'Bc': t['Bc'].tolist(), 'pi': t['pi'].tolist(), 'stat': t['stat'].tolist(),
        'shapes': {'A': '[6 tkey][7 z_prev][7 z]', 'Bc': '[7 z][12 pc relative to tonic]', 'pi': '[7]',
                   'stat': '[7]'},
        'provenance': {
            'made_by': 'tools/v1_train_hmm.py (port of duet_v0/futures/v3_nolatency/systems/m1_filter_v5lo.py Model)',
            'date': datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
            'sets': list(train),
            'split': 'train',
            'song_counts': {k: len(v) for k, v in train.items()},
            'set_weights': t['set_weights'], 'nmax': t['nmax'],
            'licences': LICENCES,
            'data_source_strings': src,
            'excluded': {'pop': 'Hooktheory, CC BY-NC-SA (non-commercial): not used'},
            'parameters': dict(v1_hmm.P),
            'formulas': {
                'A': '(count + kappa) / row sum, per tkey (bar position)',
                'Bc': '(pc-time count + 1) / row sum', 'pi': '(first-beat count + 1) / sum',
                'stat': 'column sums of A over tkey and z_prev, normalised',
                'counts': 'each song weighted by (nmax / songs in its set) ** bal',
            },
        },
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(doc, fh)
    os.replace(tmp, out)
    print('wrote', out, doc['provenance']['song_counts'], os.path.getsize(out), 'bytes')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else OUT)
