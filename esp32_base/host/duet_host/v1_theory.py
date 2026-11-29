"""Music constants for Duet 1.0 (same values as duet_v0/duet_beat/theory.py, which the chord model was built on).

Major keys only and the seven diatonic triads only. Every pitch class here is relative to the tonic
(0 = the home note), so the same tables serve every major key. A minor-key input is handled in its relative
major (V1_CONTRACT.md section 2).
"""
MAJOR = (0, 2, 4, 5, 7, 9, 11)                      # the 7 scale degrees, semitones above the tonic
CHORDS = ('I', 'ii', 'iii', 'IV', 'V', 'vi', 'vii°')
NAMES_C = ('C', 'Dm', 'Em', 'F', 'G', 'Am', 'B°')    # the same chords spelled in C major
N_CHORDS = len(CHORDS)
S = N_CHORDS

# Triad on degree i: the scale notes i, i+2, i+4 (two stacked thirds). ROOT[i] is its root.
ROOT = MAJOR
CT = tuple(frozenset({MAJOR[i], MAJOR[(i + 2) % 7], MAJOR[(i + 4) % 7]}) for i in range(7))
QUALITY = ('', 'm', 'm', '', '', 'm', '°')

PC_NAMES = ('C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B')

ALTO = (53, 77)                                    # F3..F5, the alto range the harmony voice may use
ALTO_MID = (ALTO[0] + ALTO[1]) / 2

# Two-voice consonances by interval class: unison/octave, 3rds, 5th, 6ths. The 4th (5) is a dissonance in
# two-voice writing, so it is left out on purpose.
CONSONANT = frozenset({0, 3, 4, 7, 8, 9})

# Tie order when two triads explain a beat equally well: the more common functions first.
TIE_ORDER = (0, 4, 3, 5, 1, 2, 6)                  # I, V, IV, vi, ii, iii, vii°

KEY_NAMES = ('C', 'Db', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B')   # major-key spelling


def in_scale(pc):
    return pc % 12 in MAJOR


def roman(z):
    """Roman numeral of diatonic chord z (0..6), e.g. roman(4) == 'V'."""
    return CHORDS[int(z)]


def chord_root(z, tonic=0):
    """Absolute pitch class (0..11) of the root of chord z in the major key on `tonic`."""
    return (int(tonic) + ROOT[int(z)]) % 12


def chord_name(z, tonic=0):
    """The chord spelled in the actual key, e.g. chord_name(4, 0) == 'G', chord_name(1, 0) == 'Dm'."""
    return _spell(chord_root(z, tonic), tonic) + QUALITY[int(z)]


def _spell(pc, tonic):
    # flats for flat keys (F, Bb, Eb, Ab, Db), sharps otherwise
    flat = int(tonic) % 12 in (5, 10, 3, 8, 1)
    sharp_names = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')
    flat_names = ('C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B')
    return (flat_names if flat else sharp_names)[pc % 12]


def key_name(tonic, mode='major'):
    """'C major'; for a minor label the relative minor is named, e.g. key_name(0, 'minor') == 'A minor'."""
    if mode == 'minor':
        return _spell((int(tonic) + 9) % 12, tonic) + ' minor'
    return KEY_NAMES[int(tonic) % 12] + ' major'


assert [sorted(c) for c in CT] == [[0, 4, 7], [2, 5, 9], [4, 7, 11], [0, 5, 9], [2, 7, 11], [0, 4, 9], [2, 5, 11]]
