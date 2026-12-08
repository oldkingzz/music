"""Make a song for the one-take flow out of any audio file you have (wav, flac, ogg, mp3).

    python tools/make_fixed_song.py my_song.mp3 long_press            -> songs/fixed_s1/long_press.wav
    python tools/make_fixed_song.py other.wav four_presses --start 42 -> songs/fixed_s1/four_presses.wav

(use the Python of .venv: .venv/bin/python on macOS, .venv\\Scripts\\python on Windows)

The one-take flow wants 16 kHz mono wav, 5 to 40 seconds, with singing AND its backing in it. This cuts 30 seconds
(--seconds), starting at --start, or at the loudest stretch if you do not say. It never overwrites: if the target
exists it stops. The file stays on your computer (songs/ is not in git).
"""
from __future__ import annotations

import argparse
import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 16000
HERE = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source")
    ap.add_argument("name", choices=("long_press", "four_presses"))
    ap.add_argument("--start", type=float, default=None, help="seconds into the file (default: the loudest stretch)")
    ap.add_argument("--seconds", type=float, default=30.0, help="5 to 40 (default 30)")
    a = ap.parse_args()
    if not 5 <= a.seconds <= 40:
        sys.exit("--seconds must be between 5 and 40")
    out = HERE / "songs" / "fixed_s1" / (a.name + ".wav")
    if out.exists():
        sys.exit(f"{out} exists already. Move it away first; this tool does not overwrite.")
    y, sr = sf.read(a.source, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    n = int(a.seconds * sr)
    if len(y) < 5 * sr:
        sys.exit("the file is shorter than 5 seconds")
    if a.start is None:
        hop = sr
        e = np.array([float(np.sqrt(np.mean(y[i:i + hop] ** 2))) for i in range(0, max(1, len(y) - hop), hop)])
        w = max(1, int(a.seconds))
        start = max(range(0, max(1, len(e) - w + 1)), key=lambda i: e[i:i + w].sum()) * hop if len(e) > w else 0
    else:
        start = int(a.start * sr)
    seg = y[start:start + n]
    if len(seg) < 5 * sr:
        sys.exit("fewer than 5 seconds are left after --start")
    g = gcd(RATE, sr)
    z = resample_poly(seg, RATE // g, sr // g) if sr != RATE else seg
    z = z / (float(np.abs(z).max()) + 1e-9) * 0.9
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), (z * 32767).astype("int16"), RATE, subtype="PCM_16")
    print(f"wrote {out}: {len(z) / RATE:.1f} s from {start / sr:.0f} s of {Path(a.source).name}")
    print("restart the panel (python duet.py panel) to use it")


if __name__ == "__main__":
    main()
