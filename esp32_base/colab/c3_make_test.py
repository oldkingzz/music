"""Synthesise a TEST song on the VM (never on Drive): G major, 96 bpm, known chords, rendered with FluidR3 into
separate stems, laid out like C1's excerpt in a local test root /content/duet/testR. Also a fake converted voice
(rubberband +12 st) and a MUSICGEN_SKIPPED marker, so the whole chain can be exercised before real stems exist."""
import json
import os
import subprocess
import sys

import numpy as np
import pretty_midi
import soundfile as sf

sys.path.insert(0, "/content/duet/c3")
import c3_lib as L  # noqa: E402

TR = "/content/duet/testR"
sid = "test_song"
ex = f"{TR}/stems/{sid}/excerpt"
os.makedirs(ex, exist_ok=True)
os.makedirs(f"{TR}/vocals_vc/{sid}", exist_ok=True)
os.makedirs(f"{TR}/accompaniment/{sid}", exist_ok=True)
bpm, off = 96.0, 0.35
spb = 60 / bpm
G = 7
# chords per bar (abs root pc, quality), 2 x 16 bars + 0 = 32 bars ~ 80 s
prog = [(7, ""), (2, ""), (4, "m"), (0, "")] * 2 + [(4, "m"), (0, ""), (7, ""), (2, "")] * 2
prog = (prog * 2)[:32]
NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
rng = np.random.default_rng(3)


def triad(r, q):
    return [r, (r + (3 if q == "m" else 4)) % 12, (r + 7) % 12]


def track(prog_n, name):
    return pretty_midi.Instrument(program=prog_n, name=name)


stems = {"vocals": track(53, "voice"), "bass": track(33, "bass"), "other": track(25, "guitar"),
         "drums": pretty_midi.Instrument(program=0, is_drum=True, name="drums")}
truth = []
for b, (r, q) in enumerate(prog):
    t0 = off + b * 4 * spb
    truth.append({"t": round(t0, 4), "dur": round(4 * spb, 4), "name": NAMES[r] + q})
    tri = triad(r, q)
    # bass: root on 1 and 3
    for j in (0, 2):
        stems["bass"].notes.append(pretty_midi.Note(90, 36 + (r - 0) % 12, t0 + j * spb, t0 + (j + 2) * spb - 0.05))
    # guitar strum on every beat (chord in 52..67)
    for j in range(4):
        for i, pc in enumerate(sorted(tri)):
            m = 55 + (pc - 55) % 12
            stems["other"].notes.append(pretty_midi.Note(70 + 10 * (j == 0), m, t0 + j * spb + 0.012 * i, t0 + (j + 1) * spb - 0.02))
    # drums
    for j in range(4):
        tt = t0 + j * spb
        stems["drums"].notes.append(pretty_midi.Note(100, 36 if j in (0, 2) else 38, tt, tt + 0.1))
        for h in (0, 0.5):
            stems["drums"].notes.append(pretty_midi.Note(60, 42, tt + h * spb, tt + h * spb + 0.05))
    # vocal: chord tones in G4..E5 with a passing note, rest on the last beat of every 4th bar
    if b % 4 != 3:
        seq = [tri[0], tri[1], tri[2], tri[1]]
        for j, pc in enumerate(seq):
            m = 67 + (pc - 67) % 12
            if m > 76:
                m -= 12
            stems["vocals"].notes.append(pretty_midi.Note(85, m, t0 + j * spb, t0 + (j + 1) * spb - 0.03))
dur = off + 32 * 4 * spb + 0.5
N = int(round(dur * L.SR))
arr = {}
for k, inst in stems.items():
    pm = pretty_midi.PrettyMIDI(resolution=960)
    pm.instruments = [inst]
    mid = f"/content/duet/c3/work/test_{k}.mid"
    os.makedirs(os.path.dirname(mid), exist_ok=True)
    pm.write(mid)
    wav = mid[:-4] + ".wav"
    subprocess.run(["fluidsynth", "-ni", "-q", "-g", "0.5", "-r", "44100", "-O", "float", "-T", "wav", "-F", wav,
                    L.SF_FALLBACK, mid], check=True, capture_output=True)
    arr[k] = L.fit(L.stereo(L.read(wav)), N)
mix = sum(arr.values())
pk = np.max(np.abs(mix))
for k in arr:
    arr[k] = arr[k] * (0.8 / pk)
    sf.write(f"{ex}/{k}.wav", arr[k], L.SR, subtype="PCM_16")
sf.write(f"{ex}/mix.wav", mix * (0.8 / pk), L.SR, subtype="PCM_16")
open(f"{TR}/stems/{sid}/DONE", "w").write("{}")
man = {"schema": 1, "updated": L.now_iso(), "songs": [{"id": sid, "title": "TEST synthetic song", "title_ascii": "TEST song",
       "artist": "C3 test (synthetic)", "origin": "cc", "source_url": "synthetic", "license": "CC0", "license_url": "",
       "attribution": "synthetic test", "duration_s": dur, "sr": 44100, "bpm": bpm, "key": "G major",
       "excerpt": [0, dur], "excerpt_frames": N, "status": "test"}], "refs": []}
L.atomic_json(f"{TR}/stems/manifest.json", man)
L.atomic_json(f"{TR}/test_truth.json", {"bars": truth, "bpm": bpm, "first_beat": off, "key": "G major"})
# fake converted voice: +12 st with formants kept
v = L.mono(arr["vocals"])
fake = L.rubberband(v, 1.0, 12, True, "/content/duet/c3/work/test_vc", "voice_a")
sf.write(f"{TR}/vocals_vc/{sid}/voice_a.wav", L.fit(fake, N), L.SR, subtype="PCM_16")
L.atomic_json(f"{TR}/vocals_vc/{sid}/vc.json", {"voices": [{"voice_id": "voice_a", "ref": "voice_a", "octave_shift": 12,
              "note": "TEST fake: rubberband +12"}]})
open(f"{TR}/vocals_vc/{sid}/DONE", "w").write("{}")
open(f"{TR}/accompaniment/{sid}/MUSICGEN_SKIPPED", "w").write("test")
print("test song", N, "frames", round(dur, 2), "s")
