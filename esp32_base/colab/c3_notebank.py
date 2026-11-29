"""C3 note bank (VERIFY_CONTRACT.md section 6.1): single notes from the same FluidSynth + MuseScore General setup as
piano_cello, for a Mac-side renderer. Runs detached on duet3; writes /content/duet/c3/notebank/ then publishes to
R/notebank/ (DONE last). Rendered DRY (reverb and chorus off); the reverb used in piano_cello is captured separately
as an estimated impulse response so the Mac can apply the same or skip it knowingly.

  python3 /content/duet/c3/c3_notebank.py [--R /content/drive/MyDrive/duet_colab_run]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, "/content/duet/c3")
import c3_lib as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--R", default="/content/drive/MyDrive/duet_colab_run")
a = ap.parse_args()
SR = 44100
SF = L.SF_MAIN
OUT = "/content/duet/c3/notebank"
WORK = "/content/duet/c3/work/notebank"
os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
STATUS = "/content/duet/c3/notebank_status.json"

# what the arranger emits (measured on every piano_cello MIDI of this run: piano 38..82 velocity 28..87, cello 36..55
# velocity 46..74) plus a margin of 4 semitones each way
PIANO = {"program": 0, "lo": 34, "hi": 86, "vels": [40, 60, 84], "hold": 2.4, "win": 3.0, "fade": 0.12, "step": 4.0,
         "cc7": 100}
CELLO = {"program": 42, "lo": 32, "hi": 60, "vels": [52, 72], "hold": 7.5, "win": 8.0, "fade": 0.30, "step": 9.5,
         "cc7": 84, "cc11": 100}


def status(**k):
    L.atomic_json(STATUS, {"time": L.now_iso(), **k})


def midi_file(path, prog, notes, cc7, cc11=None, cc91=0, pan=64):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(resolution=960, initial_tempo=120)
    inst = pretty_midi.Instrument(program=prog)
    for cc, v in ((7, cc7), (10, pan), (91, cc91), (93, 0)) + (((11, cc11),) if cc11 is not None else ()):
        inst.control_changes.append(pretty_midi.ControlChange(cc, v, 0.0))
    for (m, v, t0, t1) in notes:
        inst.notes.append(pretty_midi.Note(velocity=v, pitch=m, start=t0, end=t1))
    pm.instruments = [inst]
    pm.write(path)


def render(mid, wav, reverb=False):
    cmd = ["fluidsynth", "-ni", "-q", "-g", "0.5", "-r", str(SR), "-O", "float", "-T", "wav", "-F", wav,
           "-o", f"synth.reverb.active={1 if reverb else 0}", "-o", "synth.reverb.room-size=0.6",
           "-o", "synth.reverb.damp=0.45", "-o", "synth.reverb.width=0.9", "-o", "synth.reverb.level=0.6",
           "-o", "synth.chorus.active=0", "-o", "synth.polyphony=256", SF, mid]
    subprocess.run(cmd, check=True, capture_output=True, timeout=1200)
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    assert sr == SR
    return y


def slice_note(y, t0, spec):
    """Mono window starting at the measured onset (first sample above -40 dB of the note's peak, minus 1 ms)."""
    m = y.mean(1)
    a0 = int(round(t0 * SR))
    seg = m[a0:a0 + int(spec["step"] * SR)]
    pk = float(np.max(np.abs(seg))) if len(seg) else 0.0
    if pk <= 1e-6:
        return None, {"error": "silent"}
    idx = int(np.argmax(np.abs(seg) > pk * 10 ** (-40 / 20)))
    st = max(0, idx - int(0.001 * SR))
    n = int(spec["win"] * SR)
    x = seg[st:st + n].astype(np.float64)
    if len(x) < n:
        x = np.concatenate([x, np.zeros(n - len(x))])
    # tail level before the fade: RMS of the 100 ms before the fade vs the loudest 50 ms of the note
    f = int(spec["fade"] * SR)
    w = int(0.05 * SR)
    frames = np.sqrt(np.mean(x[:len(x) // w * w].reshape(-1, w) ** 2, 1))
    loud = float(frames.max())
    tail = float(np.sqrt(np.mean(x[n - f - int(0.1 * SR):n - f] ** 2)))
    x[n - f:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, f)))
    return x, {"onset_offset_ms": round(1000 * st / SR, 2), "onset_sample_in_file_ms": round(1000 * (idx - st) / SR, 2),
               "tail_before_fade_db": round(20 * np.log10(tail / loud + 1e-12), 1)}


def measure_pitch(x, midi, t0=0.1, t1=1.2):
    import librosa
    seg = x[int(t0 * SR):int(t1 * SR)].astype(np.float32)
    f_nom = 440.0 * 2 ** ((midi - 69) / 12)
    f0, vflag, _ = librosa.pyin(seg, fmin=max(25.0, f_nom / 2.2), fmax=min(4000.0, f_nom * 2.2), sr=SR,
                                frame_length=8192 if midi < 48 else 4096, hop_length=512)
    f = f0[np.isfinite(f0)]
    if not len(f):
        return None, None
    c = 1200 * np.log2(float(np.median(f)) / f_nom)
    return round(float(c), 1), round(float(np.mean(np.isfinite(f0))), 2)


t_start = time.time()
status(stage="render")
bank, raw = [], {}
for name, spec in (("piano", PIANO), ("cello", CELLO)):
    for v in spec["vels"]:
        notes, times = [], []
        t = 0.5
        for m in range(spec["lo"], spec["hi"] + 1):
            notes.append((m, v, t, t + spec["hold"]))
            times.append((m, t))
            t += spec["step"]
        mid = f"{WORK}/{name}_v{v}.mid"
        midi_file(mid, spec["program"], notes, spec["cc7"], spec.get("cc11"))
        y = render(mid, f"{WORK}/{name}_v{v}.wav")
        for m, t0 in times:
            x, info = slice_note(y, t0, spec)
            raw[(name, m, v)] = (x, info)
        status(stage="render", done=f"{name} v{v}", seconds=round(time.time() - t_start, 1))

# one common gain for the whole bank: the loudest peak -> -1 dBFS (relative levels between notes, velocities and
# instruments are kept exactly as FluidSynth made them, including CC7 piano 100 / cello 84 as in piano_cello)
peak = max(float(np.max(np.abs(x))) for x, _ in raw.values() if x is not None)
gain = 10 ** (-1.0 / 20) / peak
status(stage="check", gain_db=round(20 * np.log10(gain), 2))
problems = []
for (name, m, v), (x, info) in sorted(raw.items()):
    if x is None:
        problems.append(f"{name} {m} v{v}: silent")
        continue
    x = (x * gain).astype(np.float32)
    fn = f"{name}/{name}_{m:03d}_v{v:03d}.flac"
    os.makedirs(f"{OUT}/{name}", exist_ok=True)
    sf.write(f"{OUT}/{fn}", x, SR, format="FLAC", subtype="PCM_16")
    cents, voiced = measure_pitch(x, m)
    pk = 20 * np.log10(float(np.max(np.abs(x))) + 1e-12)
    e = {"instrument": name, "midi": m, "velocity": v, "file": fn, "seconds": round(len(x) / SR, 3),
         "peak_dbfs": round(pk, 2), "rms_dbfs_first_500ms": round(20 * np.log10(np.sqrt(np.mean(x[:SR // 2] ** 2)) + 1e-12), 2),
         "pitch_cents_vs_a440": cents, "pyin_voiced_share": voiced, **info}
    if cents is None or abs(cents) > 25:
        problems.append(f"{fn}: pitch {cents} cents")
    if pk > -0.9:
        problems.append(f"{fn}: peak {pk:.2f}")
    if info["onset_offset_ms"] > 50:
        problems.append(f"{fn}: onset {info['onset_offset_ms']} ms after the scheduled time")
    bank.append(e)

# measured curves: velocity -> level (piano C4, cello C3), cello CC11 -> level
status(stage="curves")
curves = {}
for name, spec, m in (("piano", PIANO, 60), ("cello", CELLO, 48)):
    vs = list(range(20, 128, 10)) + [127]
    notes = [(m, v, 0.5 + i * spec["step"], 0.5 + i * spec["step"] + spec["hold"]) for i, v in enumerate(vs)]
    mid = f"{WORK}/{name}_velcurve.mid"
    midi_file(mid, spec["program"], notes, spec["cc7"], spec.get("cc11"))
    y = render(mid, f"{WORK}/{name}_velcurve.wav")
    lv = []
    for i, v in enumerate(vs):
        x, _ = slice_note(y, 0.5 + i * spec["step"], spec)
        lv.append(round(float(20 * np.log10(np.sqrt(np.mean((x[:SR // 2] * gain) ** 2)) + 1e-12)), 2))
    curves[f"{name}_velocity_to_rms_dbfs_first_500ms_midi{m}"] = dict(zip([str(v) for v in vs], lv))
ccs = [40, 64, 84, 104, 127]
spec = CELLO
lv = []
for c in ccs:
    mid = f"{WORK}/cello_cc11_{c}.mid"
    midi_file(mid, 42, [(48, 72, 0.5, 0.5 + spec["hold"])], spec["cc7"], c)
    y = render(mid, f"{WORK}/cello_cc11_{c}.wav")
    x, _ = slice_note(y, 0.5, spec)
    lv.append(round(float(20 * np.log10(np.sqrt(np.mean((x[int(0.5 * SR):int(2.5 * SR)] * gain) ** 2)) + 1e-12)), 2))
curves["cello_cc11_to_rms_dbfs_midi48_v72"] = dict(zip([str(c) for c in ccs], lv))

# reference chord, dry, same gain: piano C3 + C4 E4 G4 at velocity 60, cello C2 at velocity 52 (CC11 100)
import pretty_midi  # noqa: E402
pm = pretty_midi.PrettyMIDI(resolution=960, initial_tempo=120)
pi = pretty_midi.Instrument(program=0)
ce = pretty_midi.Instrument(program=42)
for inst, cc7, cc11 in ((pi, 100, None), (ce, 84, 100)):
    for cc, v in ((7, cc7), (10, 64), (91, 0), (93, 0)) + (((11, cc11),) if cc11 else ()):
        inst.control_changes.append(pretty_midi.ControlChange(cc, v, 0.0))
for m in (48, 60, 64, 67):
    pi.notes.append(pretty_midi.Note(velocity=60, pitch=m, start=0.5, end=2.9))
ce.notes.append(pretty_midi.Note(velocity=52, pitch=36, start=0.5, end=2.9))
pm.instruments = [pi, ce]
pm.write(f"{WORK}/ref_chord.mid")
yref = render(f"{WORK}/ref_chord.mid", f"{WORK}/ref_chord.wav").mean(1)[int(0.5 * SR):int(3.5 * SR)] * gain
sf.write(f"{OUT}/ref_chord.flac", yref.astype(np.float32), SR, format="FLAC", subtype="PCM_16")
ref = {"file": "ref_chord.flac", "notes": "piano 48+60+64+67 velocity 60, cello 36 velocity 52, held 2.4 s, dry, bank gain",
       "lufs": round(L.lufs(yref), 2), "peak_dbfs": round(20 * np.log10(np.max(np.abs(yref)) + 1e-12), 2)}

# reverb impulse response of the piano_cello setting, estimated by regularised deconvolution: a dense piano cluster
# rendered with reverb on (CC91 = 127) and off; wet - dry = send * (dry * h) for FluidSynth's linear reverb
status(stage="reverb_ir")
notes = []
rng = np.random.default_rng(1)
for i in range(240):
    t0 = 0.3 + i * 0.05
    notes.append((int(rng.integers(36, 96)), int(rng.integers(50, 110)), t0, t0 + 0.08))
for rev, tag in ((127, "wet"), (0, "dry")):
    midi_file(f"{WORK}/ir_{tag}.mid", 0, notes, 100, None, cc91=rev)
yw = render(f"{WORK}/ir_wet.mid", f"{WORK}/ir_wet.wav", reverb=True)
yd = render(f"{WORK}/ir_dry.mid", f"{WORK}/ir_dry.wav", reverb=False)
n = min(len(yw), len(yd))
D = np.fft.rfft(yd[:n].mean(1), 2 * n)
ir = []
for ch in range(2):
    W = np.fft.rfft(yw[:n, ch] - yd[:n, ch], 2 * n)
    H = W * np.conj(D) / (np.abs(D) ** 2 + 1e-3 * np.mean(np.abs(D) ** 2))
    h = np.fft.irfft(H, 2 * n)[:int(4.0 * SR)]
    ir.append(h)
ir = np.stack(ir, 1)
ir_peak = float(np.max(np.abs(ir)))
sf.write(f"{OUT}/reverb_ir_cc91_127.flac", (ir / ir_peak * 0.5).astype(np.float32), SR, format="FLAC", subtype="PCM_16")
# check the estimate: re-apply to the dry render and compare with the real wet render (error energy, dB)
from scipy import signal  # noqa: E402
pred = np.stack([signal.fftconvolve(yd[:n].mean(1), ir[:, c])[:n] for c in range(2)], 1) + yd[:n]
err = 10 * np.log10(np.sum((pred - yw[:n]) ** 2) / np.sum((yw[:n] - yd[:n]) ** 2))

# render facts that piano_cello used (from c3_lib), for the Mac renderer to imitate
renders = {}
for sid in ("frost_dreamers", "makemi_scarborough_fair"):
    try:
        r = json.load(open(f"{a.R}/accompaniment/{sid}/render.json"))
        renders[sid] = {k: r.get(k) for k in ("eq_toward_bass_plus_other_db", "loudness_lufs", "target_lufs", "loudness_rule")}
    except Exception:
        pass
size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(OUT) for f in fs)
nb = {
    "schema": 1, "created": L.now_iso(), "sr": SR, "channels": 1, "format": "FLAC 16-bit", "tuning": "A = 440 Hz, no pitch bend",
    "soundfont": "MuseScore_General_Full.sf3 (MuseScore General SoundFont, S. Christian Collins; MIT licence, per the Debian package copyright file)",
    "synth": "FluidSynth 2.3.4, -g 0.5, float output, polyphony 256, chorus off, reverb OFF for every note file",
    "license": "Note samples rendered from MuseScore General SoundFont (MIT licence) with FluidSynth (LGPL-2.1); free to use with attribution to the SoundFont.",
    "ranges": {"piano": [PIANO["lo"], PIANO["hi"]], "cello": [CELLO["lo"], CELLO["hi"]],
               "why": "what C3's arranger emitted in every piano_cello render of this run (piano 38..82, velocity 28..87; "
                      "cello 36..55, velocity 46..74; orig, night and cover keys) plus 4 semitones each way"},
    "instruments": {
        "piano": {"gm_program": 0, "cc7": 100, "pan": "centre, stereo summed to mono", "velocities": PIANO["vels"],
                  "note_held_s": PIANO["hold"], "file_seconds": PIANO["win"], "end_fade_s": PIANO["fade"]},
        "cello": {"gm_program": 42, "cc7": 84, "cc11": 100, "velocities": CELLO["vels"], "note_held_s": CELLO["hold"],
                  "file_seconds": CELLO["win"], "end_fade_s": CELLO["fade"]}},
    "gain": {"common_gain_db": round(20 * np.log10(gain), 2),
             "rule": "one gain for the whole bank (loudest peak of any file -> -1 dBFS); levels between notes, velocities "
                     "and the two instruments are as FluidSynth made them, so files can be summed as they are"},
    "dynamics": {
        "how_c3_maps_dynamics": ("arranger velocities (c3_lib.arrange): piano base = 46 + 26 x section energy (night 38 + 18 x e), "
                                 "e = mix level per beat scaled 10th..90th percentile to 0..1; left hand base + 6, right hand "
                                 "base - 6 (offbeat eighths a further -4), + N(0, 3..4) noise, clipped 12..112. Cello velocity "
                                 "52 + 22 x e (night 46 + 14 x e) with a CC11 swell per note: 64 -> 104 at 45 % of the note -> 76 "
                                 "at the end (11 points)."),
        "layer_choice_for_the_mac": ("nearest rendered velocity layer, then scale by the measured velocity curve below "
                                     "(level(v) - level(layer)); for the cello swell use the CC11 curve below"),
        "curves": curves},
    "after_fluidsynth_in_piano_cello": {
        "reverb": {"engine": "FluidSynth built-in (Freeverb type): room-size 0.6, damp 0.45, width 0.9, level 0.6; send CC91 "
                             "piano 50, cello 64 (night: room 0.72, level 0.75, CC91 +20)",
                   "impulse_response": "reverb_ir_cc91_127.flac (stereo, 4 s, scaled to peak 0.5; true peak before scaling "
                                       f"{ir_peak:.4f}): estimated by regularised deconvolution of a wet vs dry render at CC91 127",
                   "ir_scale_to_unity": round(ir_peak / 0.5, 6),
                   "ir_check_residual_db": round(float(err), 1),
                   "how_to_apply": "wet = dry_send * IR * ir_scale_to_unity * (CC91 / 127) (approximately: FluidSynth's send "
                                   "curve is not measured here), added to the dry signal"},
        "eq": "half-way band match toward bass+other: per-band gains (dB, bands 20-150-400-1000-2500-6000-16000 Hz) per song below; "
              "zero-phase FFT gain curve on log frequency. Skip it for a live melody (there is no bass+other to match).",
        "eq_and_loudness_per_song": renders,
        "pitch_bend": "the recording's measured tuning (Dreamers -0.43 semitone); a live melody needs its own or none",
        "night": "warm tilt: low shelf +1.5 dB @ 250 Hz, high shelf -3 dB @ 5 kHz (RBJ biquads)",
        "loudness": "piano_cello integrated loudness matched to bass+other (unaccompanied: vocal - 6.32 LU); the bundle then sets "
                    "each timebase's (vocal + piano_cello) to one loudness"},
    "reference_chord": ref,
    "checks": {"files": len(bank), "problems": problems,
               "rules": "onset: first sample above -40 dB of the note peak, the file starts 1 ms before it; pitch: pyin "
                        "median 0.1..1.2 s vs A440 nominal, tolerance 25 cents; peak <= -1 dBFS; tail level before the end fade "
                        "reported per file (tail_before_fade_db)",
               "pitch_cents_abs_max": max(abs(e["pitch_cents_vs_a440"]) for e in bank if e["pitch_cents_vs_a440"] is not None),
               "onset_offset_ms_max": max(e["onset_offset_ms"] for e in bank),
               "tail_before_fade_db_max": max(e["tail_before_fade_db"] for e in bank)},
    "total_bytes": size,
    "notes": bank,
}
nb = json.loads(json.dumps(nb, default=float))      # numpy scalars -> plain floats
L.atomic_json(f"{OUT}/notebank.json", nb)
# publish to Drive: temp dir, DONE last, swap
dst = f"{a.R}/notebank"
tmp = f"{a.R}/notebank.tmp"
if os.path.exists(tmp):
    shutil.rmtree(tmp)
shutil.copytree(OUT, tmp)
L.atomic_json(f"{tmp}/DONE", {"time": L.now_iso(), "files": len(bank)})
if os.path.exists(dst):
    os.rename(dst, f"{a.R}/_old_exports/notebank_{int(time.time())}")
os.rename(tmp, dst)
status(stage="done", files=len(bank), bytes=size, problems=problems[:30], seconds=round(time.time() - t_start, 1))
