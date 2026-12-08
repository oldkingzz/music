"""Duet fast path: one warm process on a Colab GPU VM that turns two short recordings into a playable library song.

  song 1 (the tune)   -> Demucs htdemucs -> vocals / drums / bass / other
  song 2 (the voice)  -> Demucs htdemucs -> its vocals: the reference voice (the loudest 25 s)
  in parallel:  Seed-VC sings song 1's vocal line in song 2's voice (c2_vc_lib: convert, align, loudness)
                the project's HMM chords -> piano + cello, FluidSynth (c3_lib.accompaniment_stage)
  -> jobs/<id>/out.tar: bundle.json + FLAC files in the songs/library/<id>/ layout of the Mac panel.

Run inside the Seed-VC environment, from its folder (c2_vc_lib needs that):
  cd /content/duet/seed-vc && nohup /content/duet/svenv/bin/python /content/duet/fast_worker.py > /content/duet/logs/fast_worker.log 2>&1 &
A job is a folder /content/duet/jobs/<id>/ holding s1.wav, s2.wav and job.json {"id", "steps", "title"}; the worker
starts when GO appears and ends with DONE or FAILED (text = the reason). stage.txt says what it is doing now.
Models stay loaded between jobs. Nothing here needs Google Drive.
"""
import json
import os
import sys
import tarfile
import threading
import time
import traceback

sys.path.insert(0, "/content/duet")
sys.path.insert(0, "/content/duet/c3")
import numpy as np
import soundfile as sf
import torch

import c2_vc_lib as V          # chdirs into seed-vc

JOBS = "/content/duet/jobs"
SR = 44100
REF_MAX_S = 25.0               # Seed-VC uses at most this much of the reference
PIANO_UNDER_VOICE_DB = 7.0     # harmony mode: the piano + cello sits this far under the sung line (RMS)
PAIR_PEAK_DB = -1.5            # any vocal + any accompaniment, summed, peaks below this
os.makedirs(JOBS, exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stage(job, text):
    with open(f"{job}/stage.tmp", "w") as f:
        f.write(text)
    os.replace(f"{job}/stage.tmp", f"{job}/stage.txt")
    log("stage", os.path.basename(job), text)


# ------------------------------------------------------------------------------------------------ models (once)
t0 = time.time()
M = V.load(fp16=True)
from demucs.apply import apply_model      # noqa: E402
from demucs.pretrained import get_model   # noqa: E402

DM = get_model("htdemucs").cuda().eval()
import c3_lib as L3                       # noqa: E402
import librosa                            # noqa: E402
try:
    import fast_harmony as H              # noqa: E402
except Exception as _e:                   # noqa: BLE001 - the two-song path works without it
    H = None
    print("fast_harmony not available:", _e, flush=True)

L3.engine()
log("models loaded in %.1f s" % (time.time() - t0), torch.cuda.get_device_name(0))


def separate(x44):
    """x44: float32 mono or stereo at 44.1 kHz -> {name: float32 [n, 2]} (drums, bass, other, vocals)."""
    y = L3.stereo(x44).T                                  # [2, n]
    wav = torch.from_numpy(np.ascontiguousarray(y)).cuda()
    ref = wav.mean(0)
    mu, sd = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        out = apply_model(DM, ((wav - mu) / sd)[None], device="cuda", shifts=0, split=True, overlap=0.25)[0]
    out = (out * sd + mu).float().cpu().numpy()           # [4, 2, n]
    return {name: out[i].T.copy() for i, name in enumerate(DM.sources)}


def read44(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR).astype(np.float32)
    return x, sr


def loudest_window(x, secs):
    n = int(secs * SR)
    if len(x) <= n:
        return x
    e = np.cumsum(np.concatenate([[0.0], x.astype(np.float64) ** 2]))
    hop = SR // 4
    starts = np.arange(0, len(x) - n, hop)
    k = int(np.argmax(e[starts + n] - e[starts]))
    return x[starts[k]: starts[k] + n]


def warm_up():
    """One tiny conversion and one tiny separation so the first real job pays no start-up cost."""
    t = np.arange(SR * 4) / SR
    x = (0.1 * np.sin(2 * np.pi * 220 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    separate(x)
    V.convert(x, x, semitones=0, steps=4)
    torch.cuda.synchronize()


def flac(path, y, mono):
    y = np.asarray(y, dtype=np.float32)
    y = L3.mono(y) if mono else L3.stereo(y)
    sf.write(path, np.clip(y, -1.0, 1.0), SR, format="FLAC", subtype="PCM_16")


def process(job):
    T, t_all = {}, time.time()
    cfg = json.load(open(f"{job}/job.json"))
    sid, steps = cfg["id"], int(cfg.get("steps", 10))
    if cfg.get("mode") == "harmony":
        return process_harmony(job, cfg)
    # ---- 1/3 split
    stage(job, "1/3 SPLIT")
    t = time.time()
    s1, sr1 = read44(f"{job}/s1.wav")
    s2, sr2 = read44(f"{job}/s2.wav")
    N = len(s1)
    st1 = separate(s1)
    st2 = separate(s2)
    torch.cuda.synchronize()
    T["split_s"] = round(time.time() - t, 2)
    voc = L3.mono(st1["vocals"])
    ref_full = L3.mono(st2["vocals"])
    ref = loudest_window(ref_full, REF_MAX_S)
    nod = st1["bass"] + st1["other"]
    band = nod + st1["drums"]
    unacc = L3.rms_db(nod) < L3.rms_db(st1["vocals"]) - 30
    R = f"{job}/R"
    ex = f"{R}/stems/{sid}/excerpt"
    os.makedirs(ex, exist_ok=True)
    L3.write_wav(f"{ex}/mix.wav", L3.stereo(s1))
    for k in ("vocals", "bass", "other"):
        L3.write_wav(f"{ex}/{k}.wav", st1[k])
    json.dump({"songs": [{"id": sid, "unaccompanied": bool(unacc)}]}, open(f"{R}/stems/manifest.json", "w"))

    # ---- 2/3 voice (GPU) and 3/3 piano (CPU) side by side
    acc = {}

    def acc_job():
        t_ = time.time()
        try:
            acc["an"], acc["met"] = L3.accompaniment_stage(R, sid, work_root=f"{job}/work")
        except Exception:                                  # noqa: BLE001 - the song still plays without the piano
            acc["error"] = traceback.format_exc()[-1500:]
        acc["s"] = round(time.time() - t_, 2)

    th = threading.Thread(target=acc_job, daemon=True)
    th.start()
    stage(job, "2/3 VOICE")
    t = time.time()
    f_src, f_ref = V.median_f0(voc)[0], V.median_f0(ref)[0]
    ks = V.pick_octave(f_src, f_ref)
    out, vm = V.process_one(voc, ref, N, ks, steps, 0.7)
    T["voice_s"] = round(time.time() - t, 2)
    t = time.time()
    f0 = V.f0_compare(voc, out, ks)
    T["voice_check_s"] = round(time.time() - t, 2)
    stage(job, "3/3 PIANO")
    th.join()
    T["piano_s"] = acc.get("s")

    # ---- levels and files
    t = time.time()
    v_orig = voc
    v_new = L3.fit(out, N)
    accs = {}
    if "error" not in acc:
        accs["piano_cello"] = L3.fit(L3.read(f"{R}/accompaniment/{sid}/piano_cello.wav"), N)
    if not unacc:
        accs["nodrums"] = nod
        accs["orig"] = band
    worst = 0.0
    for v in (v_orig, v_new):
        for a in accs.values():
            worst = max(worst, float(np.max(np.abs(L3.stereo(v) + a))))
        worst = max(worst, float(np.max(np.abs(v))))
    gain = min(1.0, L3.db(PAIR_PEAK_DB) / worst) if worst > 0 else 1.0
    od = f"{job}/out/audio/{sid}/orig"
    os.makedirs(od, exist_ok=True)
    flac(f"{od}/vocal_orig.flac", v_orig * gain, True)
    flac(f"{od}/vocal_s2.flac", v_new * gain, True)
    for k, a in accs.items():
        flac(f"{od}/acc_{k}.flac", a * gain, False)
    an = acc.get("an") or {}
    within = f0.get("f0_within_50c_ratio")
    labels = {"piano_cello": ("钢琴 + 大提琴", "Piano and cello"), "nodrums": ("原伴奏（去鼓）", "Original backing, no drums"),
              "orig": ("原伴奏", "Original backing")}
    song = {
        "id": sid, "title": cfg.get("title") or "Live take", "title_ascii": (cfg.get("title_ascii") or "LIVE S1+S2")[:21],
        "artist": "recorded live on the board", "origin": "live", "bpm": an.get("bpm"), "key": an.get("key"),
        "unaccompanied": bool(unacc),
        "timebases": [{
            "id": "orig", "label_zh": "原速原调", "label_en": "Original tempo and key", "tempo_ratio": 1.0, "semitones": 0,
            "frames": int(N), "duration_s": round(N / SR, 3), "gain_db": round(20 * np.log10(gain), 2),
            "vocals": [
                {"id": "orig", "kind": "original", "label_zh": "第 1 首的原唱", "label_en": "Song 1 singer",
                 "file": f"audio/{sid}/orig/vocal_orig.flac"},
                {"id": "s2", "kind": "converted", "label_zh": "第 2 首的嗓子", "label_en": "Song 2 voice",
                 "model": "seed-vc", "ref": "song 2 vocals (Demucs), loudest 25 s", "octave_shift": int(ks),
                 "steps": steps, "checked": False,
                 "metrics": {"f0_within_50c_ratio": within, "f0_median_abs_cents": f0.get("f0_median_abs_cents"),
                             "offset_ms_corrected": vm.get("offset_ms_corrected")},
                 "file": f"audio/{sid}/orig/vocal_s2.flac"}],
            "accompaniments": [{"id": k, "kind": "rendered" if k == "piano_cello" else "separated", "aligned": True,
                                "label_zh": labels[k][0], "label_en": labels[k][1],
                                "file": f"audio/{sid}/orig/acc_{k}.flac"} for k in accs],
        }],
    }
    if not accs:      # no backing at all (a cappella and the piano failed): the validator wants one, give silence
        flac(f"{od}/acc_silence.flac", np.zeros((N, 2), np.float32), False)
        song["timebases"][0]["accompaniments"] = [{"id": "silence", "kind": "none", "aligned": True, "label_zh": "无伴奏",
                                                   "label_en": "No backing", "file": f"audio/{sid}/orig/acc_silence.flac"}]
    T["files_s"] = round(time.time() - t, 2)
    T["total_s"] = round(time.time() - t_all, 2)
    bundle = {"schema": 1, "revision": 1, "created": L3.now_iso(), "source": "colab-fast", "sr": SR, "songs": [song],
              "models": ["htdemucs", "seed-vc (zero-shot, %d steps, fp16)" % steps, "duet-hmm chords + fluidsynth"],
              "notes_zh": ["现场录的两段，自动生成，没有人工检查。音高吻合度 %s（库里的歌要求 0.90）。" % within],
              "notes_en": ["Two takes recorded live, generated automatically, unchecked. Pitch agreement %s (library songs need 0.90)." % within],
              "fast": {"timing": T, "input_sr": [sr1, sr2], "seconds": [round(len(s1) / SR, 2), round(len(s2) / SR, 2)],
                       "ref_seconds": round(len(ref) / SR, 2), "piano_error": acc.get("error"), "f0": {k: v for k, v in f0.items() if k != "method"},
                       "chords": (an.get("chords") or [])[:64] if isinstance(an.get("chords"), list) else None}}
    json.dump(bundle, open(f"{job}/out/bundle.json", "w"), ensure_ascii=False, indent=1)
    with tarfile.open(f"{job}/out.tmp.tar", "w") as tf:
        tf.add(f"{job}/out", arcname=sid)
    os.replace(f"{job}/out.tmp.tar", f"{job}/out.tar")
    json.dump(T, open(f"{job}/timing.json", "w"))
    return T


def process_harmony(job, cfg):
    """One recording (a sung line): her voice, a harmony voice made from it, piano + cello. No second song."""
    if H is None:
        raise RuntimeError("fast_harmony.py is not on the VM")
    import importlib
    importlib.reload(H)                                    # a newer fast_harmony.py takes effect without a restart
    T, t_all = {}, time.time()
    sid = cfg["id"]
    stage(job, "1/3 SPLIT")
    t = time.time()
    s1, sr1 = read44(f"{job}/s1.wav")
    N = len(s1)
    st1 = separate(s1)
    torch.cuda.synchronize()
    T["split_s"] = round(time.time() - t, 2)
    voc = L3.mono(st1["vocals"])
    nod = st1["bass"] + st1["other"]
    band = nod + st1["drums"]
    unacc = L3.rms_db(nod) < L3.rms_db(st1["vocals"]) - 30
    if unacc:
        voc = L3.mono(L3.stereo(s1))                       # nothing but a voice: keep the recording itself
    R = f"{job}/R"
    ex = f"{R}/stems/{sid}/excerpt"
    os.makedirs(ex, exist_ok=True)
    L3.write_wav(f"{ex}/mix.wav", L3.stereo(s1))
    L3.write_wav(f"{ex}/vocals.wav", L3.stereo(voc))
    for k in ("bass", "other"):
        L3.write_wav(f"{ex}/{k}.wav", st1[k])
    json.dump({"songs": [{"id": sid, "unaccompanied": bool(unacc)}]}, open(f"{R}/stems/manifest.json", "w"))
    stage(job, "2/3 KEY")
    t = time.time()
    an, an_err = None, None
    try:
        an = L3.analyse(R, sid)
        os.makedirs(f"{R}/accompaniment/{sid}", exist_ok=True)
        L3.atomic_json(f"{R}/accompaniment/{sid}/analysis.json", an)
    except Exception:                                      # noqa: BLE001 - the harmony still works from the sung notes
        an_err = traceback.format_exc()[-1500:]
    T["key_s"] = round(time.time() - t, 2)
    acc = {}

    def acc_job():
        t_ = time.time()
        try:
            if an is None:
                raise RuntimeError("no analysis: " + (an_err or "")[-300:])
            acc["an"], acc["met"] = L3.accompaniment_stage(R, sid, work_root=f"{job}/work")
        except Exception:                                  # noqa: BLE001
            acc["error"] = traceback.format_exc()[-1500:]
        acc["s"] = round(time.time() - t_, 2)

    th = threading.Thread(target=acc_job, daemon=True)
    th.start()
    stage(job, "3/3 HARMONY")
    t = time.time()
    harm, hinfo = H.make(voc, an, V.f0_track(voc))
    T["harmony_s"] = round(time.time() - t, 2)
    th.join()
    T["piano_s"] = acc.get("s")
    t = time.time()
    harm_st = L3.stereo(harm)
    accs = {"harmony": harm_st}
    if "error" not in acc:
        piano = L3.fit(L3.read(f"{R}/accompaniment/{sid}/piano_cello.wav"), N)
        # c3 matches the piano to bass + other. In a sung take those stems hold only leakage (11-29: 19 dB under the
        # voice), so the piano came out 17 dB under her and could not be heard: set it against the voice instead.
        piano = piano * L3.db((L3.rms_db(voc) - PIANO_UNDER_VOICE_DB) - L3.rms_db(piano))
        accs["harmony_piano"] = harm_st + piano
        accs["piano_cello"] = piano
    if not unacc:
        accs["harmony_band"] = harm_st + band
        accs["orig"] = band
    worst = max([float(np.max(np.abs(voc)))] + [float(np.max(np.abs(L3.stereo(voc) + a))) for a in accs.values()])
    gain = min(1.0, L3.db(PAIR_PEAK_DB) / worst) if worst > 0 else 1.0
    od = f"{job}/out/audio/{sid}/orig"
    os.makedirs(od, exist_ok=True)
    flac(f"{od}/vocal_orig.flac", voc * gain, True)
    for k, a in accs.items():
        flac(f"{od}/acc_{k}.flac", a * gain, False)
    labels = {"harmony": ("加和声（用你自己的声音）", "Harmony voice (made from your own voice)"),
              "harmony_piano": ("和声 + 钢琴大提琴", "Harmony voice + piano and cello"),
              "piano_cello": ("钢琴 + 大提琴", "Piano and cello"),
              "harmony_band": ("和声 + 原伴奏", "Harmony voice + original backing"), "orig": ("原伴奏", "Original backing")}
    song = {
        "id": sid, "title": cfg.get("title") or "Live take", "title_ascii": (cfg.get("title_ascii") or "LIVE HARMONY")[:21],
        "artist": "recorded live on the board", "origin": "live", "bpm": (an or {}).get("bpm"), "key": (an or {}).get("key"),
        "unaccompanied": bool(unacc),
        "timebases": [{
            "id": "orig", "label_zh": "原速原调", "label_en": "Original tempo and key", "tempo_ratio": 1.0, "semitones": 0,
            "frames": int(N), "duration_s": round(N / SR, 3), "gain_db": round(20 * np.log10(gain), 2),
            "vocals": [{"id": "orig", "kind": "original", "label_zh": "你唱的", "label_en": "Your voice",
                        "file": f"audio/{sid}/orig/vocal_orig.flac"}],
            "accompaniments": [{"id": k, "kind": "rendered", "aligned": True, "label_zh": labels[k][0], "label_en": labels[k][1],
                                "file": f"audio/{sid}/orig/acc_{k}.flac"} for k in accs],
        }],
    }
    T["files_s"] = round(time.time() - t, 2)
    T["total_s"] = round(time.time() - t_all, 2)
    bundle = {"schema": 1, "revision": 1, "created": L3.now_iso(), "source": "colab-fast-harmony", "sr": SR, "songs": [song],
              "models": ["htdemucs", "rmvpe f0", "duet-hmm chords + fluidsynth", "WORLD vocoder (pyworld)"],
              "notes_zh": ["现场录的一段，事后生成的和声（不是实时），没有人工检查。"],
              "notes_en": ["One take recorded live; the harmony was generated afterwards (not in real time), unchecked."],
              "fast": {"mode": "harmony", "timing": T, "input_sr": [sr1], "seconds": [round(N / SR, 2)], "harmony": hinfo,
                       "piano_error": acc.get("error"), "analysis_error": an_err}}
    json.dump(bundle, open(f"{job}/out/bundle.json", "w"), ensure_ascii=False, indent=1)
    with tarfile.open(f"{job}/out.tmp.tar", "w") as tf:
        tf.add(f"{job}/out", arcname=sid)
    os.replace(f"{job}/out.tmp.tar", f"{job}/out.tar")
    json.dump(T, open(f"{job}/timing.json", "w"))
    return T


def main():
    warm_up()
    log("READY")
    open(f"{JOBS}/READY", "w").write(time.strftime("%H:%M:%S"))
    while True:
        open(f"{JOBS}/HEARTBEAT", "w").write(str(time.time()))
        todo = [d for d in sorted(os.listdir(JOBS)) if os.path.exists(f"{JOBS}/{d}/GO")
                and not os.path.exists(f"{JOBS}/{d}/DONE") and not os.path.exists(f"{JOBS}/{d}/FAILED")]
        if not todo:
            time.sleep(0.1)
            continue
        job = f"{JOBS}/{todo[0]}"
        try:
            T = process(job)
            stage(job, "DONE")
            open(f"{job}/DONE", "w").write(json.dumps(T))
            log("done", todo[0], json.dumps(T))
        except Exception:                                  # noqa: BLE001
            err = traceback.format_exc()
            log("FAILED", todo[0], err)
            open(f"{job}/FAILED", "w").write(err[-3000:])


if __name__ == "__main__":
    main()
