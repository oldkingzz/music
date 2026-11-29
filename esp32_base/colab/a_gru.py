"""Agent A: the experimental BiGRU's chords voiced by the project's arranger, a third backing `gru_piano_cello` for the
POP909 library songs, and measurements on the RENDERED notes (OVERNIGHT, follow-up job).

Nothing here touches the product. The BiGRU is R/pop909/models/seq_bigru_best.pt (24 chords = 12 roots x maj/min,
relative to the key v1_analyze finds in the WHOLE melody, as in the experiment).
"""
import json
import math
import os

import numpy as np

import a_lib as L
from duet_host import verify_render as vr

GRID_S = 0.02
GUARDS = ("none", "always", "lowconf")
LOWCONF_THR = (0.4, 0.5, 0.6)
GRU_ID = "gru_piano_cello"


# ------------------------------------------------------------------------------------------------ model
def load_net(path):
    import torch
    torch.set_num_threads(1)
    nn = torch.nn

    class Net(nn.Module):                               # the same layers as a_driver.Seq.Net
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(29, 64)
            self.gru = nn.GRU(64, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
            self.out = nn.Linear(128, 24)

        def forward(self, x):
            h, _ = self.gru(torch.relu(self.inp(x)))
            return self.out(h)
    net = Net()
    net.load_state_dict(torch.load(path, weights_only=False))
    net.eval()
    return net


def gru_probs(net, song):
    """Per-beat softmax (K x 24) over the whole song, key from the whole melody (song['tonic_est'])."""
    import torch
    x = torch.from_numpy(L.features(song, song["tonic_est"], song["melody"])[None])
    with torch.no_grad():
        return torch.softmax(net(x)[0], -1).numpy()


# ------------------------------------------------------------------------------------------------ excerpt
def excerpt(song_full, t0, t1, pop):
    """What render_midi_song used for this excerpt: beat grid, melody, dataset piano, beat offset into the song."""
    sid = song_full["sid"]
    beats = song_full["bt"][:-1]
    bt = [b - t0 for b in beats if t0 - 1e-6 <= b <= t1 + 1e-6]
    k0 = next(i for i, b in enumerate(beats) if b >= t0 - 1e-6)
    tr = vr.midi_tracks(os.path.join(pop, sid, f"{sid}.mid"))
    mel = vr._window(tr["MELODY"]["notes"], t0, t1)
    ptr = tr.get("PIANO", {"notes": [], "pedal": []})
    pno = vr._pedal_extend(vr._window(ptr["notes"], t0, t1), [(t - t0, d) for t, d in ptr["pedal"]], 0.0,
                           t1 - t0 + vr.LIB_TAIL_S)
    K = len(bt) - 1
    return {"bt": bt, "k0": k0, "K": K, "mel": mel, "pno": pno, "ann": song_full["ann"][k0:k0 + K]}


def evidence(melody, root, t0, t1):
    M3, m3 = (root + 4) % 12, (root + 3) % 12

    def sung(pc):
        return sum(max(0.0, min(t1, n["off"]) - max(t0, n["on"])) for n in melody if n["midi"] % 12 == pc)
    vM, vm = sung(M3), sung(m3)
    return ("major" if vM >= vr.VOCAL_MIN_S and vM >= vr.VOCAL_RATIO * vm else
            "minor" if vm >= vr.VOCAL_MIN_S and vm >= vr.VOCAL_RATIO * vM else "unclear")


def gru_segments(probs_ex, bt, mel, tonic, guard="none", thr=0.5, semitones=0):
    """Segments for vr.arrange from the BiGRU's per-beat argmax. guard: 'none' = the model's quality; 'always' = the
    c3 third-evidence rule (melody decides, else root + fifth); 'lowconf' = the rule only where the model's mean
    probability over the chord is below thr."""
    st = probs_ex.argmax(1)
    K = len(st)
    out = []
    k = 0
    while k < K:
        e = k + 1
        while e < K and st[e] == st[k]:
            e += 1
        s = int(st[k])
        root = (tonic + s // 2 + semitones) % 12
        q = "major" if s % 2 == 0 else "minor"
        conf = float(probs_ex[k:e, s].mean())
        ev = evidence(mel, root, bt[k], bt[e])
        if guard == "none" or (guard == "lowconf" and conf >= thr):
            third = q
        else:
            third = ev if ev != "unclear" else "open"
        name = vr.PC[root] + ("" if third == "major" else "m" if third == "minor" else "5")
        out.append({"k0": k, "k1": e - 1, "z": s, "tonic": tonic, "t": float(bt[k]), "dur": float(bt[e] - bt[k]),
                    "root": root, "third": third, "model_quality": q, "confidence": round(conf, 3),
                    "melody_evidence": ev, "name": name, "label": name})
        k = e
    return out, [int(v) for v in st]


def hmm_events(ex):
    """The HMM backing exactly as render_midi_song made it (same functions, seed 0)."""
    sk, z, tension = vr.harmony_on_grid(ex["mel"], ex["bt"], M=4)
    tonic = int(sk["tonic"])
    segs = vr.third_guard(vr.segments_of(ex["bt"], z, tonic), ex["mel"])
    ev = vr.arrange(ex["bt"], z, tension, ex["mel"], tonic, segs, seed=0)
    return ev, segs, z, tension, tonic


def gru_events(ex, probs_ex, tonic, tension, guard, thr, semitones=0, scale=1.0):
    bt = [b * scale for b in ex["bt"]]
    mel = [dict(n, on=n["on"] * scale, off=n["off"] * scale, midi=n["midi"] + semitones) for n in ex["mel"]]
    segs, st = gru_segments(probs_ex, bt, mel, (tonic) % 12, guard, thr, semitones)
    ev = vr.arrange(bt, st, tension, mel, (tonic + semitones) % 12, segs, seed=0)
    return ev, segs, st


# ------------------------------------------------------------------------------------------------ rendered-note metrics
def sounding(events, tail=1.0):
    """(on, off, midi) of what the backing really sounds: piano until its pedal lift (or + tail after the last
    chord), cello until note-off, the dataset piano until its pedal-extended end."""
    out = []
    for e in events:
        rel = e.get("release")
        off = rel if rel is not None else e["end"] + tail
        out.append((e["t"], max(off, e["t"] + 0.03), e["midi"]))
    return out


def piano_sounding(pno):
    return [(n["on"], max(n["sound_end"], n["on"] + 0.03), n["midi"]) for n in pno]


def rendered_metrics(mel, notes, bt, ann, t_end):
    """clash: share of melody time while a sounding backing note is a semitone (or a major seventh / minor ninth by
    pitch class) from the melody note. bass_root: share of annotated beats whose lowest sounding backing note at the
    beat's middle has the annotated root's pitch class."""
    n = int(math.ceil(t_end / GRID_S)) + 2
    mask = np.zeros(n, dtype=np.int32)
    low = np.full(n, 999, dtype=np.int32)
    for on, off, m in notes:
        a, b = max(0, int(on / GRID_S)), min(n, int(off / GRID_S) + 1)
        if b > a:
            mask[a:b] |= 1 << (m % 12)
            low[a:b] = np.minimum(low[a:b], m)
    tot = cl = 0
    for nt in mel:
        a, b = max(0, int(nt["on"] / GRID_S)), min(n, int(nt["off"] / GRID_S))
        if b <= a:
            continue
        pc = nt["midi"] % 12
        bad = (1 << ((pc + 1) % 12)) | (1 << ((pc - 1) % 12))
        seg = mask[a:b]
        tot += b - a
        cl += int(np.count_nonzero(seg & bad))
    hit = cnt = 0
    for k in range(len(bt) - 1):
        r = ann[k][0] if k < len(ann) else None
        if r is None:
            continue
        i = min(n - 1, int(0.5 * (bt[k] + bt[k + 1]) / GRID_S))
        cnt += 1
        hit += int(bool(low[i] < 999 and low[i] % 12 == r))
    return {"clash_time": cl, "melody_time": tot, "clash": round(cl / tot, 4) if tot else None,
            "bass_hits": hit, "beats": cnt, "bass_root": round(hit / cnt, 4) if cnt else None}


def chord_root_agreement(roots, ann):
    n = s = 0
    for r, a in zip(roots, ann):
        if a[0] is None:
            continue
        n += 1
        s += r == a[0]
    return round(s / n, 4) if n else None


def pooled(rows, key):
    ct = sum(r[key]["clash_time"] for r in rows)
    mt = sum(r[key]["melody_time"] for r in rows)
    bh = sum(r[key]["bass_hits"] for r in rows)
    bb = sum(r[key]["beats"] for r in rows)
    return {"clash": round(ct / mt, 4) if mt else None, "bass_root": round(bh / bb, 4) if bb else None,
            "songs": len(rows)}


def compare_song(ex, probs_ex, tonic_full, guard, thr):
    """Per-song numbers on the excerpt: HMM backing, BiGRU backing (this guard), the dataset's piano."""
    t_end = ex["bt"][-1] + vr.LIB_TAIL_S
    hev, hsegs, z, tension, tonic_h = hmm_events(ex)
    gev, gsegs, st = gru_events(ex, probs_ex, tonic_full, tension, guard, thr)
    h = rendered_metrics(ex["mel"], sounding(hev), ex["bt"], ex["ann"], t_end)
    g = rendered_metrics(ex["mel"], sounding(gev), ex["bt"], ex["ann"], t_end)
    d = rendered_metrics(ex["mel"], piano_sounding(ex["pno"]), ex["bt"], ex["ann"], t_end)
    from duet_host.v1_theory import MAJOR
    h_roots = [(tonic_h + MAJOR[v]) % 12 for v in z]
    g_roots = [(tonic_full + s // 2) % 12 for s in st]
    return {"hmm": h, "gru": g, "dataset_piano": d,
            "chord_root_agreement": {"hmm": chord_root_agreement(h_roots, ex["ann"]),
                                     "gru": chord_root_agreement(g_roots, ex["ann"])}}, gev, gsegs, tension


# ------------------------------------------------------------------------------------------------ the third backing
def add_gru_backing(folder, song_full, probs, pop, bank, guard, thr, split_label, write_preview):
    """Add gru_piano_cello to every timebase of a finished library folder (Drive), atomically; returns the numbers."""
    import soundfile as sf
    sj = os.path.join(folder, "song.json")
    entry = json.load(open(sj, encoding="utf-8"))
    t0, t1 = entry["excerpt_in_source"]
    ex = excerpt(song_full, t0, t1, pop)
    probs_ex = probs[ex["k0"]:ex["k0"] + ex["K"]]
    if len(probs_ex) != ex["K"]:
        raise ValueError(f"beat count mismatch {len(probs_ex)} vs {ex['K']}")
    tonic = int(song_full["tonic_est"])
    nums, _gev, gsegs, tension = compare_song(ex, probs_ex, tonic, guard, thr)
    sr = int(entry["sr"])
    for tb in entry["timebases"]:
        if any(a["id"] == GRU_ID for a in tb["accompaniments"]):
            continue
        ratio, semi = float(tb["tempo_ratio"]), int(tb["semitones"])
        ev, segs, st = gru_events(ex, probs_ex, tonic, tension, guard, thr, semitones=semi, scale=1.0 / ratio)
        n_out = int(tb["frames"])
        y, _ = vr.synth_backing(ev, bank, n_out)
        target = vr.MELODY_LUFS + vr.BACKING_OFFSET_LU + float(tb.get("gain_db", 0.0))
        g, _lv = vr._gain_to(y, sr, target)
        y = (y * g).astype(np.float32)
        nf = int(vr.END_FADE_S * sr)
        y[-nf:] *= (0.5 + 0.5 * np.cos(np.pi * np.arange(nf) / nf)).astype(np.float32)
        ni = int(0.02 * sr)
        y[:ni] *= np.linspace(0, 1, ni, dtype=np.float32)
        peak = 0.0
        for v in tb["vocals"]:
            vv, _ = sf.read(os.path.join(folder, v["file"]), dtype="float32")
            peak = max(peak, float(np.max(np.abs(vv[:n_out] + y[:len(vv)]))))
        extra = 0.0
        if peak > 10 ** (vr.PEAK_CEIL_DB / 20):
            gg = 10 ** (vr.PEAK_CEIL_DB / 20) / peak
            y *= gg
            extra = round(20 * math.log10(gg), 2)
        rel = f"{tb['id']}/acc_{GRU_ID}.flac"
        tmp = os.path.join(folder, tb["id"], f".acc_{GRU_ID}.tmp.flac")
        from pathlib import Path
        vr._write_flac(Path(tmp), y, sr, stereo=True)
        os.replace(tmp, os.path.join(folder, rel))
        tb["accompaniments"].append({
            "id": GRU_ID, "kind": "experimental", "aligned": True,
            "label_zh": "钢琴 + 大提琴（实验模型 BiGRU 的和弦，不是产品里的模型）",
            "label_en": "Piano and cello (EXPERIMENTAL BiGRU chords, not the shipped model)",
            "file": rel, "model": "experimental BiGRU (R/pop909/models/seq_bigru_best.pt), 24 chords, + note bank",
            "bigru_split": split_label, "third_guard": guard if guard != "lowconf" else f"lowconf<{thr}",
            "extra_gain_db_for_peak": extra, "loudness_lufs": round(vr.lufs(y, sr), 2)})
    if write_preview:
        prev = os.path.join(folder, "preview")
        tb = entry["timebases"][0]
        v, _ = sf.read(os.path.join(folder, tb["vocals"][0]["file"]), dtype="float32")
        a, _ = sf.read(os.path.join(folder, f"{tb['id']}/acc_{GRU_ID}.flac"), dtype="float32", always_2d=True)
        wav = os.path.join(L.LOCAL, "prev_gru_tmp.wav")
        sf.write(wav, np.stack([v, v], 1) + a[:, :2], sr, subtype="PCM_16")
        tmp = os.path.join(prev, ".03_melody_gru_piano.tmp.m4a")
        import subprocess
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-c:a", "aac", "-b:a", "128k", "-f", "mp4",
                        tmp], check=True, timeout=300)
        os.replace(tmp, os.path.join(prev, "03_melody_gru_piano.m4a"))
    an = entry.setdefault("analysis", {})
    an["gru"] = {"chords": [{k: c[k] for k in ("t", "dur", "name", "root", "third", "model_quality", "confidence",
                                               "melody_evidence")} for c in gsegs],
                 "bigru_split": split_label, "guard": guard, "threshold": thr,
                 "key_for_the_model": "v1_analyze's key of the WHOLE song's melody",
                 "rendered_notes": nums}
    note_en = (" A third backing, gru_piano_cello, voices the chords of an EXPERIMENTAL model (a BiGRU trained tonight "
               f"on POP909; this song was in its {split_label} part); it is not the shipped model.")
    note_zh = (f" 第三种伴奏 gru_piano_cello 用的是今晚在 POP909 上训练的实验模型（BiGRU）配的和弦（这首歌在它的"
               f"{'训练集' if split_label == 'train' else '留出测试集'}里），不是产品里的模型。")
    if note_en not in entry.get("note", ""):
        entry["note"] = entry.get("note", "") + note_en
        entry["notes_en"] = [x + note_en for x in entry.get("notes_en", [])] or [note_en]
        entry["notes_zh"] = [x + note_zh for x in entry.get("notes_zh", [])] or [note_zh]
    for name, obj in (("song.json", entry), ("bundle.json", None)):
        p = os.path.join(folder, name)
        if obj is None:
            b = json.load(open(p, encoding="utf-8"))
            b["songs"] = [entry]
            obj = b
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, p)
    return nums
