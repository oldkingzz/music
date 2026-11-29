"""Agent A's overnight driver on duet3 (one process, nice 19): POP909 scoring, renders, chord-model experiment.

    nohup nice -n 19 python /content/duet/pop909/code/a_driver.py > /content/duet/pop909/driver.log 2>&1 &

Phases (each resumable from Drive; a second start while one runs exits at once, guarded by a lock file):
  1 score   the shipped HMM on every song -> R/pop909/hmm_scores.json / .md
  2 split   held-out split fixed once -> R/pop909/split.json (never rewritten)
  3 first   first comparison (shipped HMM, retrained HMM, 24-chord HMM) on held-out -> R/pop909/experiment.json/.md
  4 loop    renders (R/pop909/library/<id>/ + previews + index.json) interleaved with the sequence model's epochs;
            then the sequence model and the hybrid are scored on held-out and the experiment report is rewritten
  5 report  R/status/night/a_report.md
Heartbeats: R/status/night/a_pop909.json (scores, renders) and a_train.json (experiment), every 60 s and per item.
"""
import fcntl
import hashlib
import json
import os
import pickle
import random
import shutil
import subprocess
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("A_CODE", HERE)
import numpy as np  # noqa: E402

import a_lib as L  # noqa: E402
from duet_host import v1_hmm, verify_render as vr  # noqa: E402

OUT = L.OUT
WORK = os.path.join(OUT, "work")
LIB = os.path.join(OUT, "library")
STATUS = os.environ.get("A_STATUS", os.path.join(L.R, "status", "night"))
LOCAL = L.LOCAL
BANK = os.path.join(LOCAL, "notebank")
SEED = 20261129
HELD_RANDOM = 120
PRIORITY = "周杰伦 邓丽君 王菲 林俊杰 梁静茹 薛之谦 许嵩 刘德华 蔡依林 张学友 陈奕迅".split()
LIKE = ("孙燕姿 五月天 张惠妹 林宥嘉 任贤齐 张杰 刘若英 李健 张靓颖 那英 田馥甄 许巍 张信哲 杨宗纬 李荣浩 罗大佑 "
        "周华健 蔡琴 王力宏 毛不易 莫文蔚 范玮琪 萧亚轩 S.H.E 张碧晨 毛阿敏 王杰 童安格 周传雄 齐秦 光良 陶喆").split()
MIN_DRIVE_FREE_GB = float(os.environ.get("A_MIN_FREE_GB", 15.0))
MAX_RENDERS = int(os.environ.get("A_MAX_RENDERS", 400))
GRU_EPOCHS = int(os.environ.get("A_EPOCHS", 30))
BENCH = os.environ.get("A_BENCH", HERE)
LIMIT = int(os.environ.get("A_LIMIT", 0))
RENDERS_PER_EPOCH = 3

state = {"a_pop909": {"state": "running", "done": 0, "queued": 0, "failed": 0, "note": "starting"},
         "a_train": {"state": "running", "done": 0, "queued": 0, "failed": 0, "note": "starting / resuming"}}
lock = threading.Lock()


def beat(worker=None, **kw):
    with lock:
        if worker:
            state[worker].update(kw)
        os.makedirs(STATUS, exist_ok=True)
        for w, s in state.items():
            d = dict(s, heartbeat=int(time.time()))
            d["note"] = str(d.get("note", ""))[:80]
            try:
                L.atomic_json(os.path.join(STATUS, w + ".json"), d)
            except OSError:
                pass


def heart():
    while True:
        time.sleep(60)
        beat()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------ data
def bench_ids():
    with open(os.path.join(BENCH, "a_bench_ids.json")) as fh:
        d = json.load(fh)
    return {k: {x.split("/")[-1] for x in v} for k, v in d.items()}


def load_all(index):
    """Every song parsed once; cached on local disk and on Drive (pickle of plain lists)."""
    cache_l = os.path.join(LOCAL, "songs.pkl")
    cache_d = os.path.join(WORK, "songs.pkl")
    for c in (cache_l, cache_d):
        if os.path.isfile(c):
            with open(c, "rb") as fh:
                return pickle.load(fh)
    songs, skipped = {}, {}
    for i, r in enumerate(index):
        sid = r["song_id"]
        try:
            s = L.load_song(sid)
            s["melody"] = L.melody_beats(s)
            s["tonic_est"], s["key_est"] = L.our_key(s)
            s.pop("piano", None)
            songs[sid] = s
        except L.Skip as e:
            skipped[sid] = str(e)
        except Exception as e:                        # noqa: BLE001
            skipped[sid] = f"{type(e).__name__}: {e}"
        if i % 50 == 0:
            beat("a_pop909", note=f"parsing songs {i}/{len(index)}")
    data = {"songs": songs, "skipped": skipped}
    with open(cache_l, "wb") as fh:
        pickle.dump(data, fh)
    shutil.copyfile(cache_l, cache_d + ".tmp")
    os.replace(cache_d + ".tmp", cache_d)
    return data


def ann_tonic(s):
    k = L.key_tonic(L.main_key(s))
    return k[0] if k else s["tonic_est"]


# ------------------------------------------------------------------------------------------------ phase 1
def phase_score(index, data, bench):
    path = os.path.join(OUT, "hmm_scores.json")
    if os.path.isfile(path):
        return json.load(open(path))
    model = v1_hmm.load_model()
    names = {r["song_id"]: r for r in index}
    rows = []
    for i, (sid, s) in enumerate(sorted(data["songs"].items())):
        t = s["tonic_est"]
        pred, _ = L.hmm7_predict(s, model, t, s["melody"])
        K = len(pred)
        ann = s["ann"]
        barred = L.bar_reduce(ann, s["pos"])
        mk = L.main_key(s)
        kt = L.key_tonic(mk)
        ours_q = "min" if "minor" in s["key_est"] else "maj"
        ours_pc = vr.label_root_quality(s["key_est"].replace(" major", ":maj").replace(" minor", ":min"))[0]
        tonic_chord = [(kt[2], kt[1])] * K if kt else [(None, None)] * K
        cnt = {}
        for a in ann:
            if a[0] is not None:
                cnt[a] = cnt.get(a, 0) + 1
        mf = max(cnt, key=cnt.get) if cnt else (None, None)
        split = ("trained-on" if sid in bench["train"] else "held-out")
        why = ("in the shipped tables' training set (duet_beat bench pop909.json train)" if split == "trained-on" else
               "bench val/test (never trained on)" if sid in bench["val"] | bench["test"] else
               "excluded from the bench (minor or more than one key): never trained on")
        rows.append({"sid": sid, "name": names.get(sid, {}).get("name"), "artist": names.get(sid, {}).get("artist"),
                     "split": split, "why": why, "beats": K,
                     "key_ours": s["key_est"], "key_annotation": mk,
                     "key_same": bool(kt and ours_pc == kt[2] and ours_q == kt[1]),
                     "key_same_signature": bool(kt and t == kt[0]),
                     "multi_key": len(s["keys"]) > 1,
                     "hmm": L.score(pred, ann), "hmm_vs_bar": L.score(pred, barred),
                     "always_tonic": L.score(tonic_chord, ann), "most_frequent": L.score([mf] * K, ann),
                     "clash_hmm": L.clash_share(s["melody"], pred, K),
                     "clash_annotation": L.clash_share(s["melody"], ann, K)})
        if i % 50 == 0:
            beat("a_pop909", note=f"scoring the shipped HMM {i}/{len(data['songs'])}", done=i)

    def summary(rs):
        out = {k: L.pool(rs, k) for k in ("hmm", "hmm_vs_bar", "always_tonic", "most_frequent")}
        out["key_same"] = round(float(np.mean([r["key_same"] for r in rs])), 4) if rs else None
        out["key_same_signature"] = round(float(np.mean([r["key_same_signature"] for r in rs])), 4) if rs else None
        cl = [r["clash_hmm"] for r in rs if r["clash_hmm"] is not None]
        ca = [r["clash_annotation"] for r in rs if r["clash_annotation"] is not None]
        out["clash_hmm_mean"] = round(float(np.mean(cl)), 4) if cl else None
        out["clash_annotation_mean"] = round(float(np.mean(ca)), 4) if ca else None
        return out
    doc = {"what": "the shipped Duet HMM (host/duet_host/v1_data/hmm_tables.json: bach + folk + 322 POP909 songs) on "
                   "every 4/4 POP909 song, melody only, key estimated by v1_analyze; per beat against chord_midi.txt",
           "fair_score_note": L.FAIR_SCORE_NOTE,
           "rules": {"same_root": "beats with an annotated chord (N left out)",
                     "same_root_and_quality": "beats annotated maj / min / dim (7ths folded in, sus / aug left out); "
                                              "the HMM's 7 chords are diatonic triads",
                     "hmm_vs_bar": "the annotation reduced to one chord per bar (its most-covering chord)",
                     "always_tonic": "ORACLE baseline: the annotated key's tonic chord on every beat",
                     "most_frequent": "ORACLE baseline: the song's own most frequent annotated chord on every beat",
                     "clash": "share of melody time a semitone from a chord tone of the beat's chord (lower is better)",
                     "key": "ours vs key_audio.txt's longest key; same_signature = same relative major"},
           "overall": summary(rows),
           "trained_on": summary([r for r in rows if r["split"] == "trained-on"]),
           "held_out": summary([r for r in rows if r["split"] == "held-out"]),
           "skipped": data["skipped"], "songs": rows,
           "song_501": next((r for r in rows if r["sid"] == "501"), None)}
    L.atomic_json(path, doc)
    write_scores_md(doc)
    beat("a_pop909", note="scores written", done=len(rows))
    return doc


def pct(v):
    return "—" if v is None else f"{100 * v:.1f} %"


def write_scores_md(doc):
    lines = ["# The shipped Duet HMM on POP909 (melody only, per beat)", "",
             "Not the project's fair score: " + L.FAIR_SCORE_NOTE + ".", "",
             "| set | songs | beats | same root | same root + quality | vs one chord per bar (root) | always-tonic "
             "(oracle) | most-frequent (oracle) | key same | key signature same | clash HMM / annotation |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("overall", "trained_on", "held_out"):
        s = doc[name]
        lines.append(f"| {name} | {s['hmm']['songs']} | {s['hmm']['beats']} | {pct(s['hmm']['same_root'])} | "
                     f"{pct(s['hmm']['same_root_and_quality'])} | {pct(s['hmm_vs_bar']['same_root'])} | "
                     f"{pct(s['always_tonic']['same_root'])} | {pct(s['most_frequent']['same_root'])} | "
                     f"{pct(s['key_same'])} | {pct(s['key_same_signature'])} | "
                     f"{pct(s['clash_hmm_mean'])} / {pct(s['clash_annotation_mean'])} |")
    r = doc.get("song_501")
    if r:
        h = r["hmm"]
        lines += ["", f"明月天涯 (501), whole song: {r['split']} ({r['why']}); same root "
                  f"{pct(h['same_root'] / h['n_root'] if h['n_root'] else None)}, key ours {r['key_ours']} / "
                  f"annotation {r['key_annotation']}."]
    lines += ["", f"Skipped: {len(doc['skipped'])} songs (reasons in hmm_scores.json)."]
    tmp = os.path.join(OUT, "hmm_scores.md.tmp")
    open(tmp, "w").write("\n".join(lines) + "\n")
    os.replace(tmp, os.path.join(OUT, "hmm_scores.md"))


# ------------------------------------------------------------------------------------------------ phase 2 + 3
def phase_split(data, bench):
    path = os.path.join(OUT, "split.json")
    if os.path.isfile(path):
        return json.load(open(path))
    ids = sorted(data["songs"])
    held = set(x for x in bench["val"] | bench["test"] if x in data["songs"]) | ({"501"} & set(ids))
    rest = [x for x in ids if x not in held and x not in bench["train"]]
    rng = random.Random(SEED)
    held |= set(rng.sample(rest, min(HELD_RANDOM, len(rest))))
    train = [x for x in ids if x not in held]
    doc = {"fixed_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED,
           "rule": "held-out = the bench's val + test songs (the shipped tables never saw them) + 501 + "
                   f"{HELD_RANDOM} songs drawn with random.Random({SEED}) from the songs the shipped tables never saw; "
                   "train = every other parsed 4/4 song (including the bench's 322 training songs)",
           "held_out": sorted(held), "train": train}
    L.atomic_json(path, doc)
    return doc


def rel_song(s, tonic):
    obs = L.obs_rel(s, tonic, s["melody"])
    z24 = [L.state24((((a[0] - tonic) % 12) if a[0] is not None else None, a[1])) for a in s["ann"]]
    return {"z24": z24, "obs": obs, "pos": s["pos"]}


def eval_model(name, predict, songs, held):
    rows = []
    for sid in held:
        s = songs[sid]
        pred = predict(s)
        K = len(pred)
        rows.append({"sid": sid, "m": L.score(pred, s["ann"]), "bar": L.score(pred, L.bar_reduce(s["ann"], s["pos"])),
                     "clash": L.clash_share(s["melody"], pred, K),
                     "changes_per_bar": float(sum(1 for k in range(1, K) if pred[k] != pred[k - 1]) / max(1, K / 4))})
    cl = [r["clash"] for r in rows if r["clash"] is not None]
    return {"model": name, "per_beat": L.pool(rows, "m"), "vs_bar": L.pool(rows, "bar"),
            "clash_mean": round(float(np.mean(cl)), 4) if cl else None,
            "chord_changes_per_bar": round(float(np.mean([r["changes_per_bar"] for r in rows])), 3),
            "per_song": {r["sid"]: round(r["m"]["same_root"] / r["m"]["n_root"], 4) if r["m"]["n_root"] else None
                         for r in rows}}


def train_models(data, split):
    songs = data["songs"]
    train = [songs[x] for x in split["train"]]
    models = {}
    # like-for-like: the shipped recipe (bach + folk + POP909 major single-key songs, bench weighting) on OUR train
    with open(os.path.join(BENCH, "a_bench_train.json")) as fh:
        other = json.load(fh)
    pop_major = [L.to_bench_song(s, ann_tonic(s)) for s in train
                 if len(s["keys"]) == 1 and L.key_tonic(L.main_key(s)) and L.key_tonic(L.main_key(s))[1] == "maj"]
    t = v1_hmm.fit_tables({"bach": other["bach"], "folk": other["folk"], "pop909": pop_major})
    models["hmm7_retrained"] = v1_hmm.Model(t["A"], t["Bc"], t["pi"], t["stat"])
    t2 = v1_hmm.fit_tables({"pop909": [L.to_bench_song(s, ann_tonic(s)) for s in train]})
    models["hmm7_pop909_all"] = v1_hmm.Model(t2["A"], t2["Bc"], t2["pi"], t2["stat"])
    h24 = L.HMM24().fit([rel_song(s, ann_tonic(s)) for s in train])
    models["hmm24"] = h24
    sizes = {"pop909_major_single_key": len(pop_major), "bach": len(other["bach"]), "folk": len(other["folk"]),
             "pop909_all_train": len(train)}
    return models, sizes


def phase_first(data, split):
    path = os.path.join(OUT, "experiment.json")
    if os.path.isfile(path):
        return json.load(open(path))
    beat("a_train", state="running", note="training the HMM baselines on the train split")
    songs, held = data["songs"], split["held_out"]
    models, sizes = train_models(data, split)
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    for name in ("hmm7_retrained", "hmm7_pop909_all"):
        m = models[name]
        L.atomic_json(os.path.join(OUT, "models", name + ".json"),
                      {"A": m.A.tolist(), "Bc": m.Bc.tolist(), "pi": m.pi.tolist(), "stat": m.stat.tolist()})
    L.atomic_json(os.path.join(OUT, "models", "hmm24.json"), models["hmm24"].to_json())
    shipped = v1_hmm.load_model()
    res = []
    res.append(eval_model("shipped HMM (7 diatonic, per beat)",
                          lambda s: L.hmm7_predict(s, shipped, s["tonic_est"], s["melody"])[0], songs, held))
    res.append(eval_model("HMM 7 retrained like-for-like (bach + folk + POP909 major, our train split)",
                          lambda s: L.hmm7_predict(s, models["hmm7_retrained"], s["tonic_est"], s["melody"])[0],
                          songs, held))
    res.append(eval_model("HMM 7 trained on all POP909 train songs",
                          lambda s: L.hmm7_predict(s, models["hmm7_pop909_all"], s["tonic_est"], s["melody"])[0],
                          songs, held))
    h24 = models["hmm24"]

    def p24(s):
        t = s["tonic_est"]
        z = h24.viterbi(h24.emission(L.obs_rel(s, t, s["melody"])), s["pos"])
        return [L.unstate24(int(v), t) for v in z]
    res.append(eval_model("HMM 24 (12 roots x maj/min, POP909 train)", p24, songs, held))
    # the same models with the ANNOTATED key (oracle): how much of the gap is the key estimate
    res.append(eval_model("oracle key: shipped HMM",
                          lambda s: L.hmm7_predict(s, shipped, ann_tonic(s), s["melody"])[0], songs, held))

    def p24o(s):
        t = ann_tonic(s)
        z = h24.viterbi(h24.emission(L.obs_rel(s, t, s["melody"])), s["pos"])
        return [L.unstate24(int(v), t) for v in z]
    res.append(eval_model("oracle key: HMM 24", p24o, songs, held))

    def oracle_tonic(s):
        k = L.key_tonic(L.main_key(s))
        return [(k[2], k[1])] * (len(s["bt"]) - 1) if k else [(None, None)] * (len(s["bt"]) - 1)
    res.append(eval_model("baseline: annotated tonic chord on every beat (oracle key)", oracle_tonic, songs, held))

    def annot(s):
        return s["ann"]
    ref = eval_model("reference: the annotation itself (for the clash measure)", annot, songs, held)
    doc = {"split_rule": split["rule"], "held_out_songs": len(held), "train_sizes": sizes,
           "fair_score_note": L.FAIR_SCORE_NOTE,
           "key_estimate": "every model uses v1_analyze's key from the melody (no oracle), except the oracle baseline",
           "results": res, "annotation_reference": {k: ref[k] for k in ("clash_mean", "chord_changes_per_bar")},
           "sequence_model": {"state": "queued"}}
    L.atomic_json(path, doc)
    write_experiment_md(doc)
    beat("a_train", note="first comparison written; sequence model next", done=len(res))
    return doc


def write_experiment_md(doc):
    lines = ["# Chord-model experiment on POP909 (held-out songs only)", "",
             "The orchestrator's reading of the owner's word 训练 (train). Nothing here is wired into the product.",
             "", f"Split: {doc['split_rule']}. Held-out songs: {doc['held_out_songs']}.",
             f"Training sizes: {json.dumps(doc['train_sizes'], ensure_ascii=False)}.", "",
             "Not the project's fair score: " + doc["fair_score_note"] + ".", "",
             "| model | same root | same root + quality | vs one chord per bar (root) | clash (lower = better) | "
             "chord changes per bar |", "|---|---|---|---|---|---|"]
    for r in doc["results"]:
        lines.append(f"| {r['model']} | {pct(r['per_beat']['same_root'])} | "
                     f"{pct(r['per_beat']['same_root_and_quality'])} | {pct(r['vs_bar']['same_root'])} | "
                     f"{pct(r['clash_mean'])} | {r['chord_changes_per_bar']} |")
    ref = doc["annotation_reference"]
    lines.append(f"| (the annotation itself) | 100 % | 100 % | — | {pct(ref['clash_mean'])} | "
                 f"{ref['chord_changes_per_bar']} |")
    sm = doc.get("sequence_model", {})
    lines += ["", f"Sequence model: {sm.get('state')}. {sm.get('note', '')}"]
    if doc.get("verdict"):
        lines += ["", "## What I would ship and why", "", doc["verdict"]]
    if doc.get("uncertain"):
        lines += ["", "## Uncertain", ""] + [f"- {u}" for u in doc["uncertain"]]
    lines += ["", "Clash = share of melody time on a pitch a semitone from a tone of the beat's chord: a proxy for "
              "how much a backing built from those chords rubs against the tune (the arranger plays chord tones)."]
    tmp = os.path.join(OUT, "experiment.md.tmp")
    open(tmp, "w").write("\n".join(lines) + "\n")
    os.replace(tmp, os.path.join(OUT, "experiment.md"))


# ------------------------------------------------------------------------------------------------ sequence model
class Seq:
    """BiGRU over beats -> 24 chords; resumable by epoch (checkpoint on Drive)."""

    def __init__(self, data, split):
        import torch
        torch.set_num_threads(1)
        self.torch = torch
        self.data, self.split = data, split
        songs = data["songs"]
        tr = split["train"]
        val = [x for x in tr if int(hashlib.md5(x.encode()).hexdigest(), 16) % 10 == 0]
        self.val = val
        self.tr = [x for x in tr if x not in set(val)]
        self.X, self.Y = {}, {}
        for sid in tr:
            s = songs[sid]
            t = ann_tonic(s)
            self.X[sid] = L.features(s, t, s["melody"])
            self.Y[sid] = np.array(rel_song(s, t)["z24"], dtype=np.int64)
        nn = torch.nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.inp = nn.Linear(29, 64)
                self.gru = nn.GRU(64, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
                self.out = nn.Linear(128, 24)

            def forward(self, x):
                h, _ = self.gru(torch.relu(self.inp(x)))
                return self.out(h)
        torch.manual_seed(SEED)
        self.net = Net()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=2e-3)
        self.ck = os.path.join(OUT, "models", "seq_bigru.pt")
        self.epoch, self.best, self.bad, self.history = 0, -1.0, 0, []
        if os.path.isfile(self.ck):
            c = torch.load(self.ck, weights_only=False)
            self.net.load_state_dict(c["net"])
            self.opt.load_state_dict(c["opt"])
            self.epoch, self.best, self.bad, self.history = c["epoch"], c["best"], c["bad"], c["history"]
            self.best_state = c.get("best_state")
        else:
            self.best_state = None

    @property
    def finished(self):
        return self.epoch >= GRU_EPOCHS or self.bad >= 4

    def one_epoch(self):
        torch = self.torch
        rng = random.Random(SEED + self.epoch)
        ids = list(self.tr)
        rng.shuffle(ids)
        self.net.train()
        tot = 0.0
        for i in range(0, len(ids), 8):
            b = ids[i:i + 8]
            T = max(len(self.Y[x]) for x in b)
            X = np.zeros((len(b), T, 29), np.float32)
            Y = np.full((len(b), T), -1, np.int64)
            for j, x in enumerate(b):
                n = len(self.Y[x])
                X[j, :n] = self.X[x][:n]
                Y[j, :n] = self.Y[x]
            out = self.net(torch.from_numpy(X))
            loss = torch.nn.functional.cross_entropy(out.reshape(-1, 24), torch.from_numpy(Y).reshape(-1),
                                                     ignore_index=-1)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            tot += float(loss.item())
        acc = self.val_root()
        self.epoch += 1
        self.history.append({"epoch": self.epoch, "loss": round(tot, 2), "val_root": round(acc, 4)})
        if acc > self.best + 1e-4:
            self.best, self.bad = acc, 0
            self.best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
        else:
            self.bad += 1
        tmp = self.ck + ".tmp"
        torch.save({"net": self.net.state_dict(), "opt": self.opt.state_dict(), "epoch": self.epoch,
                    "best": self.best, "bad": self.bad, "history": self.history, "best_state": self.best_state}, tmp)
        os.replace(tmp, self.ck)
        return acc

    def logits(self, s, tonic):
        torch = self.torch
        self.net.eval()
        with torch.no_grad():
            x = torch.from_numpy(L.features(s, tonic, s["melody"])[None])
            return torch.log_softmax(self.net(x)[0], -1).numpy()

    def val_root(self):
        ok = n = 0
        for sid in self.val:
            y = self.Y[sid]
            p = self.logits(self.data["songs"][sid], ann_tonic(self.data["songs"][sid])).argmax(1)
            m = y >= 0
            ok += int(((p[m] // 2) == (y[m] // 2)).sum())
            n += int(m.sum())
        return ok / max(1, n)


def phase_seq_eval(data, split, seq, exp):
    torch = seq.torch
    if seq.best_state:
        seq.net.load_state_dict(seq.best_state)
    songs, held = data["songs"], split["held_out"]
    h24 = L.HMM24()
    h = json.load(open(os.path.join(OUT, "models", "hmm24.json")))
    h24.A, h24.Bc, h24.pi = np.array(h["A"]), np.array(h["Bc"]), np.array(h["pi"])

    def pseq(s):
        t = s["tonic_est"]
        return [L.unstate24(int(v), t) for v in seq.logits(s, t).argmax(1)]

    def phyb(s):
        t = s["tonic_est"]
        z = h24.viterbi(seq.logits(s, t), s["pos"])
        return [L.unstate24(int(v), t) for v in z]
    names = [r["model"] for r in exp["results"]]
    def pseqo(s):
        t = ann_tonic(s)
        return [L.unstate24(int(v), t) for v in seq.logits(s, t).argmax(1)]
    for nm, f in (("sequence model (BiGRU, sees the whole melody, 24 chords)", pseq),
                  ("hybrid: BiGRU emissions + HMM-24 transitions, Viterbi", phyb),
                  ("oracle key: sequence model", pseqo)):
        r = eval_model(nm, f, songs, held)
        if nm in names:
            exp["results"][names.index(nm)] = r
        else:
            exp["results"].append(r)
    best_state = {k: v for k, v in seq.best_state.items()} if seq.best_state else seq.net.state_dict()
    torch.save(best_state, os.path.join(OUT, "models", "seq_bigru_best.pt"))
    exp["sequence_model"] = {"state": "done", "epochs": seq.epoch, "history": seq.history,
                             "note": f"trained {seq.epoch} epochs on {len(seq.tr)} songs, early stopping on "
                                     f"{len(seq.val)} train songs held aside (val root {seq.best:.3f}); "
                                     "models/seq_bigru_best.pt"}
    write_verdict(exp)
    L.atomic_json(os.path.join(OUT, "experiment.json"), exp)
    write_experiment_md(exp)


def write_verdict(exp):
    rs = exp["results"]
    shipped = rs[0]
    cands = [r for r in rs if not r["model"].startswith(("baseline", "reference", "oracle"))]
    best = max(cands, key=lambda r: r["per_beat"]["same_root"] or 0)
    clash_ok = best["clash_mean"] is not None and shipped["clash_mean"] is not None and \
        best["clash_mean"] <= shipped["clash_mean"] + 0.01
    exp["verdict"] = (
        f"Best on held-out by same-root agreement: {best['model']} ({pct(best['per_beat']['same_root'])} vs the "
        f"shipped HMM's {pct(shipped['per_beat']['same_root'])}); clash {pct(best['clash_mean'])} vs "
        f"{pct(shipped['clash_mean'])}"
        + (" (no worse)." if clash_ok else " (WORSE: it would rub against the melody more).")
        + " Shipping it would need: the arranger to accept 24 chords (today it voices 7 diatonic triads), a listen on "
          "the board, and the third guard reconsidered (a 24-chord model states the third itself). The owner decides.")
    exp["uncertain"] = [
        "Agreement with POP909's annotations is not the same as sounding right: the annotators' chords follow the "
        "original arrangement, and a melody admits several good harmonisations (the project's fair score measures "
        "consonance instead).",
        "Every model uses the key estimated from the melody; a wrong key costs all models alike.",
        "Clash is a proxy computed on chord tones, not on the rendered piano notes; nobody has listened.",
        "One fixed split, one seed: differences of a point or two are within noise."]


# ------------------------------------------------------------------------------------------------ renders
def render_queue(index, data, split_held):
    order, seen = [], set()

    def add(sid):
        if sid not in seen:
            seen.add(sid)
            order.append(sid)
    add("501")
    for a in PRIORITY:
        for r in index:
            if a in r["artist"]:
                add(r["song_id"])
    for a in LIKE:
        for r in index:
            if a in r["artist"]:
                add(r["song_id"])
    for r in index:
        add(r["song_id"])
    return order


def preview(folder, entry, prev):
    """AAC 128 kbit/s previews of the orig timebase: melody (board-like synth) + our piano / + the dataset's piano."""
    import soundfile as sf
    os.makedirs(prev, exist_ok=True)
    tb = entry["timebases"][0]
    v, sr = sf.read(os.path.join(folder, tb["vocals"][0]["file"]), dtype="float32")
    out = {}
    for name, acc in (("01_melody_our_piano", "piano_cello"), ("02_melody_dataset_piano", "pop909_piano")):
        it = next(a for a in tb["accompaniments"] if a["id"] == acc)
        a, _ = sf.read(os.path.join(folder, it["file"]), dtype="float32", always_2d=True)
        y = np.stack([v, v], 1) + a[:, :2]
        wav = os.path.join(LOCAL, "prev_tmp.wav")
        sf.write(wav, y, sr, subtype="PCM_16")
        m4a = os.path.join(prev, name + ".m4a")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-c:a", "aac", "-b:a", "128k", m4a],
                       check=True, timeout=300)
        out[name] = "preview/" + name + ".m4a"
    return out


def render_one(sid, index, split_held, bench):
    eid = f"pop909_{sid}"
    final = os.path.join(LIB, eid)
    if os.path.isfile(os.path.join(final, "DONE")):
        return "exists", None
    loc = os.path.join(LOCAL, "lib", eid)
    n = 1
    while os.path.exists(loc):                         # never reuse a local folder
        loc = os.path.join(LOCAL, "lib", f"{eid}_{n}")
        n += 1
    e = vr.render_midi_song(POP_ROOT, sid, out_dir=loc, bank_dir=BANK, index=index, entry_id=eid)
    pv = preview(loc, e, os.path.join(loc, "preview"))
    tmp = final + ".partial"
    k = 1
    while os.path.exists(tmp):
        tmp = f"{final}.partial{k}"
        k += 1
    shutil.copytree(loc, tmp, ignore=shutil.ignore_patterns("DONE"))
    if os.path.exists(final):                          # a half-published folder from a crash: keep it aside
        os.replace(final, final + f".stale{int(time.time())}")
    os.replace(tmp, final)
    shutil.copyfile(os.path.join(loc, "DONE"), os.path.join(final, "DONE"))
    s = e["analysis"]["hmm_vs_annotation"]
    return "done", {"id": eid, "pop909_id": sid, "title": e["title"], "artist": e["artist"],
                    "folder": f"pop909/library/{eid}", "previews": pv, "excerpt_in_source": e["excerpt_in_source"],
                    "excerpt_choice": e["analysis"]["excerpt_choice"]["how"], "bpm": e["bpm"], "key": e["key"],
                    "hmm_vs_annotation_excerpt": {k2: s[k2] for k2 in ("same_root", "same_root_and_quality",
                                                                       "key_same", "key_same_signature")},
                    "split": "trained-on" if sid in bench["train"] else "held-out",
                    "experiment_split": "held-out" if sid in split_held else "train",
                    "bytes": e["render"]["bytes"], "seconds": e["render"]["seconds"],
                    "label": "instrumental: no singing; composition belongs to its rights holders; private experiment"}


POP_ROOT = L.POP


def drive_free_gb():
    try:
        return shutil.disk_usage("/content/drive/MyDrive").free / 1e9
    except OSError:
        return 0.0


def run_loop(queue, skipped, done, capped, render, seq, on_epoch, on_finished, renders_per_epoch=None):
    """Renders interleaved with the sequence model's epochs. Every queue item consumed (skipped, already done or
    rendered) is progress; the run ends only when the queue is exhausted or capped AND the sequence model is
    finished (it is scored in on_finished). Returns the number of queue items consumed."""
    rpe = RENDERS_PER_EPOCH if renders_per_epoch is None else renders_per_epoch
    i, since, stop = 0, 0, False
    while True:
        if not stop and i < len(queue):
            sid = queue[i]
            i += 1
            if skipped(sid) or done(sid):
                pass
            elif capped():
                stop = True
            else:
                render(sid, i)
                since += 1
        renders_left = not stop and i < len(queue)
        if not seq.finished and (since >= rpe or not renders_left):
            acc = seq.one_epoch()
            since = 0
            on_epoch(acc)
            if seq.finished:
                on_finished()
        if not renders_left and seq.finished:
            return i


# ------------------------------------------------------------------------------------------------ main
def main():
    os.makedirs(LOCAL, exist_ok=True)
    lk = open(os.path.join(LOCAL, "driver.lock"), "w")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another driver holds the lock: exiting")
        return
    for d in (OUT, WORK, LIB, STATUS, os.path.join(OUT, "models")):
        os.makedirs(d, exist_ok=True)
    threading.Thread(target=heart, daemon=True).start()
    beat("a_pop909", note="reading the index")
    index = vr.pop909_index(POP_ROOT)
    if LIMIT:
        index = [r for r in index if r["song_id"] == "501"] + index[:LIMIT]
    bench = bench_ids()
    data = load_all(index)
    beat("a_pop909", note=f"{len(data['songs'])} songs parsed, {len(data['skipped'])} skipped")
    phase_score(index, data, bench)
    split = phase_split(data, bench)
    held = set(split["held_out"])
    exp = phase_first(data, split)
    seq = Seq(data, split)
    beat("a_train", state="running", queued=GRU_EPOCHS, done=seq.epoch, note="sequence model training")
    idx_path = os.path.join(OUT, "index.json")
    entries = json.load(open(idx_path))["songs"] if os.path.isfile(idx_path) else []
    have = {x["pop909_id"] for x in entries}
    failed = dict(json.load(open(idx_path)).get("skipped_or_failed", {})) if os.path.isfile(idx_path) else {}
    queue = render_queue(index, data, held)
    log("resuming:", len(entries), "songs already in index.json; sequence model at epoch", seq.epoch,
        "(checkpoint on Drive)" if os.path.isfile(seq.ck) else "(no checkpoint: from epoch 0)")

    def capped():
        if len(entries) >= MAX_RENDERS or drive_free_gb() < MIN_DRIVE_FREE_GB:
            log("renders stopped: cap or Drive space", len(entries), drive_free_gb())
            return True
        return False

    def render(sid, i):
        beat("a_pop909", note=f"rendering {sid}", done=len(entries), queued=len(queue) - i)
        try:
            st, ent = render_one(sid, index, held, bench)
            if ent:
                entries.append(ent)
                have.add(sid)
                L.atomic_json(idx_path, {"updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                                         "songs": entries, "skipped_or_failed": failed})
                log("rendered", sid, ent["title"], ent["seconds"])
            elif st == "exists":
                have.add(sid)
        except Exception as e:             # noqa: BLE001
            failed[sid] = f"{type(e).__name__}: {e}"
            log("FAILED", sid, traceback.format_exc()[-600:])
        beat("a_pop909", done=len(entries), failed=len(failed), queued=len(queue) - i)

    def skipped(sid):
        if sid in data["skipped"]:
            failed[sid] = "skipped: " + data["skipped"][sid]
            return True
        return False

    def on_epoch(acc):
        beat("a_train", done=seq.epoch, note=f"epoch {seq.epoch}: val root {acc:.3f}")
        log("epoch", seq.epoch, acc)

    def on_finished():
        phase_seq_eval(data, split, seq, exp)
        beat("a_train", state="done", note="sequence model scored; experiment.md rewritten")

    run_loop(queue, skipped, lambda sid: sid in have, capped, render, seq, on_epoch, on_finished)
    L.atomic_json(idx_path, {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "songs": entries,
                             "skipped_or_failed": failed})
    if seq.finished and exp.get("sequence_model", {}).get("state") != "done":
        phase_seq_eval(data, split, seq, exp)
    final_report(entries, failed)
    beat("a_pop909", state="done", note=f"{len(entries)} songs rendered", done=len(entries), queued=0)
    beat("a_train", state="done")


def final_report(entries, failed):
    sc = json.load(open(os.path.join(OUT, "hmm_scores.json")))
    ex = json.load(open(os.path.join(OUT, "experiment.json")))
    o, h = sc["overall"], sc["held_out"]
    lines = ["# Agent A overnight report (POP909)", "",
             f"- Library: {len(entries)} instrumental songs in R/pop909/library/<id>/, previews in each "
             "preview/ folder (01 = our piano + cello, 02 = the dataset's piano), list in R/pop909/index.json.",
             f"- Shipped HMM vs annotations, all {o['hmm']['songs']} 4/4 songs: same root {pct(o['hmm']['same_root'])}"
             f", root + quality {pct(o['hmm']['same_root_and_quality'])}; held-out only {pct(h['hmm']['same_root'])}"
             f"; always-tonic (oracle) {pct(o['always_tonic']['same_root'])}; key same {pct(o['key_same'])}.",
             "- Experiment (held-out): " + "; ".join(f"{r['model']}: {pct(r['per_beat']['same_root'])}"
                                                     for r in ex["results"]),
             "- " + ex.get("verdict", ""), f"- Failed or skipped renders: {len(failed)} (reasons in index.json).",
             "- Nobody has listened to any of it. " + L.FAIR_SCORE_NOTE + "."]
    txt = "\n".join(lines) + "\n"
    tmp = os.path.join(STATUS, "a_report.md.tmp")
    open(tmp, "w").write(txt)
    os.replace(tmp, os.path.join(STATUS, "a_report.md"))


if __name__ == "__main__":
    try:
        main()
    except Exception:                                  # noqa: BLE001
        traceback.print_exc()
        beat("a_pop909", state="error", note=traceback.format_exc().strip().split("\n")[-1][:80])
        beat("a_train", state="error")
        raise
