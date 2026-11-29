"""Product state in `runs/` (PRODUCT_CONTRACT.md section 5): config, feedback, memory, day ledger, momentum, activity.

Files (folder = `app.product_runs` or esp32_base/runs; tests always pass a temporary folder):
    product_config.json         optional, written by hand: {"lat", "lon", "label_zh", "label_en", "threshold", "song"}
    product_feedback.json       every verdict {at, date, song, recipe, verdict, ctx_key}   (append-only list)
    product_memory.json         every GOOD verdict {at, date, time_band, is_dark, raining, song, recipe, ctx_key}
                                (append-only: entries are only ever added; the file is rewritten atomically)
    product_day_<YYYYMMDD>.json the day ledger {date, song, events:[{t, label, note_index, simulated, source}],
                                settled, settled_at, settle}
All writes: temp file in the same folder + os.replace, under one lock.

Day ledger: the k-th `done` event of the day (k from 0) takes melody note index k of the current song's analysis
melody, wrapping around when the day has more events than notes; with no melody the index is null.
`bloom_ready` = count >= threshold (default 12).

Momentum: mode idle | start | low, kept in memory on the app (not persisted: a restart is idle). The plan follows
section 6.3; `demo` compresses the minutes (start ramp 600 s -> 60 s, fade after 45 s of activity -> 10 s; low hold
180 s -> 20 s, opening 360 s -> 40 s).

Activity: seconds since the last keyboard / mouse input = HIDIdleTime (nanoseconds) of `ioreg -c IOHIDSystem`.
No key content is read. `active_streak_s` is measured only at request times: it is how long every reading taken
since the streak began stayed under 5 s (a gap of idleness between two polls longer than the poll interval cannot be
seen if input resumed before the next poll; the page polls every few seconds).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path

DEFAULT_CONFIG = {"lat": 39.95, "lon": -75.17, "label_zh": "费城市中心", "label_en": "Philadelphia, Center City",
                  "threshold": 12, "song": None}
ACTIVE_IDLE_S = 5.0
_LOCK = threading.Lock()


# ------------------------------------------------------------------------------------------------ files
def read_json(path: Path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load_config(runs: Path):
    c = dict(DEFAULT_CONFIG)
    user = read_json(Path(runs) / "product_config.json", {})
    if isinstance(user, dict):
        for k in DEFAULT_CONFIG:
            if k in user and user[k] is not None:
                c[k] = user[k]
    try:
        c["lat"], c["lon"] = float(c["lat"]), float(c["lon"])
        if not (-90 <= c["lat"] <= 90 and -180 <= c["lon"] <= 180):
            raise ValueError
    except (TypeError, ValueError):
        c["lat"], c["lon"] = DEFAULT_CONFIG["lat"], DEFAULT_CONFIG["lon"]
    try:
        c["threshold"] = max(1, min(200, int(c["threshold"])))
    except (TypeError, ValueError):
        c["threshold"] = DEFAULT_CONFIG["threshold"]
    c["config_file"] = "runs/product_config.json"
    return c


# ------------------------------------------------------------------------------------------------ feedback / memory
def append_entry(path: Path, entry, cap=20000):
    with _LOCK:
        d = read_json(path, {"schema": 1, "entries": []})
        if not isinstance(d, dict) or not isinstance(d.get("entries"), list):
            d = {"schema": 1, "entries": []}
        d["entries"].append(entry)
        d["entries"] = d["entries"][-cap:]
        write_json(path, d)
        return len(d["entries"])


def entries(path: Path):
    d = read_json(path, {})
    return d.get("entries", []) if isinstance(d, dict) and isinstance(d.get("entries"), list) else []


# ------------------------------------------------------------------------------------------------ day ledger
def day_path(runs: Path, date_str):
    return Path(runs) / f"product_day_{date_str.replace('-', '')}.json"


def day_load(runs, date_str):
    d = read_json(day_path(runs, date_str), None)
    if not isinstance(d, dict) or not isinstance(d.get("events"), list):
        d = {"date": date_str, "events": [], "settled": False}
    return d


def day_view(d, threshold):
    n = len(d["events"])
    return {"date": d["date"], "events": d["events"], "count": n, "threshold": threshold,
            "bloom_ready": n >= threshold, "settled": bool(d.get("settled")), "settled_at": d.get("settled_at"),
            "song": d.get("song")}


def day_add(runs, date_str, t_iso, label, simulated, source, song_id, n_notes, threshold):
    with _LOCK:
        d = day_load(runs, date_str)
        k = len(d["events"])
        idx = (k % n_notes) if n_notes else None
        ev = {"t": t_iso, "label": label, "note_index": idx, "simulated": bool(simulated), "source": source,
              "song": song_id}
        d["events"].append(ev)
        d.setdefault("song", song_id)
        write_json(day_path(runs, date_str), d)
    v = day_view(d, threshold)
    return {"count": v["count"], "note_index": idx, "bloom_ready": v["bloom_ready"], "threshold": threshold,
            "event": ev}


def day_settle(runs, date_str, t_iso, threshold):
    with _LOCK:
        d = day_load(runs, date_str)
        idx = [e.get("note_index") for e in d["events"] if e.get("note_index") is not None]
        n = len(d["events"])
        out = {"note_indices": idx, "bloom": n >= threshold, "count": n, "threshold": threshold}
        d["settled"] = True
        d["settled_at"] = t_iso
        d["settle"] = out
        write_json(day_path(runs, date_str), d)
    return out


# ------------------------------------------------------------------------------------------------ momentum
def momentum_plan(mode, demo, timebases, recipe):
    """Section 6.3 plan for the page's tempo-ramp player. timebases: ids present; recipe: suggestion recipe."""
    if mode == "start":
        ramp = 60.0 if demo else 600.0
        return {"kind": "start", "timebase": "orig", "rate_start": 0.84, "rate_end": 1.0, "ramp_s": ramp,
                "step_rate": 0.01, "lowpass_hz": None,
                "fade_out_after_active_s": 10.0 if demo else 45.0, "fade_s": 4.0,
                "segments": [{"t0": 0.0, "t1": ramp, "rate0": 0.84, "rate1": 1.0, "lowpass_hz": None}],
                "recipe": recipe}
    if mode == "low":
        hold = 20.0 if demo else 180.0
        opening = 40.0 if demo else 360.0
        tb = "night" if "night" in timebases else "orig"
        return {"kind": "low", "timebase": tb, "rate_start": 0.94, "rate_end": 1.0, "hold_s": hold,
                "open_s": opening, "step_rate": 0.01, "lowpass_hz": 2500.0, "night_available": tb == "night",
                "segments": [{"t0": 0.0, "t1": hold, "rate0": 0.94, "rate1": 0.94, "lowpass_hz": 2500.0},
                             {"t0": hold, "t1": hold + opening, "rate0": 0.94, "rate1": 1.0,
                              "lowpass_hz": [2500.0, None]}],
                "recipe": recipe}
    return None


def rate_at(plan, elapsed):
    if not plan:
        return None
    for s in plan["segments"]:
        if elapsed < s["t1"]:
            f = max(0.0, (elapsed - s["t0"]) / max(1e-9, s["t1"] - s["t0"]))
            return round(s["rate0"] + (s["rate1"] - s["rate0"]) * f, 3)
    return plan["rate_end"]


# ------------------------------------------------------------------------------------------------ activity
_IDLE_RE = re.compile(rb'"HIDIdleTime"\s*=\s*(\d+)')


def read_idle_ioreg(timeout=2.0):
    """Seconds since the last HID input from `ioreg -c IOHIDSystem` (HIDIdleTime, ns). Raises on failure."""
    out = subprocess.run(["/usr/sbin/ioreg", "-c", "IOHIDSystem", "-d", "4"], capture_output=True,
                         timeout=timeout, check=True).stdout
    m = _IDLE_RE.search(out)
    if not m:
        raise RuntimeError("HIDIdleTime not found in ioreg output")
    return int(m.group(1)) / 1e9


class Streak:
    """active_streak_s from successive idle readings (see module docstring)."""

    def __init__(self):
        self.start = None
        self.lock = threading.Lock()

    def update(self, now_ts, idle_s):
        with self.lock:
            if idle_s >= ACTIVE_IDLE_S:
                self.start = None
                return 0.0
            if self.start is None:
                self.start = now_ts - idle_s
            return max(0.0, now_ts - self.start)
