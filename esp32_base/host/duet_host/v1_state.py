"""Duet 1.0 state: Settings, prisms, listening Context and the online preference learner (V1_CONTRACT §3.4, §4).

Settings (§3.4) are plain dicts with exactly the keys of ``SETTINGS_KEYS``. ``default_settings()`` gives the
defaults, ``clamp_settings(d)`` turns anything (None, garbage, partial dicts) into a valid Settings dict.

Prisms are named Settings presets (``PRISMS``): morning, focus, rainy, night. Each entry is a full Settings dict
plus ``title_zh``, ``title_en``, ``desc_zh``, ``desc_en``. ``prism_settings(name)`` strips the text keys,
``prism_list()`` is the list shown by ``/api/v1/info``.

Context: what the listener is doing right now. ``context_from_json(d)`` accepts the JSON a future health/calendar
bridge will send. Expected keys (all optional, unknown keys ignored, bad values replaced by defaults with a
message in ``Context.warnings``; it never raises)::

    {
      "time": "2026-11-24T07:30:00-05:00" | 7 | "morning",   # ISO time, hour 0..23, or a label
                                                           #   (aliases: "time_of_day", "hour"); missing = now
      "energy": 0..1,            # body energy / readiness (default 0.5)
      "cognitive_load": 0..1,    # how busy the mind is (alias "load"; default 0.3)
      "hrv_ms": 42.0,            # heart-rate variability in ms (aliases "hrv", "hrv_optional"); optional
      "calendar": {"busy": true},# busy -> cognitive_load is raised to at least 0.7
      "preset": "rainy"          # a prism name (alias "prism") or null
    }

Time-of-day labels: hours 5..10 morning, 11..16 day, 17..20 evening, 21..4 night.

settings_for(context, prefs, variant=0): the base is the prism ``context.preset``; with no preset it is a blend:
the time-of-day prism (morning->morning, day->focus, evening->rainy, night->night) mixed with ``focus`` by weight
0.5*cognitive_load, then energy shifts tempo/density/perc, low HRV (< 35 ms) adds a little warmth and space. Then
the learned offsets of this context bucket are added (continuous dimensions, in normalised units), the texture
with the best learned score wins (the base texture gets a +0.5 prior), and finally a variant move is applied when
the effective variant is > 0 (explicit ``variant`` argument, otherwise the bucket's stored variant).

Variant move (deterministic in v): the texture rotates to another texture, and a pair of continuous dimensions
(cycling through PAIRS) is pushed by 0.25 of its range, away from the nearer edge. For 0..1 keys that is a change
of 0.25; for tempo 0.2.

Preferences(path): per context bucket (time_of_day x energy low/high x load low/high) it keeps
  - ``offset``: one weight per continuous dimension (normalised, bounded to +-0.4) added to the base,
  - ``texture``: a score per texture (bounded to +-3),
  - ``variant``: how many times in a row this bucket was disliked.
``like`` moves the offsets toward the liked settings' deviation from the base (rate 0.25), raises the texture's
score and resets the variant to 0 (so ``settings_for`` drifts toward what was liked). ``dislike`` moves the offsets
a little away (rate 0.125), lowers the texture score, bumps the variant, and returns a clearly different setting
(other texture, two continuous keys moved by 0.25 of their range, new seed). ``history()`` is the learning curve:
``score`` = exponential average (alpha 0.2, start 0.5) of like=1 / dislike=0.
Saved atomically (temp file in the same folder + os.replace) to ``runs/v1_preferences.json`` unless another path
is given. A corrupt file is copied to ``<name>.corrupt-<timestamp>.json`` (never deleted) and learning restarts.
All public methods take one lock, so concurrent ``feedback`` calls from server threads are safe.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

# ----------------------------------------------------------------------------------------------- settings

TEXTURES = ["block", "arp", "epiano", "pad", "sparse"]
AIR_KINDS = ["none", "rain", "room"]
VOICES = ["v1", "cdr061"]

# continuous key -> (lo, hi, default)
RANGES = {
    "tempo": (0.6, 1.4, 1.0),
    "transpose": (-12.0, 12.0, 0.0),
    "warmth": (0.0, 1.0, 0.5),
    "perc": (0.0, 1.0, 1.0),
    "density": (0.0, 1.0, 0.5),
    "space": (0.0, 1.0, 0.3),
    "air": (0.0, 1.0, 0.0),
    "source_level": (0.0, 1.0, 0.25),   # quality round 2: source ~35-50 % of the mix
}
CONT_KEYS = list(RANGES)
ENUMS = {"air_kind": (AIR_KINDS, "none"), "texture": (TEXTURES, "block"), "voice": (VOICES, "v1")}
SETTINGS_KEYS = ["tempo", "transpose", "warmth", "perc", "density", "space", "air", "air_kind", "texture",
                 "voice", "source_level", "seed"]

# pairs of continuous keys a variant moves, cycled by variant number
PAIRS = [("warmth", "density"), ("space", "perc"), ("density", "space"), ("warmth", "perc"), ("tempo", "space")]
VARIANT_STEP = 0.25          # fraction of a key's range moved by a variant
LIKE_RATE = 0.25
DISLIKE_RATE = 0.125
OFFSET_BOUND = 0.4           # normalised
TEX_BOUND = 3.0
SCORE_ALPHA = 0.2
HISTORY_CAP = 1000

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "runs" / "v1_preferences.json"


def default_settings() -> dict:
    s = {k: RANGES[k][2] for k in CONT_KEYS}
    s["transpose"] = 0
    for k, (_, d) in ENUMS.items():
        s[k] = d
    s["seed"] = 0
    return {k: s[k] for k in SETTINGS_KEYS}


def _num(v):
    """float(v) if v is a finite number (or numeric string), else None."""
    if isinstance(v, bool) or v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def clamp_settings(d) -> dict:
    """Fill missing keys with defaults, clamp ranges, validate enums, drop unknown keys. Never raises."""
    out = default_settings()
    if not isinstance(d, dict):
        return out
    for k in CONT_KEYS:
        x = _num(d.get(k))
        if x is not None:
            lo, hi, _ = RANGES[k]
            out[k] = min(hi, max(lo, x))
    out["transpose"] = int(round(out["transpose"]))
    for k, (allowed, _) in ENUMS.items():
        v = d.get(k)
        if isinstance(v, str) and v.strip().lower() in allowed:
            out[k] = v.strip().lower()
    x = _num(d.get("seed"))
    if x is not None:
        out["seed"] = int(max(-2**31, min(2**31 - 1, round(x))))
    return out


def _norm(s: dict) -> dict:
    return {k: (s[k] - RANGES[k][0]) / (RANGES[k][1] - RANGES[k][0]) for k in CONT_KEYS}


def _denorm_into(s: dict, n: dict) -> dict:
    out = dict(s)
    for k in CONT_KEYS:
        lo, hi, _ = RANGES[k]
        out[k] = lo + min(1.0, max(0.0, n[k])) * (hi - lo)
    return clamp_settings(out)


# ----------------------------------------------------------------------------------------------- prisms

def _prism(title_zh, title_en, desc_zh, desc_en, **kw):
    s = clamp_settings(kw)
    s.update(title_zh=title_zh, title_en=title_en, desc_zh=desc_zh, desc_en=desc_en)
    return s


PRISMS = {
    "morning": _prism("清晨", "Morning", "明亮、稍快，琶音轻轻往前走。", "Bright and a little faster, arpeggios moving forward.",
                      tempo=1.08, transpose=0, warmth=0.2, perc=0.7, density=0.55, space=0.15, air=0.0,
                      air_kind="none", texture="arp", voice="v1", source_level=0.25, seed=0),
    "focus": _prism("专注", "Focus", "稳定、低打扰，铺底和声，没有意外。", "Steady and low-friction: a soft pad, no surprises.",
                    tempo=1.0, transpose=0, warmth=0.5, perc=0.25, density=0.35, space=0.3, air=0.0,
                    air_kind="none", texture="pad", voice="v1", source_level=0.22, seed=0),
    "rainy": _prism("费城雨窗", "Philadelphia rain window", "放慢、降两个半音，电钢琴配窗外雨声。",
                    "Slower, two semitones down, electric piano with rain at the window.",
                    tempo=0.82, transpose=-2, warmth=0.8, perc=0.35, density=0.45, space=0.5, air=0.35,
                    air_kind="rain", texture="epiano", voice="v1", source_level=0.23, seed=0),
    "night": _prism("深夜", "Late night", "很慢、很稀，留出大量空间。", "Late night, very sparse, lots of space.",
                    tempo=0.72, transpose=-3, warmth=0.7, perc=0.1, density=0.15, space=0.85, air=0.2,
                    air_kind="room", texture="sparse", voice="v1", source_level=0.18, seed=0),
}
PRISM_TEXT_KEYS = ["title_zh", "title_en", "desc_zh", "desc_en"]


def prism_settings(name: str) -> dict:
    p = PRISMS.get(name)
    return clamp_settings(p) if p else default_settings()


def prism_list() -> list:
    return [{"id": k, **{t: v[t] for t in PRISM_TEXT_KEYS}, "settings": prism_settings(k)} for k, v in PRISMS.items()]


# ----------------------------------------------------------------------------------------------- context

TIMES = ["morning", "day", "evening", "night"]
TIME_PRISM = {"morning": "morning", "day": "focus", "evening": "rainy", "night": "night"}


def hour_to_time_of_day(h: int) -> str:
    h = int(h) % 24
    if 5 <= h <= 10:
        return "morning"
    if 11 <= h <= 16:
        return "day"
    if 17 <= h <= 20:
        return "evening"
    return "night"


@dataclass
class Context:
    time_of_day: object = "day"          # label or hour 0..23
    energy: float = 0.5
    cognitive_load: float = 0.3
    hrv_optional: object = None          # float ms or None
    preset: object = None                # prism name or None
    warnings: list = field(default_factory=list)

    def tod(self) -> str:
        t = self.time_of_day
        if isinstance(t, str) and t in TIMES:
            return t
        x = _num(t)
        return hour_to_time_of_day(int(x)) if x is not None else "day"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["time_label"] = self.tod()
        return d


def _unit(v, name, default, warnings):
    if v is None:
        return default
    x = _num(v)
    if x is None:
        warnings.append(f"{name}: not a number ({v!r}), using {default}")
        return default
    if not 0.0 <= x <= 1.0:
        warnings.append(f"{name}: {x} outside 0..1, clamped")
    return min(1.0, max(0.0, x))


def _parse_time(v, warnings):
    if v is None:
        return datetime.now().hour
    if isinstance(v, str):
        s = v.strip().lower()
        if s in TIMES:
            return s
        try:
            return datetime.fromisoformat(v.strip().replace("Z", "+00:00")).hour
        except ValueError:
            pass
    x = _num(v)
    if x is not None and 0 <= x < 24:
        return int(x)
    warnings.append(f"time: cannot read {v!r}, using the current hour")
    return datetime.now().hour


def context_from_json(d) -> Context:
    """Build a Context from a health/calendar JSON (see module docstring). Never raises."""
    w = []
    if not isinstance(d, dict):
        if d is not None:
            w.append(f"context: expected an object, got {type(d).__name__}")
        d = {}
    if set(d) == {"context"} and isinstance(d["context"], dict):
        d = d["context"]
    try:
        raw_t = next((d[k] for k in ("time", "time_of_day", "hour") if d.get(k) is not None), None)
        tod = _parse_time(raw_t, w)
        energy = _unit(d.get("energy"), "energy", 0.5, w)
        load = _unit(d.get("cognitive_load", d.get("load")), "cognitive_load", 0.3, w)
        cal = d.get("calendar")
        if cal is not None and not isinstance(cal, dict):
            w.append("calendar: expected an object, ignored")
        elif isinstance(cal, dict) and cal.get("busy") is True:
            load = max(load, 0.7)
        hrv = None
        raw_h = next((d[k] for k in ("hrv_ms", "hrv", "hrv_optional") if d.get(k) is not None), None)
        if raw_h is not None:
            hrv = _num(raw_h)
            if hrv is None or hrv <= 0:
                w.append(f"hrv_ms: bad value {raw_h!r}, ignored")
                hrv = None
        preset = d.get("preset", d.get("prism"))
        if preset is not None and not (isinstance(preset, str) and preset in PRISMS):
            w.append(f"preset: unknown prism {preset!r}, ignored")
            preset = None
        return Context(tod, energy, load, hrv, preset, w)
    except Exception as e:  # pragma: no cover - defensive, the branches above should not raise
        return Context(warnings=w + [f"context: {e!r}, using defaults"])


def _as_context(c) -> Context:
    return c if isinstance(c, Context) else context_from_json(c)


def bucket_key(ctx) -> str:
    ctx = _as_context(ctx)
    e = "ehi" if ctx.energy >= 0.5 else "elo"
    l = "lhi" if ctx.cognitive_load >= 0.5 else "llo"
    return f"{ctx.tod()}|{e}|{l}"


# ----------------------------------------------------------------------------------------------- base + variants

def base_settings(ctx) -> dict:
    """Settings before learned preferences: the preset prism, or the context blend (module docstring)."""
    ctx = _as_context(ctx)
    if ctx.preset in PRISMS:
        return prism_settings(ctx.preset)
    main = prism_settings(TIME_PRISM[ctx.tod()])
    focus = prism_settings("focus")
    wf = 0.5 * ctx.cognitive_load
    s = dict(main)
    for k in CONT_KEYS:
        s[k] = (1 - wf) * main[k] + wf * focus[k]
    de = ctx.energy - 0.5
    s["tempo"] += 0.12 * de
    s["density"] += 0.2 * de
    s["perc"] += 0.3 * de
    if ctx.hrv_optional is not None and ctx.hrv_optional < 35:
        s["warmth"] += 0.1
        s["space"] += 0.1
    if wf > 0.5:          # very busy mind: no surprising texture
        s["texture"] = focus["texture"]
    return clamp_settings(s)


def apply_variant(s: dict, v: int, texture_scores=None) -> dict:
    """Deterministic move to a clearly different point: other texture + one pair of keys moved by VARIANT_STEP."""
    s = clamp_settings(s)
    v = int(v)
    if v <= 0:
        return s
    others = [t for t in TEXTURES if t != s["texture"]]
    if texture_scores:
        # skip textures the listener disliked (negative score) while any others remain, best-scored first
        # (stable order otherwise); v rotates through what is left
        ok = [t for t in others if float(texture_scores.get(t, 0.0)) >= 0]
        others = ok or others
        others.sort(key=lambda t: -float(texture_scores.get(t, 0.0)))
    s["texture"] = others[(v - 1) % len(others)]
    n = _norm(s)
    for k in PAIRS[(v - 1) % len(PAIRS)]:
        n[k] = n[k] - VARIANT_STEP if n[k] >= 0.5 else n[k] + VARIANT_STEP
    out = _denorm_into(s, n)
    out["seed"] = (s["seed"] + v) % (2**31 - 1)
    return out


def settings_for(context, prefs=None, variant=0) -> dict:
    """Settings for this context: base -> learned bucket offsets/texture -> variant move (if variant > 0)."""
    ctx = _as_context(context)
    s = base_settings(ctx)
    stored_v = 0
    if prefs is not None:
        b = prefs.bucket(bucket_key(ctx))
        n = _norm(s)
        for k in CONT_KEYS:
            n[k] += b["offset"].get(k, 0.0)
        s = _denorm_into(s, n)
        tex = b["texture"]
        best = max(TEXTURES, key=lambda t: (float(tex.get(t, 0.0)) + (0.5 if t == s["texture"] else 0.0),
                                            -TEXTURES.index(t)))
        s["texture"] = best
        stored_v = b["variant"]
    v = int(variant) if variant else stored_v
    return apply_variant(s, v, prefs.bucket(bucket_key(ctx))["texture"] if prefs is not None else None)


# ----------------------------------------------------------------------------------------------- preferences

def _new_bucket():
    return {"offset": {k: 0.0 for k in CONT_KEYS}, "texture": {t: 0.0 for t in TEXTURES}, "variant": 0,
            "likes": 0, "dislikes": 0}


class Preferences:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else DEFAULT_PATH
        self._lock = threading.RLock()
        self.load_warning = None
        self._data = self._fresh()
        self._load()

    @staticmethod
    def _fresh():
        return {"version": 1, "buckets": {}, "history": [], "score": 0.5}

    # -- persistence
    def _load(self):
        if not self.path.exists():
            return
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(d, dict) or not isinstance(d.get("buckets"), dict) or \
                    not isinstance(d.get("history"), list):
                raise ValueError("unexpected structure")
            data = self._fresh()
            for key, b in d["buckets"].items():
                nb = _new_bucket()
                if isinstance(b, dict):
                    for k in CONT_KEYS:
                        x = _num((b.get("offset") or {}).get(k))
                        if x is not None:
                            nb["offset"][k] = max(-OFFSET_BOUND, min(OFFSET_BOUND, x))
                    for t in TEXTURES:
                        x = _num((b.get("texture") or {}).get(t))
                        if x is not None:
                            nb["texture"][t] = max(-TEX_BOUND, min(TEX_BOUND, x))
                    for k in ("variant", "likes", "dislikes"):
                        x = _num(b.get(k))
                        nb[k] = int(x) if x is not None and x >= 0 else 0
                data["buckets"][str(key)] = nb
            if not all(isinstance(h, dict) and isinstance(h.get("n"), int) and _num(h.get("score")) is not None
                       for h in d["history"]):
                raise ValueError("bad history entry")
            data["history"] = d["history"][-HISTORY_CAP:]
            sc = _num(d.get("score"))
            data["score"] = sc if sc is not None and 0 <= sc <= 1 else 0.5
            self._data = data
        except Exception as e:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            keep = self.path.with_name(f"{self.path.stem}.corrupt-{stamp}{self.path.suffix or '.json'}")
            try:
                shutil.copy2(self.path, keep)
            except OSError:
                keep = None
            self.load_warning = f"preferences file unreadable ({e!r}); kept a copy at {keep}; starting fresh"
            self._data = self._fresh()

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{self.path.stem}.", suffix=".tmp", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            # leave nothing half-written in place of the real file; the temp file is removed only if it is ours
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    # -- queries
    def bucket(self, key: str) -> dict:
        with self._lock:
            b = self._data["buckets"].get(key)
            return json.loads(json.dumps(b)) if b else _new_bucket()

    def history(self) -> list:
        with self._lock:
            return [dict(h) for h in self._data["history"]]

    def weights(self, context=None) -> dict:
        with self._lock:
            if context is None:
                return json.loads(json.dumps(self._data["buckets"]))
            key = bucket_key(context)
            return {"bucket": key, **self.bucket(key)}

    # -- learning
    def feedback(self, context, settings, verdict) -> dict:
        verdict = str(verdict).strip().lower()
        if verdict not in ("like", "dislike"):
            raise ValueError(f"verdict must be 'like' or 'dislike', got {verdict!r}")
        ctx = _as_context(context)
        s = clamp_settings(settings)
        key = bucket_key(ctx)
        with self._lock:
            b = self._data["buckets"].setdefault(key, _new_bucket())
            base = base_settings(ctx)
            ns, nb = _norm(s), _norm(base)
            for k in CONT_KEYS:
                dev = ns[k] - nb[k]
                o = b["offset"][k]
                o = o + LIKE_RATE * (dev - o) if verdict == "like" else o - DISLIKE_RATE * dev
                b["offset"][k] = max(-OFFSET_BOUND, min(OFFSET_BOUND, o))
            t = s["texture"]
            b["texture"][t] = max(-TEX_BOUND, min(TEX_BOUND, b["texture"][t] + (1.0 if verdict == "like" else -1.0)))
            if verdict == "like":
                b["likes"] += 1
                b["variant"] = 0
                new = s
            else:
                b["dislikes"] += 1
                b["variant"] += 1
                new = apply_variant(s, b["variant"], b["texture"])
            x = 1.0 if verdict == "like" else 0.0
            self._data["score"] = (1 - SCORE_ALPHA) * self._data["score"] + SCORE_ALPHA * x
            hist = self._data["history"]
            n = (hist[-1]["n"] + 1) if hist else 1
            hist.append({"n": n, "score": round(self._data["score"], 4), "verdict": verdict,
                         "t": round(time.time(), 3), "bucket": key})
            del hist[:-HISTORY_CAP]
            self._save()
            return {"settings": new, "variant": b["variant"], "history": self.history(),
                    "weights": {"bucket": key, **json.loads(json.dumps(b))}}
