"""Product context: real weather, sun, time band, and the "state -> recipe" suggestion (PRODUCT_CONTRACT.md s. 5).

Weather: Open-Meteo forecast API (no key), coordinates only, one request
    GET https://api.open-meteo.com/v1/forecast?latitude=..&longitude=..
        &current=temperature_2m,weather_code,precipitation,rain,showers,snowfall,is_day
        &daily=sunrise,sunset&timezone=auto&forecast_days=1
(parameter names from https://open-meteo.com/en/docs; answer shape confirmed by one real request on 2026-11-28:
`current.{time, temperature_2m, weather_code, precipitation, rain, showers, snowfall, is_day}`,
`daily.{time, sunrise, sunset}` as naive local ISO strings such as "2026-11-28T07:00", and `utc_offset_seconds`,
`timezone` for the place). Sunrise / sunset are turned into aware times with the place's `utc_offset_seconds`, never
the Mac's zone. 3 s timeout, no proxy (this Mac's shells export a dead HTTP_PROXY), a 10 minute cache for good
answers and a 60 s cache for failures (so an offline page does not wait 3 s on every poll). A failure is
`{ok: false, reason}`: nothing is guessed. `is_dark` is null when the sun times are unknown.

WMO weather codes -> words: the table on the Open-Meteo docs page. raining = code in drizzle / rain / showers /
thunderstorm groups, or rain + showers > 0 mm; snowing = snow codes or snowfall > 0 cm.

Time bands (local time of the Mac's clock):
    late 00:00-04:59, morning 05:00-10:59, day 11:00 until dusk, dusk = sunset - 45 min .. sunset + 45 min
    (17:00-18:59 when the sunset is unknown), night = after dusk until 23:59.

Suggestion (state -> recipe). Candidates are only recipes that exist in the loaded bundle: a timebase, one of its
vocals, one of its ALIGNED accompaniments, rain only if that timebase has a rain layer. Rules pick one option per
axis (timebase, vocal, accompaniment, rain) from time band, darkness and rain; then each option is scored
    score = RULE_BONUS * [option is the rule's pick] + (good - change) / (good + change + 1)
with good / change = this owner's past verdicts on recipes containing that option, counted only in the same kind of
context (same time band, same is_dark, same raining). The best option wins per axis (timebase first, then the
others among that timebase's files). `learned` is true exactly when the result differs from the rules-only recipe.
After a "change" verdict the returned suggestion is never the recipe just rejected (the axis with the smallest
margin switches to its runner-up).
"""
from __future__ import annotations

import datetime as _dt
import json
import threading
import urllib.parse
import urllib.request

OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
TIMEOUT_S = 3.0
CACHE_OK_S = 600.0
CACHE_FAIL_S = 60.0
RULE_BONUS = 0.4
DUSK_HALF_S = 45 * 60

WMO = {
    0: ("晴", "Clear sky"), 1: ("大致晴", "Mainly clear"), 2: ("局部多云", "Partly cloudy"), 3: ("阴", "Overcast"),
    45: ("雾", "Fog"), 48: ("雾凇", "Rime fog"),
    51: ("小毛毛雨", "Light drizzle"), 53: ("毛毛雨", "Drizzle"), 55: ("浓毛毛雨", "Dense drizzle"),
    56: ("冻毛毛雨", "Light freezing drizzle"), 57: ("强冻毛毛雨", "Dense freezing drizzle"),
    61: ("小雨", "Slight rain"), 63: ("中雨", "Moderate rain"), 65: ("大雨", "Heavy rain"),
    66: ("冻雨", "Light freezing rain"), 67: ("强冻雨", "Heavy freezing rain"),
    71: ("小雪", "Slight snow"), 73: ("中雪", "Moderate snow"), 75: ("大雪", "Heavy snow"), 77: ("米雪", "Snow grains"),
    80: ("小阵雨", "Slight rain showers"), 81: ("阵雨", "Rain showers"), 82: ("强阵雨", "Violent rain showers"),
    85: ("小阵雪", "Slight snow showers"), 86: ("大阵雪", "Heavy snow showers"),
    95: ("雷雨", "Thunderstorm"), 96: ("雷雨伴小冰雹", "Thunderstorm, slight hail"), 97: ("强雷雨", "Heavy thunderstorm"),
    99: ("雷雨伴大冰雹", "Thunderstorm, heavy hail"),
}
RAIN_CODES = set(range(51, 68)) | {80, 81, 82, 95, 96, 97, 99}
SNOW_CODES = {71, 73, 75, 77, 85, 86}
# one ASCII word per code group, for the 21-character OLED line
WORD = {0: "clear", 1: "clear", 2: "cloudy", 3: "overcast", 45: "fog", 48: "fog"}

BAND_ZH = {"morning": "早上", "day": "白天", "dusk": "傍晚", "night": "夜里", "late": "深夜"}
BAND_EN = {"morning": "morning", "day": "daytime", "dusk": "dusk", "night": "night", "late": "late night"}
WEEKDAY_ZH = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
WEEKDAY_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def weather_word(w):
    """Short ASCII word for the device frame; 'no weather' when unknown (R: was the cryptic "wx?")."""
    if not w or not w.get("ok"):
        return "no weather"
    c = int(w.get("code", -1))
    if c in WORD:
        return WORD[c]
    if c in SNOW_CODES:
        return "snow"
    if c >= 95:
        return "storm"
    if c in RAIN_CODES:
        return "drizzle" if c < 60 else "rain"
    return "no weather"


# ------------------------------------------------------------------------------------------------ weather
def fetch_open_meteo(lat, lon, timeout=TIMEOUT_S):
    """The raw Open-Meteo answer (dict). Raises on any network / HTTP / JSON problem."""
    q = urllib.parse.urlencode({
        "latitude": f"{float(lat):.4f}", "longitude": f"{float(lon):.4f}",
        "current": "temperature_2m,weather_code,precipitation,rain,showers,snowfall,is_day",
        "daily": "sunrise,sunset", "timezone": "auto", "forecast_days": 1})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(f"{OPEN_METEO}?{q}", headers={"User-Agent": "duet-desk-companion/1.0"})
    with opener.open(req, timeout=timeout) as r:
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}")
        return json.loads(r.read(256 * 1024).decode("utf-8"))


def _local_time(s, tz):
    """'2026-11-28T07:00' (naive, the place's local time) -> aware datetime in tz."""
    return _dt.datetime.fromisoformat(str(s)).replace(tzinfo=tz)


def parse_weather(raw, fetched_at):
    """Open-Meteo answer -> the context's weather block plus sun times (aware datetimes or None)."""
    cur = raw["current"]
    code = int(cur["weather_code"])
    tz = _dt.timezone(_dt.timedelta(seconds=int(raw.get("utc_offset_seconds", 0))))
    sunrise = sunset = None
    try:
        sunrise = _local_time(raw["daily"]["sunrise"][0], tz)
        sunset = _local_time(raw["daily"]["sunset"][0], tz)
    except (KeyError, IndexError, TypeError, ValueError):
        pass
    num = lambda k: float(cur.get(k) or 0.0)  # noqa: E731
    zh, en = WMO.get(code, (f"天气代码 {code}", f"weather code {code}"))
    w = {"ok": True, "source": "open-meteo", "fetched_at": fetched_at.isoformat(timespec="seconds"),
         "observed_at": str(cur.get("time")), "place_timezone": raw.get("timezone"),
         "temp_c": float(cur["temperature_2m"]), "code": code, "label_zh": zh, "label_en": en,
         "precip_mm": num("precipitation"),
         "raining": code in RAIN_CODES or num("rain") + num("showers") > 0,
         "snowing": code in SNOW_CODES or num("snowfall") > 0,
         "is_day": (bool(cur["is_day"]) if cur.get("is_day") is not None else None)}
    return w, sunrise, sunset


class WeatherCache:
    """Per-place cache in front of a fetcher(lat, lon, timeout) -> raw dict. Times come from the caller's clock."""

    def __init__(self, fetcher=fetch_open_meteo):
        self.fetcher = fetcher
        self.lock = threading.Lock()
        self.entry = None          # (key, at_ts, weather, sunrise, sunset)
        self.fetches = 0

    def get(self, lat, lon, now):
        key = (round(float(lat), 4), round(float(lon), 4))
        ts = now.timestamp()
        with self.lock:
            e = self.entry
            if e and e[0] == key:
                ttl = CACHE_OK_S if e[2].get("ok") else CACHE_FAIL_S
                if 0 <= ts - e[1] < ttl:
                    return e[2], e[3], e[4]
            self.fetches += 1
            try:
                raw = self.fetcher(key[0], key[1], TIMEOUT_S)
                w, sr, ss = parse_weather(raw, now)
            except Exception as ex:                  # noqa: BLE001 - offline, timeout, bad answer: say so
                w, sr, ss = {"ok": False, "reason": f"{type(ex).__name__}: {ex}"[:200],
                             "source": "open-meteo", "tried_at": now.isoformat(timespec="seconds")}, None, None
            self.entry = (key, ts, w, sr, ss)
            return w, sr, ss


# ------------------------------------------------------------------------------------------------ time
def time_band(now, sunset=None):
    h = now.hour
    if h < 5:
        return "late"
    if h < 11:
        return "morning"
    if sunset is not None:
        d = (now - sunset).total_seconds()
        if -DUSK_HALF_S <= d <= DUSK_HALF_S:
            return "dusk"
        return "day" if d < 0 else "night"
    if h < 17:
        return "day"
    if h < 19:
        return "dusk"
    return "night"


def is_dark(now, sunrise, sunset):
    if sunrise is None or sunset is None:
        return None
    return not (sunrise <= now < sunset)


def build_context(now, weather, sunrise, sunset, place):
    band = time_band(now, sunset)
    return {
        "now_iso": now.isoformat(timespec="seconds"), "tz": now.tzname() or str(now.tzinfo),
        "weekday": WEEKDAY_EN[now.weekday()], "weekday_zh": WEEKDAY_ZH[now.weekday()],
        "time_band": band, "time_band_zh": BAND_ZH[band], "time_band_en": BAND_EN[band],
        "is_dark": is_dark(now, sunrise, sunset),
        "sunrise": sunrise.isoformat(timespec="minutes") if sunrise else None,
        "sunset": sunset.isoformat(timespec="minutes") if sunset else None,
        "location_label_zh": place.get("label_zh"), "location_label_en": place.get("label_en"),
        "location": {"lat": place.get("lat"), "lon": place.get("lon")},
        "weather": weather,
    }


def context_key(ctx):
    """'Same kind of context' for learning and echo: (time band, is_dark, raining)."""
    w = ctx.get("weather") or {}
    return (ctx.get("time_band"), ctx.get("is_dark"), bool(w.get("raining")) if w.get("ok") else None)


# ------------------------------------------------------------------------------------------------ recipes
def options(song):
    """{tb_id: {"vocals": [...], "accs": [...aligned only...], "rain": bool}} for one bundle song."""
    out = {}
    for tb in song.get("timebases", []) or []:
        accs = [a["id"] for a in tb.get("accompaniments", []) or [] if a.get("aligned", True) is not False]
        out[tb["id"]] = {"vocals": [v["id"] for v in tb.get("vocals", []) or []], "accs": accs,
                         "rain": any(l.get("id") == "rain" for l in tb.get("layers", []) or [])}
    return out


def recipe_exists(song, r, allow_unaligned=False):
    """True if the recipe exists in this song. Suggestions use aligned backings only; a recipe the owner chose
    (feedback, the page's report) may also name an unaligned backing (it plays on its own, voice muted)."""
    o = options(song).get(r.get("timebase"))
    if not o:
        return False
    accs = o["accs"]
    if allow_unaligned:
        for tb in song.get("timebases", []) or []:
            if tb.get("id") == r.get("timebase"):
                accs = [a.get("id") for a in tb.get("accompaniments", []) or []]
    return r.get("vocal") in o["vocals"] and r.get("accompaniment") in accs and (not r.get("rain") or o["rain"])


def _rule_picks(ctx, opts):
    """The rules-only choice per axis plus the reasons (zh, en)."""
    band = ctx["time_band"]
    dark = ctx.get("is_dark")
    w = ctx.get("weather") or {}
    raining = bool(w.get("ok") and w.get("raining"))
    rz, re_ = [], []
    tb = "night" if band in ("night", "late") and "night" in opts else "orig"
    if tb not in opts:
        tb = next(iter(opts))
    if tb == "night":
        rz.append(f"现在是{BAND_ZH[band]}：用慢一点、低一点的深夜版")
        re_.append(f"It is {BAND_EN[band]}: the slower, lower night version")
    else:
        rz.append(f"现在是{BAND_ZH[band]}：原速原调")
        re_.append(f"It is {BAND_EN[band]}: original tempo and key")
    soft = band in ("dusk", "night", "late") or dark is True or raining
    pref = ["piano_cello", "nodrums", "duet_arrangement", "orig"] if soft else \
        ["orig", "nodrums", "duet_arrangement", "piano_cello"]
    accs = opts[tb]["accs"]
    acc = next((a for a in pref if a in accs), accs[0] if accs else None)
    why = []
    if raining:
        why.append(("外面在下雨", "it is raining outside"))
    if dark is True:
        why.append(("天已经黑了", "it is dark outside"))
    elif dark is None:
        why.append(("不知道天黑没黑（没有天气数据）", "darkness unknown (no weather data)"))
    if soft:
        rz.append("伴奏选柔一点的：" + "，".join(x[0] for x in why) if why else "伴奏选柔一点的")
        re_.append("a softer backing: " + ", ".join(x[1] for x in why) if why else "a softer backing")
    else:
        rz.append("白天：用原来的伴奏")
        re_.append("daytime: the original backing")
    vocals = opts[tb]["vocals"]
    vocal = vocals[0] if vocals else None
    if band in ("dusk", "night", "late") and len(vocals) > 1:
        vocal = vocals[1]
        rz.append("晚上换一个声线")
        re_.append("evening: another voice")
    rain = bool(raining and opts[tb]["rain"])
    if rain:
        rz.append("真的在下雨：加上雨声")
        re_.append("it really is raining: rain layer on")
    return {"timebase": tb, "vocal": vocal, "accompaniment": acc, "rain": rain}, rz, re_


def _counts(entries, key, axis, value):
    g = c = 0
    for e in entries:
        if tuple(e.get("ctx_key", ())) != tuple(key):
            continue
        r = e.get("recipe") or {}
        if r.get(axis) == value:
            if e.get("verdict") == "good":
                g += 1
            elif e.get("verdict") == "change":
                c += 1
    return g, c


def suggest(song, ctx, feedback_entries=(), avoid=None):
    """The suggestion block of /api/product/context. `feedback_entries` = [{ctx_key, recipe, verdict, song}]."""
    opts = options(song)
    if not opts:
        return None
    rule, rz, re_ = _rule_picks(ctx, opts)
    key = list(context_key(ctx))
    ents = [e for e in feedback_entries if e.get("song") == song.get("id")]
    margins = []

    def pick(axis, cands, rule_val):
        scored = []
        for v in cands:
            g, c = _counts(ents, key, axis, v)
            scored.append((RULE_BONUS * (v == rule_val) + (g - c) / (g + c + 1), v == rule_val, v, g, c))
        scored.sort(key=lambda x: (-x[0], not x[1]))
        if len(scored) > 1:
            margins.append((scored[0][0] - scored[1][0], axis, scored[1][2]))
        return scored[0]

    tb = pick("timebase", list(opts), rule["timebase"])[2]
    o = opts[tb]
    r = {"timebase": tb}
    r["vocal"] = pick("vocal", o["vocals"], rule["vocal"] if rule["vocal"] in o["vocals"] else None)[2] \
        if o["vocals"] else None
    r["accompaniment"] = pick("accompaniment", o["accs"], rule["accompaniment"]
                              if rule["accompaniment"] in o["accs"] else None)[2] if o["accs"] else None
    rain_c = [False, True] if o["rain"] else [False]
    r["rain"] = bool(pick("rain", rain_c, rule["rain"] and o["rain"])[2])
    learned = r != rule
    lz, le = [], []
    if learned:
        lz.append("根据你之前在类似时刻的反馈调整过")
        le.append("adjusted from your earlier feedback at similar moments")
    if avoid and all(avoid.get(k) == r.get(k) for k in r):
        margins.sort()
        for _, axis, alt in margins:
            if axis == "timebase":
                continue
            r[axis] = alt
            lz.append("你刚说换个味：换了一个")
            le.append("you just asked for a change: switched one choice")
            learned = r != rule
            break
    n = sum(1 for e in ents if tuple(e.get("ctx_key", ())) == tuple(key))
    return dict(r, reasons_zh=rz + lz, reasons_en=re_ + le, learned=bool(learned),
                rule_recipe=rule, feedback_in_this_context=n)


# ------------------------------------------------------------------------------------------------ memory echo
def diary_adapter(date_str):
    """ADAPTER POINT (not used in this build): return a diary note for that date, or None. No diary is read."""
    return None


def echo(memory_entries, ctx, today):
    """The closest earlier GOOD moment for this context from a different calendar day, or None."""
    key = context_key(ctx)
    best = None
    for i, e in enumerate(memory_entries):
        if e.get("date") == today or e.get("verdict", "good") != "good":
            continue
        k = tuple(e.get("ctx_key", (None, None, None)))
        d = 2 * (k[0] != key[0]) + (k[1] != key[1]) + (k[2] != key[2])
        cand = (d, -i)
        if best is None or cand < best[0]:
            best = (cand, e)
    if best is None:
        return None
    e = best[1]
    k = e.get("ctx_key") or [None, None, None]
    band = k[0] if k[0] in BAND_ZH else None
    zh = f"那天{BAND_ZH[band] if band else ''}{'，下着雨' if k[2] else ''}，你说这样舒服"
    en = f"That {BAND_EN[band] if band else 'day'}{', in the rain' if k[2] else ''}, you said this felt good"
    return {"date": e["date"], "recipe": e.get("recipe"), "song": e.get("song"), "why_zh": zh, "why_en": en,
            "context_distance": best[0][0], "diary": diary_adapter(e["date"])}
