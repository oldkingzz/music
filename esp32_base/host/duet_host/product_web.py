"""Product page HTTP layer (PRODUCT_CONTRACT.md section 5), called by the hook in webapp.Handler for `/product`,
`/product/...` and `/api/product/...`.

    dispatch(handler, app, method)       what the hook calls (reads the body itself); never raises, always answers

Pages: GET /product -> web/product.html; GET /product/static/<file> -> web/product/<file> (plain names only);
GET /product/audio/<stamp>/<path> -> bundle audio (byte ranges, long cache, path-escape safe).
API: see the table in PRODUCT_CONTRACT.md section 5 (and ROUTES below). JSON everywhere; errors {"error": "..."}
with 400 (bad input, refused mix), 404 (unknown song / file / route, no bundle), 413 (body > 1 MB), 500 (anything
else; one line with the traceback in runs/product_server.log).

Injectable on the app object (tests use all of them; the real server uses the defaults):
    app.product_runs           state folder (default esp32_base/runs)
    app.product_songs          songs folder (default esp32_base/songs)
    app.product_clock          () -> aware datetime (default: the Mac's local time)
    app.product_weather_fetch  (lat, lon, timeout) -> raw Open-Meteo dict (default product_context.fetch_open_meteo)
    app.product_idle_reader    () -> idle seconds (default product_state.read_idle_ioreg)
Lazy state on the app: product_weather (WeatherCache), product_streak, product_momentum.
Light by design: no numpy / librosa / engine import at module level (soundfile only inside the audio routes).
"""
from __future__ import annotations

import datetime as _dt
import json
import mimetypes
import re
import threading
import time
import traceback
import urllib.parse
from pathlib import Path

from . import product_audio, product_bundle, product_context, product_device, product_state

VERSION = "1.0.0"
HERE = Path(__file__).resolve().parent
WEB = HERE / "web"
STATIC = WEB / "product"
ROOT = HERE.parents[1]
RUNS = ROOT / "runs"
SONGS = ROOT / "songs"
MAX_JSON = 1024 * 1024
CLIENT_LOG_CAP = 2 * 1024 * 1024
SERVER_LOG_CAP = 5 * 1024 * 1024
SAFE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,120}$")
MIME = {".js": "application/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8", ".json": "application/json; charset=utf-8", ".svg": "image/svg+xml",
        ".png": "image/png", ".jpg": "image/jpeg", ".ico": "image/x-icon", ".txt": "text/plain; charset=utf-8",
        ".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".woff2": "font/woff2"}
AUDIO_CACHE = "public, max-age=31536000, immutable"
SYNC_CMD = "../duet_v0/.venv/bin/python tools/sync_bundle.py --session duet3"
_LOCK = threading.Lock()
_LOG_LOCK = threading.Lock()

ROUTES = [
    ("GET /api/product/info", "包、配置、设备画面", "bundle, config, device frame"),
    ("GET /product/audio/<stamp>/<path>", "音频文件（支持分段请求）", "audio files (byte ranges)"),
    ("GET /api/product/analysis?song=", "节拍、和弦、张力、旋律", "beats, chords, tension, melody"),
    ("GET /api/product/mix?song=&tb=&vocal=&acc=&rain=", "服务器混好的一条 WAV", "one server-mixed WAV"),
    ("GET /api/product/context", "此刻：时间、天气、天色、建议的演法", "now: time, weather, daylight, suggested recipe"),
    ("POST /api/product/feedback", "舒服 / 换个味", "feels good / change it"),
    ("GET /api/product/memory", "记住的好时刻和回响", "remembered good moments and the echo"),
    ("GET /api/product/day", "今天的小事账本", "today's ledger of small things"),
    ("POST /api/product/event", "记一件完成的小事（可由 git hook / shell 触发）", "log one finished task (git hook / shell)"),
    ("POST /api/product/settle", "结算今天", "settle today"),
    ("GET /api/product/activity", "键盘鼠标空闲秒数（不读按键内容）", "keyboard / mouse idle seconds (no key content)"),
    ("GET|POST /api/product/momentum", "起步 / 低落 模式", "start / low mode"),
    ("GET /api/product/device", "盒子会显示什么", "what the box would show"),
    ("POST /api/product/button", "按钮（短按 / 长按）", "button (short / long press)"),
    ("GET /api/product/plugins", "插件和状态", "plugins and their status"),
    ("POST /api/product/now", "页面报告正在放什么（盒子画面跟着它）", "the page reports what it plays (the box frame follows)"),
    ("POST /api/product/clientlog", "页面自检日志", "page self-check log"),
]
NOW_STATES = ("idle", "playing", "chime", "note", "settle", "bloom", "start", "low", "echo")
NOW_STALE_S = 120.0          # a page report older than this no longer drives the device frame
NOW_TRANSIENT_S = 15.0       # chime / note / settle / bloom / echo show this long, then playing / idle again


class HttpError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = int(code)
        self.msg = str(msg)


# ------------------------------------------------------------------------------------------------ app state
def runs_dir(app):
    return Path(getattr(app, "product_runs", None) or RUNS)


def songs_dir(app):
    return Path(getattr(app, "product_songs", None) or SONGS)


def now(app):
    c = getattr(app, "product_clock", None)
    t = c() if c else _dt.datetime.now().astimezone()
    if t.tzinfo is None:
        t = t.astimezone()
    return t


def _lazy(app, name, make):
    v = getattr(app, name, None)
    if v is None:
        with _LOCK:
            v = getattr(app, name, None)
            if v is None:
                v = make()
                setattr(app, name, v)
    return v


def weather_cache(app):
    return _lazy(app, "product_weather", lambda: product_context.WeatherCache(
        getattr(app, "product_weather_fetch", None) or product_context.fetch_open_meteo))


def streak(app):
    return _lazy(app, "product_streak", product_state.Streak)


def config(app):
    return product_state.load_config(runs_dir(app))


def loaded(app):
    return product_bundle.find_bundle(songs_dir(app))


def need_bundle(app):
    ld = loaded(app)
    if ld is None:
        raise HttpError(404, "no bundle: neither songs/bundle/<stamp>/ nor songs/bundle_local/ is valid "
                             "(run tools/make_local_bundle.py or tools/sync_bundle.py)")
    return ld


def current_song(ld, cfg, song_id=None):
    if ld is None:
        return None
    want = song_id or cfg.get("song")
    s = product_bundle.song(ld.bundle, want) if want else None
    if s is None and song_id:
        raise HttpError(404, f"unknown song {song_id!r}")
    return s or ld.bundle["songs"][0]


def _append_capped(path, text, cap):
    with _LOG_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        size = path.stat().st_size if path.exists() else 0
        data = text.encode("utf-8", "replace")
        if size + len(data) > cap:
            return False
        with open(path, "ab") as f:
            f.write(data)
        return True


def server_log(app, msg, tb=""):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n"
    if tb:
        line += "".join("    " + x + "\n" for x in tb.rstrip().splitlines())
    try:
        _append_capped(runs_dir(app) / "product_server.log", line, SERVER_LOG_CAP)
    except OSError:
        pass


# ------------------------------------------------------------------------------------------------ replies
def send_json(handler, obj, code=200):
    try:
        body = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as e:
        raise RuntimeError(f"reply is not valid JSON: {e}")
    handler._send(code, body, "application/json; charset=utf-8")


def send_error(handler, code, msg):
    body = json.dumps({"error": str(msg)[:500]}, ensure_ascii=False).encode("utf-8")
    handler._send(code, body, "application/json; charset=utf-8")


def _q(query, name, default=None):
    v = query.get(name)
    return v[0] if v else default


def _read_body(handler, cap=MAX_JSON):
    try:
        n = int(handler.headers.get("Content-Length") or 0)
    except ValueError:
        raise HttpError(400, "bad Content-Length")
    if n < 0:
        raise HttpError(400, "bad Content-Length")
    if n > cap:
        left = min(n, 64 * 1024 * 1024)
        while left > 0:
            chunk = handler.rfile.read(min(left, 1 << 20))
            if not chunk:
                break
            left -= len(chunk)
        handler.close_connection = True
        raise HttpError(413, f"too large: {n} bytes (limit {cap} bytes)")
    return handler.rfile.read(n) if n else b""


def _json_body(body):
    if not body:
        return {}
    try:
        d = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise HttpError(400, f"bad JSON: {e}")
    if not isinstance(d, dict):
        raise HttpError(400, "JSON body must be an object")
    return d


# ------------------------------------------------------------------------------------------------ dispatch
def dispatch(handler, app, method):
    path = "?"
    try:
        url = urllib.parse.urlparse(handler.path)
        path, query = url.path, urllib.parse.parse_qs(url.query)
        if method in ("GET", "HEAD"):
            ok = handle_get(handler, app, path, query)
        elif method == "POST":
            ok = handle_post(handler, app, path, query, _read_body(handler))
        else:
            raise HttpError(405, f"method {method} not allowed")
        if not ok:
            send_error(handler, 404, f"not found: {path}")
    except HttpError as e:
        send_error(handler, e.code, e.msg)
    except product_audio.NotFound as e:
        send_error(handler, 404, e.args[0] if e.args else "not found")
    except (BrokenPipeError, ConnectionResetError):
        pass
    except ValueError as e:                        # includes product_audio.MixError
        send_error(handler, 400, str(e))
    except Exception as e:                         # noqa: BLE001 - never leave the page without an answer
        server_log(app, f"500 {method} {path}: {type(e).__name__}: {e}", traceback.format_exc())
        try:
            send_error(handler, 500, f"server error: {type(e).__name__}: {e}")
        except Exception:                          # noqa: BLE001 - the connection is gone
            pass


# ------------------------------------------------------------------------------------------------ pages / files
def _static(handler, path):
    if path in ("/product", "/product/", "/product/index.html"):
        f = WEB / "product.html"
        if not f.is_file():
            raise HttpError(404, "web/product.html is not there yet")
    elif path.startswith("/product/static/"):
        name = urllib.parse.unquote(path[len("/product/static/"):])
        if not SAFE_NAME.match(name) or ".." in name:
            raise HttpError(404, "not found")
        f = STATIC / name
        if f.is_symlink() or not f.is_file() or f.resolve().parent != STATIC.resolve():
            raise HttpError(404, "not found")
    else:
        return False
    ctype = MIME.get(f.suffix.lower()) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
    handler._send(200, f.read_bytes(), ctype)
    return True


def _audio(handler, app, path):
    rest = path[len("/product/audio/"):]
    token, _, rel = rest.partition("/")
    rel = urllib.parse.unquote(rel)
    f = product_bundle.resolve_file(songs_dir(app), urllib.parse.unquote(token), rel)
    if f is None:
        raise HttpError(404, "no such audio file")
    product_audio.send_path(handler, f, MIME.get(f.suffix.lower(), "application/octet-stream"), AUDIO_CACHE)


# ------------------------------------------------------------------------------------------------ views
def context_now(app, ld=None, cfg=None, song_id=None):
    """song_id: the song the page has on screen (?song=); default the configured / first one."""
    cfg = cfg or config(app)
    t = now(app)
    w, sunrise, sunset = weather_cache(app).get(cfg["lat"], cfg["lon"], t)
    ctx = product_context.build_context(t, w, sunrise, sunset, cfg)
    song = current_song(ld, cfg, song_id) if ld else None
    if song is not None:
        fb = product_state.entries(runs_dir(app) / "product_feedback.json")
        ctx["suggestion"] = product_context.suggest(song, ctx, fb)
        ctx["song"] = song["id"]
    else:
        ctx["suggestion"] = None
        ctx["song"] = None
    return ctx


def memory_view(app, ctx):
    ents = product_state.entries(runs_dir(app) / "product_memory.json")
    today = ctx["now_iso"][:10]
    return {"entries": ents[-100:], "count": len(ents),
            "echo": product_context.echo(ents, ctx, today),
            "diary": {"connected": False, "note_en": "no diary is read in this build (adapter point: "
                                                     "product_context.diary_adapter)",
                      "note_zh": "这一版不读任何日记（接口位置：product_context.diary_adapter）"}}


def momentum_view(app, ld, ctx=None):
    m = getattr(app, "product_momentum", None) or {"mode": "idle"}
    mode = m.get("mode", "idle")
    out = {"mode": mode, "started_at": m.get("started_at"), "elapsed_s": None, "plan": None,
           "demo": bool(m.get("demo")), "rate_now": None}
    if mode != "idle":
        el = max(0.0, now(app).timestamp() - m["started_ts"])
        out["elapsed_s"] = round(el, 1)
        tbs = []
        recipe = None
        if ld is not None:
            song = current_song(ld, config(app))
            tbs = [tb["id"] for tb in song.get("timebases", [])]
            ctx = ctx or context_now(app, ld)
            sug = ctx.get("suggestion") or {}
            plan_tb = "night" if mode == "low" and "night" in tbs else "orig"
            recipe = _recipe_in_tb(song, plan_tb, sug)
        plan = product_state.momentum_plan(mode, out["demo"], tbs, recipe)
        if plan and recipe:
            q = urllib.parse.urlencode({"song": recipe["song"], "tb": recipe["timebase"], "vocal": recipe["vocal"]
                                        or "none", "acc": recipe["accompaniment"], "rain": int(bool(recipe["rain"]))})
            plan["mix_url"] = f"/api/product/mix?{q}"
        out["plan"] = plan
        out["rate_now"] = product_state.rate_at(plan, el)
    return out


def _recipe_in_tb(song, tb_id, sug):
    """The suggestion's vocal / accompaniment if they exist in timebase tb_id, else that timebase's first ones."""
    opts = product_context.options(song).get(tb_id)
    if not opts:
        return None
    v = sug.get("vocal") if sug.get("vocal") in opts["vocals"] else (opts["vocals"][0] if opts["vocals"] else None)
    a = sug.get("accompaniment") if sug.get("accompaniment") in opts["accs"] else (opts["accs"][0] if opts["accs"] else None)
    if a is None:
        return None
    return {"song": song["id"], "timebase": tb_id, "vocal": v, "accompaniment": a,
            "rain": bool(sug.get("rain") and opts["rain"])}


def page_report(app, ld, t):
    """The page's last POST /api/product/now if it is fresh and still names a recipe of the loaded bundle."""
    rep = getattr(app, "product_now", None)
    if not rep or ld is None:
        return None
    age = t.timestamp() - rep["ts"]
    if not (0 <= age <= NOW_STALE_S):
        return None
    s = product_bundle.song(ld.bundle, rep["song"])
    if s is None or not product_context.recipe_exists(s, rep["recipe"], allow_unaligned=True):
        return None
    out = dict(rep, age_s=round(age, 1), song_obj=s)
    # a transient state (chime, note, ...) has its own slot: the next plain "playing" report must not erase it
    tr = getattr(app, "product_now_transient", None)
    if tr and tr["song"] == rep["song"] and 0 <= t.timestamp() - tr["ts"] < NOW_TRANSIENT_S:
        out.update(state=tr["state"], detail=tr.get("detail"), age_s=round(t.timestamp() - tr["ts"], 1))
    return out


def device_view(app, ld=None, ctx=None):
    cfg = config(app)
    ctx = ctx or context_now(app, ld, cfg)
    t = now(app)
    song = current_song(ld, cfg) if ld else None
    sug = ctx.get("suggestion")
    rep = page_report(app, ld, t)
    if rep:
        song, sug = rep["song_obj"], rep["recipe"]
    mom = momentum_view(app, ld, ctx)
    day = product_state.day_view(product_state.day_load(runs_dir(app), t.date().isoformat()), cfg["threshold"])
    state = {"kind": "idle"}
    last = day["events"][-1] if day["events"] else None
    last_age = None
    if last:
        try:
            last_age = t.timestamp() - _dt.datetime.fromisoformat(last["t"]).timestamp()
        except (ValueError, TypeError):
            last_age = None
    transient = rep and rep["state"] in ("chime", "note", "settle", "bloom", "echo") and rep["age_s"] < NOW_TRANSIENT_S
    if mom["mode"] in ("start", "low"):
        state = {"kind": mom["mode"], "rate": mom["rate_now"]}
    elif last_age is not None and 0 <= last_age < 15:
        state = {"kind": "note", "count": day["count"], "threshold": day["threshold"]}
    elif transient:
        state = {"kind": rep["state"], "detail": rep.get("detail")}
    elif rep and rep["playing"]:
        state = {"kind": "playing"}
    elif not rep and t.minute == 0:
        state = {"kind": "chime"}
    else:
        e = memory_view(app, ctx)["echo"]
        if e:
            state = {"kind": "echo", "date": e["date"]}
    w = ctx.get("weather") or {}
    fr = product_device.frame(song, sug, t, product_context.weather_word(w), w.get("temp_c") if w.get("ok") else None,
                              state)
    fr["simulated_preview"] = True
    # where lines 2 and 4 come from: the page's own report of what it plays, or (no fresh report) the suggestion
    fr["source"] = "page" if rep else "suggestion"
    fr["report_age_s"] = rep["age_s"] if rep else None
    return fr


def info(app):
    ld = loaded(app)
    cfg = config(app)
    if ld is not None:
        bundle = product_bundle.public_bundle(ld)
    else:
        bundle = {"source": "none", "revision": None, "created": None, "stamp": None, "sr": None, "songs": [],
                  "refs": [], "models": [], "warnings": [],
                  "notes_zh": ["没有可用的音频包。"], "notes_en": ["No usable audio bundle."]}
    skipped = product_bundle.problems(songs_dir(app))
    using = "none" if ld is None else ("colab" if ld.kind == "colab" else "local-fallback")
    hint = {"using": using, "stamp": ld.token if ld else None,
            "command": SYNC_CMD, "skipped": skipped,
            "how_zh": "Colab 的结果包同步方法：在 esp32_base 下运行 " + SYNC_CMD + "；刷新页面后自动用最新的包。",
            "how_en": "To sync the Colab bundle run, inside esp32_base: " + SYNC_CMD + "; a reload uses the newest one."}
    return {"version": VERSION, "bundle": bundle, "config": cfg, "device": device_view(app, ld), "sync_hint": hint}


def plugins(app):
    ld = loaded(app)
    b = ld.bundle if ld else {}
    tbs = [tb for s in b.get("songs", []) for tb in s.get("timebases", [])]
    vocals = [v for tb in tbs for v in tb.get("vocals", [])]
    accs = [a for tb in tbs for a in tb.get("accompaniments", [])]
    colab = bool(ld and ld.kind == "colab")
    cfg = config(app)
    w, _, _ = weather_cache(app).get(cfg["lat"], cfg["lon"], now(app))
    try:
        reader = getattr(app, "product_idle_reader", None) or product_state.read_idle_ioreg
        reader()
        act_ok, act_err = True, ""
    except Exception as e:                         # noqa: BLE001
        act_ok, act_err = False, f"{type(e).__name__}: {e}"

    def p(id_, zh, en, where, status, dzh, den, iozh, ioen):
        return {"id": id_, "name_zh": zh, "name_en": en, "where": where, "status": status, "detail_zh": dzh,
                "detail_en": den, "io_zh": iozh, "io_en": ioen}

    has = lambda pred: any(pred(x) for x in accs)  # noqa: E731
    conv = converted_voices(b)
    triggers = [
        p("clock", "时钟", "Clock", "mac", "live", "Mac 的本地时间，分成 早上/白天/傍晚/夜里/深夜。",
          "The Mac's local time, in bands morning / day / dusk / night / late.", "无 → 时间段", "none -> time band"),
        p("weather", "天气", "Weather", "mac", "live" if w.get("ok") else "not_connected",
          "Open-Meteo，只发坐标，10 分钟缓存。" + ("" if w.get("ok") else "现在取不到：" + str(w.get("reason", ""))),
          "Open-Meteo, coordinates only, 10 min cache." + ("" if w.get("ok") else " Unavailable now: " + str(w.get("reason", ""))),
          "坐标 → 天气、日出日落", "coordinates -> weather, sunrise, sunset"),
        p("activity", "键鼠活动", "Keyboard / mouse activity", "mac", "live" if act_ok else "not_connected",
          "ioreg 的 HIDIdleTime：只看多久没碰，不读按键内容。" + ("" if act_ok else "读取失败：" + act_err),
          "HIDIdleTime from ioreg: how long since the last input, never what was typed." + ("" if act_ok else " Failed: " + act_err),
          "无 → 空闲秒数", "none -> idle seconds"),
        p("done_hook", "完成一件事（命令行）", "Task done (shell)", "mac", "live",
          "tools/duet_done.sh \"标签\" 记一笔；可挂在 git hook 或 shell 别名上。",
          "tools/duet_done.sh \"label\" logs one event; can sit in a git hook or a shell alias.",
          "标签 → 今天的一个音", "label -> one note of today"),
        p("page_buttons", "页面按钮", "Page buttons", "browser", "live",
          "“完成了一件小事”“舒服 / 换个味”“现在响一次”都是你手动按的，记录里会写明。",
          "'Done a small thing', 'feels good / change it', 'chime now' are manual presses and are logged as such.",
          "点击 → 事件 / 反馈", "click -> event / feedback"),
        p("device_button", "盒子上的按钮", "The box's button", "browser", "simulated",
          "页面上画的按钮，代替还没接上的实体按钮。", "A drawn button standing in for the physical one, not connected yet.",
          "短按 / 长按 → 起步 / 低落", "short / long press -> start / low"),
    ]
    audio_ml = [
        p("demucs", "分离人声和伴奏", "Stem separation", "colab", "precomputed" if colab else "not_connected",
          "Demucs htdemucs_ft 在 Colab T4 上跑好。" if colab else "后备包里没有分离（声音是合成的）。",
          "Demucs htdemucs_ft, run on a Colab T4." if colab else "Not in the local fallback (its sounds are synthesized).",
          "歌曲 → 人声、鼓、贝斯、其他", "song -> vocals, drums, bass, other"),
        p("seed_vc", "换声线", "Voice conversion", "colab", "precomputed" if conv else "not_connected",
          f"Seed-VC 唱歌模式，{len(conv)} 条转换声线已预先算好。" if conv else "还没有转换好的声线。",
          f"Seed-VC singing mode, {len(conv)} converted vocals precomputed." if conv else "No converted vocals yet.",
          "人声 + 参考声线 → 新声线", "vocal + reference voice -> new voice"),
        p("duet_hmm", "和弦与张力", "Chords and tension", "colab" if colab else "mac",
          "precomputed" if ld else "not_connected", "Duet 自己训练的 HMM 按拍判断和弦，算张力。",
          "Duet's own trained HMM: chord per beat, tension.", "音频 → 和弦、张力", "audio -> chords, tension"),
        p("piano_cello", "真钢琴 + 大提琴重编", "Piano and cello re-arrangement", "colab",
          "precomputed" if has(lambda a: a.get("id") == "piano_cello") else "not_connected",
          "FluidSynth + 采样音色，按原曲节拍和调渲染。", "FluidSynth with a sampled SoundFont, on the song's beats and key.",
          "和弦 + 节拍 → 伴奏", "chords + beats -> backing"),
        p("musicgen", "氛围重编（生成）", "Ambient re-imagining (generated)", "colab",
          "precomputed" if has(lambda a: a.get("kind") == "generated") else "not_connected",
          "MusicGen-melody 生成，和人声不对齐，单独播放。", "MusicGen-melody; not aligned with the voice, plays on its own.",
          "旋律 + 文字 → 30 秒音频", "melody + text -> 30 s audio"),
        p("night_version", "深夜慢版", "Night version", "colab" if colab else "mac",
          "precomputed" if any(tb.get("id") == "night" for tb in tbs) else "not_connected",
          "慢到 0.88 倍、低 2 个半音。", "Tempo x0.88, 2 semitones lower.", "全部文件 → 慢版", "all files -> slower version"),
        p("suggest", "此刻 → 演法", "Moment -> recipe", "mac", "live",
          "按时间段、天黑没黑、下没下雨选演法，再按你的反馈调。", "Rules on time band, darkness and rain, re-weighted by your feedback.",
          "此刻 → 声线、伴奏、速度、雨声", "moment -> voice, backing, timebase, rain"),
        p("server_mix", "服务器混音", "Server mix", "mac", "live", "把一条人声和一条伴奏混成一个 WAV，给变速播放用。",
          "Mixes one vocal and one backing into one WAV for the tempo-ramp player.", "配方 → WAV", "recipe -> WAV"),
        p("browser_mixer", "浏览器混音", "Browser mixer", "browser", "live", "所有对齐的文件同一时钟起播，切换只是交叉淡化。",
          "All aligned files start on one clock; switching is a crossfade.", "文件 → 扬声器", "files -> speakers"),
        p("box_synth", "盒子合成器（替身）", "Box synth (stand-in)", "browser", "simulated",
          "页面里的小合成器，代替板子自己的合成器弹单音和乐句。", "A small page synth standing in for the board's own synthesizer.",
          "音符 → 声音", "notes -> sound"),
    ]
    output = [
        p("browser_audio", "电脑扬声器", "Computer speakers", "browser", "live", "现在所有声音都从浏览器出。",
          "All sound currently comes out of the browser.", "音频 → 声音", "audio -> sound"),
        p("oled_preview", "OLED 预览", "OLED preview", "browser", "simulated", "页面画出盒子屏幕会显示的 4 行字。",
          "The page draws the 4 lines the box's screen would show.", "设备画面 → 画布", "device frame -> canvas"),
        p("board_oled", "板子 OLED", "Board OLED", "board", "not_connected", "固件还没有接收文字的消息。",
          "The firmware has no text message yet.", "4 行文字 → 屏幕", "4 lines -> screen"),
        p("board_rgb", "板子 RGB 灯", "Board RGB light", "board", "not_connected", "固件还没有接收颜色的消息。",
          "The firmware has no colour message yet.", "颜色 → 灯", "colour -> light"),
        p("board_speaker", "板子喇叭", "Board speaker", "board", "not_connected", "固件还不能播放包里的音频。",
          "The firmware cannot play bundle audio yet.", "音频 → 喇叭", "audio -> speaker"),
    ]
    return {"layers": [
        {"id": "triggers", "name_zh": "情境触发", "name_en": "Context triggers", "plugins": triggers},
        {"id": "audio_ml", "name_zh": "音频与模型", "name_en": "Audio & ML plugins", "plugins": audio_ml},
        {"id": "output", "name_zh": "输出端", "name_en": "Output endpoint", "plugins": output}],
        "api": [{"route": r, "zh": zh, "en": en} for r, zh, en in ROUTES]}


def converted_voices(bundle):
    """Distinct converted voices (song, vocal id): the night version of voice A is still voice A."""
    out = []
    for s in bundle.get("songs", []) or []:
        for tb in s.get("timebases", []) or []:
            for v in tb.get("vocals", []) or []:
                k = (s.get("id"), v.get("id"))
                if v.get("kind") == "converted" and k not in out:
                    out.append(k)
    return out


def activity(app):
    reader = getattr(app, "product_idle_reader", None) or product_state.read_idle_ioreg
    try:
        idle = float(reader())
    except Exception as e:                         # noqa: BLE001
        return {"ok": False, "reason": f"{type(e).__name__}: {e}"[:200], "source": "ioreg HIDIdleTime"}
    ts = now(app).timestamp()
    return {"ok": True, "idle_s": round(idle, 2), "active_streak_s": round(streak(app).update(ts, idle), 1),
            "active_threshold_s": product_state.ACTIVE_IDLE_S, "source": "ioreg HIDIdleTime",
            "note_en": "seconds since the last keyboard or mouse input; no key content is read; the streak is "
                       "sampled at request times"}


def _set_momentum(app, mode, demo):
    if mode == "stop":
        app.product_momentum = {"mode": "idle"}
    else:
        t = now(app)
        app.product_momentum = {"mode": mode, "started_at": t.isoformat(timespec="seconds"),
                                "started_ts": t.timestamp(), "demo": bool(demo)}


def _song_melody_len(ld, song):
    a = song.get("analysis") if song else None
    return len(a.get("melody") or []) if isinstance(a, dict) else 0


# ------------------------------------------------------------------------------------------------ GET
def handle_get(handler, app, path, query):
    if path.startswith("/product/audio/"):
        _audio(handler, app, path)
        return True
    if path == "/product" or path.startswith("/product/"):
        return _static(handler, path)
    if path == "/api/product/info":
        send_json(handler, info(app))
    elif path == "/api/product/analysis":
        ld = need_bundle(app)
        sid = _q(query, "song")
        s = current_song(ld, config(app), sid)
        a = s.get("analysis")
        if not isinstance(a, dict):
            raise HttpError(404, f"song {s['id']!r} has no analysis")
        send_json(handler, a)
    elif path == "/api/product/mix":
        ld = need_bundle(app)
        song, tb, acc = _q(query, "song"), _q(query, "tb", "orig"), _q(query, "acc")
        if not song or not acc:
            raise HttpError(400, "need ?song=&tb=&vocal=&acc=&rain=0|1")
        rain = _q(query, "rain", "0")
        if rain not in ("0", "1"):
            raise HttpError(400, "rain must be 0 or 1")
        kind, data = product_audio.mix(songs_dir(app), ld, song, tb, _q(query, "vocal", "orig"), acc, rain == "1")
        if kind == "path":
            product_audio.send_path(handler, data, "audio/wav", "no-cache")  # URL has no stamp
        else:
            import io
            product_audio.send_stream(handler, io.BytesIO(data), len(data), "audio/wav", "no-store")
    elif path == "/api/product/context":
        sid = _q(query, "song")
        ld = loaded(app)
        if sid and ld is None:
            raise HttpError(404, "no bundle")
        send_json(handler, context_now(app, ld, None, sid))
    elif path == "/api/product/memory":
        send_json(handler, memory_view(app, context_now(app, loaded(app))))
    elif path == "/api/product/day":
        cfg = config(app)
        send_json(handler, product_state.day_view(product_state.day_load(runs_dir(app), now(app).date().isoformat()),
                                                  cfg["threshold"]))
    elif path == "/api/product/activity":
        send_json(handler, activity(app))
    elif path == "/api/product/momentum":
        send_json(handler, momentum_view(app, loaded(app)))
    elif path == "/api/product/device":
        send_json(handler, device_view(app, loaded(app)))
    elif path == "/api/product/plugins":
        send_json(handler, plugins(app))
    else:
        return False
    return True


# ------------------------------------------------------------------------------------------------ POST
def _recipe_arg(r):
    if not isinstance(r, dict):
        raise HttpError(400, "recipe must be an object {timebase, vocal, accompaniment, rain}")
    out = {"timebase": r.get("timebase"), "vocal": r.get("vocal"), "accompaniment": r.get("accompaniment"),
           "rain": bool(r.get("rain"))}
    for k in ("timebase", "vocal", "accompaniment"):
        if not isinstance(out[k], str) or not out[k]:
            raise HttpError(400, f"recipe.{k} must be a non-empty string")
    return out


def handle_post(handler, app, path, query, body):
    if path == "/api/product/clientlog":
        try:
            b = _json_body(body)
        except HttpError:
            b = {"raw": body[:8000].decode("utf-8", "replace")}
        rec = {"time": now(app).isoformat(timespec="seconds"),
               "line": json.dumps(b, ensure_ascii=False)[:8000],
               "ua": str(handler.headers.get("User-Agent", ""))[:200]}
        try:
            written = _append_capped(runs_dir(app) / "product_client.log",
                                     json.dumps(rec, ensure_ascii=False) + "\n", CLIENT_LOG_CAP)
        except OSError:
            written = False
        send_json(handler, {"ok": bool(written)})
        return True
    if not path.startswith("/api/product/"):
        return False
    b = _json_body(body)
    if path == "/api/product/feedback":
        ld = need_bundle(app)
        cfg = config(app)
        song = current_song(ld, cfg, b.get("song") or None)
        recipe = _recipe_arg(b.get("recipe"))
        verdict = b.get("verdict")
        if verdict not in ("good", "change"):
            raise HttpError(400, "verdict must be 'good' or 'change'")
        if not product_context.recipe_exists(song, recipe, allow_unaligned=True):
            raise HttpError(400, f"recipe {recipe} does not exist in the loaded bundle")
        ctx = context_now(app, ld, cfg)
        t = now(app)
        w = ctx.get("weather") or {}
        entry = {"at": t.isoformat(timespec="seconds"), "date": t.date().isoformat(), "song": song["id"],
                 "recipe": recipe, "verdict": verdict, "ctx_key": list(product_context.context_key(ctx)),
                 "time_band": ctx["time_band"], "is_dark": ctx["is_dark"],
                 "raining": bool(w.get("raining")) if w.get("ok") else None,
                 "snowing": bool(w.get("snowing")) if w.get("ok") else None}
        runs = runs_dir(app)
        product_state.append_entry(runs / "product_feedback.json", entry)
        if verdict == "good":
            product_state.append_entry(runs / "product_memory.json", entry)
        mem = len(product_state.entries(runs / "product_memory.json"))
        fb = product_state.entries(runs / "product_feedback.json")
        sug = product_context.suggest(song, ctx, fb, avoid=recipe if verdict == "change" else None)
        send_json(handler, {"ok": True, "memory_count": mem, "suggestion": sug})
    elif path == "/api/product/now":
        ld = need_bundle(app)
        song = current_song(ld, config(app), b.get("song") or None)
        if not b.get("song"):
            raise HttpError(400, "song is required")
        recipe = _recipe_arg(b.get("recipe"))
        if not product_context.recipe_exists(song, recipe, allow_unaligned=True):
            raise HttpError(400, f"recipe {recipe} does not exist in the loaded bundle")
        state = b.get("state", "idle")
        if state not in NOW_STATES:
            raise HttpError(400, "state must be one of " + ", ".join(NOW_STATES))
        detail = b.get("detail")
        detail = product_device.ascii21(detail) if detail not in (None, "") else None
        t = now(app)
        app.product_now = {"ts": t.timestamp(), "at": t.isoformat(timespec="seconds"), "song": song["id"],
                           "recipe": recipe, "playing": bool(b.get("playing")), "state": state, "detail": detail}
        if state in ("chime", "note", "settle", "bloom", "echo"):
            app.product_now_transient = dict(app.product_now)
        send_json(handler, {"ok": True, "at": app.product_now["at"], "stale_after_s": NOW_STALE_S})
    elif path == "/api/product/event":
        if b.get("type", "done") != "done":
            raise HttpError(400, "type must be 'done'")
        ld = loaded(app)
        cfg = config(app)
        song = current_song(ld, cfg) if ld else None
        t = now(app)
        label = str(b.get("label") or "done")[:80]
        src = str(b.get("source") or "http")[:32]
        out = product_state.day_add(runs_dir(app), t.date().isoformat(), t.isoformat(timespec="seconds"), label,
                                    bool(b.get("simulated", False)), src, song["id"] if song else None,
                                    _song_melody_len(ld, song), cfg["threshold"])
        send_json(handler, out)
    elif path == "/api/product/settle":
        t = now(app)
        send_json(handler, product_state.day_settle(runs_dir(app), t.date().isoformat(),
                                                    t.isoformat(timespec="seconds"), config(app)["threshold"]))
    elif path == "/api/product/momentum":
        action = b.get("action")
        if action not in ("start", "low", "stop"):
            raise HttpError(400, "action must be 'start', 'low' or 'stop'")
        _set_momentum(app, action, b.get("demo", False))
        send_json(handler, momentum_view(app, loaded(app)))
    elif path == "/api/product/button":
        press = b.get("press")
        if press not in ("short", "long"):
            raise HttpError(400, "press must be 'short' or 'long'")
        cur = (getattr(app, "product_momentum", None) or {}).get("mode", "idle")
        demo = b.get("demo", (getattr(app, "product_momentum", None) or {}).get("demo", False))
        if press == "long":
            action = "low"
        else:
            action = "start" if cur == "idle" else "stop"
        _set_momentum(app, action, demo)
        out = momentum_view(app, loaded(app))
        out.update({"press": press, "action": action, "simulated": bool(b.get("simulated", True))})
        send_json(handler, out)
    else:
        return False
    return True
