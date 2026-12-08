"""/verify HTTP layer (VERIFY_CONTRACT.md section 4.2), called by the hook in webapp.Handler for `/verify`,
`/verify/...` and `/api/verify/...`.

    dispatch(handler, app, method)       what the hook calls (reads the body itself); never raises, always answers
    summary(app)                         the "verify" entry of /api/state (no session object is made for it)

Pages and files: GET /verify -> web/verify.html; GET /verify/static/<file> -> web/verify/<file> (plain names only);
GET /verify/audio/recorded/<stamp>/<path> -> songs/recorded/<stamp>/<path> (byte ranges, path-escape safe).
API:
    GET  /api/verify/state?since=<rev>&wait=<s <= 20>   long poll (never holds the link lock; ends when the client goes)
    GET  /api/verify/song?id=<source id>                 that source as a bundle-shaped song, every file with a "url"
    POST /api/verify/connect   {target: "auto" | "sim-live" | "none"}   200 {ok, found, board, error?}
    POST /api/verify/gesture   {gesture, simulated: true}               the page's buttons (logged simulated)
    POST /api/verify/intent    see verify_state.Machine.intent           200 {ok, rev, effects, state}
    POST /api/verify/now       {position_s, playing}                     the page's position while output is "mac"
    GET|POST /api/verify/notes {card, checks, text, labels?}             runs/verify_notes.json; ?format=text
    POST /api/verify/clientlog one line into runs/verify_client.log
Errors: {"error": "..."} with 400 / 404 / 413 / 500 (500 also writes one line to runs/verify_server.log).

Injectable on the app object (tests): verify_runs (state folder, default esp32_base/runs), product_songs (songs
folder), product_clock (wall clock, aware datetime), product_weather_fetch, verify_clock (monotonic),
verify_connector (target -> None, default app.connect), verify_engine_loader (default verify_engine.load).
"""
from __future__ import annotations

import json
import os
import re
import select
import shutil
import socket
import tempfile
import threading
import time
import traceback
import urllib.parse
from pathlib import Path

from . import product_audio, product_bundle, product_context, product_state, product_web
from . import verify_board, verify_engine, verify_state

HERE = Path(__file__).resolve().parent
WEB = HERE / "web"
STATIC = WEB / "verify"
ROOT = HERE.parents[1]
RUNS = ROOT / "runs"
MAX_JSON = 256 * 1024
WAIT_MAX = 20.0
CLIENT_LOG_CAP = 2 * 1024 * 1024
SERVER_LOG_CAP = 2 * 1024 * 1024
CARDS = ("m1", "m2", "m3", "cat", "top")
CARD_TITLES = {"m1": "Module 1 (press once: record and recognise)", "m2": "Module 2 (press twice: chords and backing)",
               "m3": "Module 3 (press three times: voice and cover key)", "cat": "Long press (cat)",
               "top": "Top bar / connection / output"}
KEY_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")
STAMP_RE = re.compile(r"^\d{8}_\d{6}$")
TARGETS = ("auto", "sim-live", "none")
_LOCK = threading.Lock()
_NOTES_LOCK = threading.Lock()
_LOG_LOCK = threading.Lock()
SOURCES_TTL_S = 1.0


class HttpError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code, self.msg = int(code), str(msg)


# ------------------------------------------------------------------------------------------------ the session
def runs_dir(app):
    return Path(getattr(app, "verify_runs", None) or RUNS)


LIBRARY_ID_RE = re.compile(r"^[a-z0-9_]{3,40}$")


class Catalog:
    """The sources of /verify and the `bundle` BoardPlayer gets: .bundle (dict with sr and songs: the installed
    bundle's songs, every valid songs/library/<id>/ song, the recorded take as id "recorded"), .folder / .token of the
    installed bundle, .song(id) and .file(song_id, rel) -> Path for any source (each resolves in its own folder)."""

    def __init__(self, ctx):
        self.ctx = ctx

    @property
    def loaded(self):
        return product_web.loaded(self.ctx.app)

    @property
    def folder(self):
        ld = self.loaded
        return ld.folder if ld else None

    @property
    def token(self):
        ld = self.loaded
        return ld.token if ld else None

    @property
    def bundle(self):
        ld = self.loaded
        b = dict(ld.bundle) if ld else {"sr": None, "songs": []}
        b["songs"] = [e["song"] for e in self.ctx.sources()]
        return b

    def entry(self, song_id):
        return next((e for e in self.ctx.sources() if e["id"] == song_id), None)

    def song(self, song_id):
        e = self.entry(song_id)
        return e["song"] if e else None

    def file(self, song_id, rel):
        e = self.entry(song_id)
        return product_bundle.inside(e["folder"], rel) if e and e.get("folder") else None


def library_sources(songs_dir, taken):
    """Every valid one-song folder songs/library/<id>/ (bundle.json, stems, DONE), as source entries. A folder
    without DONE, invalid, with more than one song, or whose id is already taken is skipped (listed in `skipped`)."""
    root = Path(songs_dir) / "library"
    out, skipped = [], []
    if not root.is_dir() or root.is_symlink():
        return out, skipped
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.is_symlink() or not LIBRARY_ID_RE.match(folder.name):
            continue
        if not (folder / "DONE").is_file():
            continue                                       # still being written: ignored until DONE
        b, errs, _ = product_bundle._cached_validate(folder)
        if b is None or len(b.get("songs", [])) != 1:
            skipped.append({"folder": folder.name, "errors": (errs or ["not exactly one song"])[:5]})
            continue
        if folder.name in taken:
            skipped.append({"folder": folder.name, "errors": ["id already used by another source"]})
            continue
        s = b["songs"][0]
        title = s.get("title") or folder.name
        song = dict(s, id=folder.name, entry_id=s.get("id"), kind="library", _sr=b.get("sr"))
        out.append({"id": folder.name, "title": title, "title_zh": s.get("title_zh") or title,
                    "title_en": s.get("title_en") or title, "title_ascii": s.get("title_ascii"), "kind": "library",
                    "artist": s.get("artist"), "origin": s.get("origin"),
                    "notes_zh": s.get("notes_zh") or b.get("notes_zh") or [],
                    "notes_en": s.get("notes_en") or b.get("notes_en") or [],
                    "song": song, "folder": folder, "url_base": f"/verify/audio/library/{folder.name}"})
        taken.add(folder.name)
    return out, skipped


class Ctx:
    def __init__(self, app):
        self.app = app
        self.recorded = None                       # {song, folder, stamp}
        self._src_cache = (0.0, None)
        self.library_skipped = []
        self.catalog = Catalog(self)
        clock = getattr(app, "verify_clock", None) or time.monotonic
        self.machine = verify_state.Machine(self.sources, clock=clock, wall=lambda: product_web.now(app))
        loader = getattr(app, "verify_engine_loader", None) or verify_engine.load
        self.engine = loader()
        self.machine.set_engine(self.engine.state, self.engine.note)
        self.hub = verify_board.Hub(app, self.machine, self.engine, songs_dir=lambda: product_web.songs_dir(app))
        self.hub.catalog_fn = lambda: self.catalog
        self.hub.on_recorded = self.on_recorded
        self.hub.on_library = lambda: setattr(self, "_src_cache", (0.0, None))
        self.hub.weather_fn = self.weather

    def sources(self):
        """Bundle songs, library songs, the recorded take. Re-read at most once a second (a new library folder
        appears without a restart)."""
        t = time.monotonic()
        at, val = self._src_cache
        if val is not None and t - at < SOURCES_TTL_S:
            return val
        out = []
        ld = product_web.loaded(self.app)
        if ld is not None:
            sr = ld.bundle.get("sr")
            for s in ld.bundle.get("songs", []):
                title = s.get("title") or s["id"]
                out.append({"id": s["id"], "title": title, "title_zh": s.get("title_zh") or title,
                            "title_en": s.get("title_en") or title, "title_ascii": s.get("title_ascii"),
                            "kind": "bundle", "artist": s.get("artist"), "origin": s.get("origin"),
                            "song": dict(s, _sr=sr, kind="bundle"), "folder": ld.folder,
                            "url_base": f"/product/audio/{ld.token}"})
        lib, self.library_skipped = library_sources(product_web.songs_dir(self.app),
                                                    {e["id"] for e in out} | {verify_state.RECORDED})
        out += lib
        if self.recorded:
            s = self.recorded["song"]
            out.append({"id": verify_state.RECORDED, "title": "the melody I just recorded",
                        "title_zh": "刚录的旋律", "title_en": "the melody I just recorded", "title_ascii": "my melody",
                        "kind": "recorded", "song": s, "folder": self.recorded["folder"],
                        "url_base": f"/verify/audio/recorded/{self.recorded['stamp']}"})
        self._src_cache = (t, out)
        return out

    def on_recorded(self, entry, folder, stamp):
        song = dict(entry, entry_id=entry.get("id"), id=verify_state.RECORDED, kind="recorded",
                    _sr=entry.get("sr") or 44100, stamp=stamp)
        self.recorded = {"song": song, "folder": Path(folder), "stamp": stamp}
        self._src_cache = (0.0, None)
        self.hub.player_song = None                # a new take keeps the id "recorded": load it again
        a = entry.get("analysis") if isinstance(entry.get("analysis"), dict) else {}
        chords = entry.get("chords") or a.get("chords") or []
        info = {"stamp": stamp, "key": entry.get("key") or a.get("key"), "bpm": entry.get("bpm"),
                "chords": [c if isinstance(c, str) else (c.get("label") or c.get("chord") or str(c))
                           for c in chords][:64] if isinstance(chords, list) else [],
                "note": entry.get("note")}
        self.machine.recorded_ready(song, info)

    def weather(self):
        app = self.app
        cfg = product_web.config(app)
        w, _, _ = product_web.weather_cache(app).get(cfg["lat"], cfg["lon"], product_web.now(app))
        if not w.get("ok"):
            return False, "weather offline", "天气连不上（离线）"
        t = w.get("temp_c")
        en = f"{product_context.weather_word(w)} {round(t)}C" if t is not None else product_context.weather_word(w)
        zh = (w.get("label_zh") or product_context.weather_word(w)) + (f" {round(t)} 度" if t is not None else "")
        return True, en, zh


def ctx_of(app):
    c = getattr(app, "verify_ctx", None)
    if c is None:
        with _LOCK:
            c = getattr(app, "verify_ctx", None)
            if c is None:
                c = Ctx(app)
                app.verify_ctx = c
    return c


def summary(app):
    c = getattr(app, "verify_ctx", None)
    if c is None:
        return {"session": False, "target": None, "note": "/verify has not been opened: it sends nothing to the board"}
    return c.hub.summary()


# ------------------------------------------------------------------------------------------------ replies
def send_json(handler, obj, code=200):
    body = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=_jdefault).encode()
    handler._send(code, body, "application/json; charset=utf-8")


def _jdefault(o):
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def send_error(handler, code, msg):
    handler._send(code, json.dumps({"error": str(msg)[:600]}, ensure_ascii=False).encode(),
                  "application/json; charset=utf-8")


def _read_body(handler, cap=MAX_JSON):
    try:
        n = int(handler.headers.get("Content-Length") or 0)
    except ValueError:
        raise HttpError(400, "bad Content-Length")
    if n < 0:
        raise HttpError(400, "bad Content-Length")
    if n > cap:
        left = min(n, 16 * 1024 * 1024)
        while left > 0:
            chunk = handler.rfile.read(min(left, 1 << 20))
            if not chunk:
                break
            left -= len(chunk)
        handler.close_connection = True
        raise HttpError(413, f"too large: {n} bytes (limit {cap})")
    return handler.rfile.read(n) if n else b""


def _json_body(raw):
    if not raw:
        return {}
    try:
        d = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise HttpError(400, f"bad JSON: {e}")
    if not isinstance(d, dict):
        raise HttpError(400, "JSON body must be an object")
    return d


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
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n" + "".join("    " + x + "\n" for x in tb.rstrip().splitlines())
    try:
        _append_capped(runs_dir(app) / "verify_server.log", line, SERVER_LOG_CAP)
    except OSError:
        pass


def client_gone(handler):
    """True when the client closed its side (a readable socket with nothing to read)."""
    try:
        sock = handler.connection
        r, _, _ = select.select([sock], [], [], 0)
        if not r:
            return False
        return sock.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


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
    except verify_state.Refused as e:
        ctx = getattr(app, "verify_ctx", None)
        send_json(handler, {"ok": False, "reason_zh": e.zh, "reason_en": e.en,
                            "state": state_view(ctx) if ctx else None})
    except verify_state.IntentError as e:
        send_error(handler, 400, str(e))
    except (BrokenPipeError, ConnectionResetError):
        pass
    except Exception as e:                         # noqa: BLE001 - never leave the page without an answer
        server_log(app, f"500 {method} {path}: {type(e).__name__}: {e}", traceback.format_exc())
        try:
            send_error(handler, 500, f"server error: {type(e).__name__}: {e}")
        except Exception:                          # noqa: BLE001
            pass


def _q(query, name, default=None):
    v = query.get(name)
    return v[0] if v else default


def _static(handler, path):
    if path in ("/verify", "/verify/", "/verify/index.html"):
        f = WEB / "verify.html"
        if not f.is_file():
            raise HttpError(404, "web/verify.html is not there yet")
    else:
        name = urllib.parse.unquote(path[len("/verify/static/"):])
        if not product_web.SAFE_NAME.match(name) or ".." in name:
            raise HttpError(404, "not found")
        f = STATIC / name
        if f.is_symlink() or not f.is_file() or f.resolve().parent != STATIC.resolve():
            raise HttpError(404, "not found")
    ctype = product_web.MIME.get(f.suffix.lower(), "application/octet-stream")
    handler._send(200, f.read_bytes(), ctype)
    return True


def _recorded_audio(handler, app, path):
    """/verify/audio/recorded/<stamp>/<rel> and /verify/audio/library/<id>/<rel>: path-safe, byte ranges."""
    kind = "recorded" if path.startswith("/verify/audio/recorded/") else "library"
    rest = path[len(f"/verify/audio/{kind}/"):]
    stamp, _, rel = rest.partition("/")
    stamp, rel = urllib.parse.unquote(stamp), urllib.parse.unquote(rel)
    if not (STAMP_RE if kind == "recorded" else LIBRARY_ID_RE).match(stamp):
        raise HttpError(404, "no such audio file")
    folder = product_web.songs_dir(app) / kind / stamp
    if kind == "library" and not (folder / "DONE").is_file():
        raise HttpError(404, "no such audio file")
    if not folder.is_dir() or folder.is_symlink():
        raise HttpError(404, "no such audio file")
    f = product_bundle.inside(folder, rel)
    if f is None or not f.is_file() or f.suffix.lower() not in product_bundle.AUDIO_EXT:
        raise HttpError(404, "no such audio file")
    product_audio.send_path(handler, f, product_web.MIME.get(f.suffix.lower(), "application/octet-stream"),
                            product_web.AUDIO_CACHE)


def _url_for(ctx, src_id, rel):
    e = ctx.catalog.entry(src_id)
    return f"{e['url_base']}/{rel}" if e and e.get("url_base") else None


def public_song(ctx, src_id):
    e = next((s for s in ctx.sources() if s["id"] == src_id), None)
    if e is None:
        return None
    s = {k: v for k, v in e["song"].items() if k not in ("analysis",) and not k.startswith("_")}
    s["timebases"] = json.loads(json.dumps(s.get("timebases", []), default=_jdefault))
    for tb in s["timebases"]:
        for key in product_bundle.FILE_LISTS:
            for it in tb.get(key, []) or []:
                if isinstance(it, dict) and "file" in it:
                    it["url"] = _url_for(ctx, src_id, it.pop("file"))
    s["kind"] = e["kind"]
    s["title"] = e["title"]
    s["sr"] = e["song"].get("_sr")
    for k in ("title_zh", "title_en", "artist", "origin", "notes_zh", "notes_en"):
        if e.get(k) is not None:
            s[k] = e[k]
    s["melody"] = song_melody(e["song"])
    return s


MELODY_MAX = 2000


def song_melody(song):
    """The song's melody notes as the analysis gives them (bundle shape: analysis.melody), at most MELODY_MAX."""
    a = song.get("analysis") if isinstance(song.get("analysis"), dict) else {}
    m = a.get("melody") or song.get("melody") or []
    return m[:MELODY_MAX] if isinstance(m, list) else []


def source_info(ctx, src_id):
    """What the page shows about the current source: title, artist, origin, notes, and its melody notes."""
    e = ctx.catalog.entry(src_id)
    if e is None:
        return None
    return {"id": e["id"], "kind": e["kind"], "title": e["title"], "title_zh": e.get("title_zh"),
            "title_en": e.get("title_en"), "artist": e.get("artist"), "origin": e.get("origin"),
            "notes_zh": e.get("notes_zh") or [], "notes_en": e.get("notes_en") or [],
            "melody": song_melody(e["song"])}


def media(ctx, snap):
    """The URLs of what the current recipe plays (for the page's Mac output)."""
    r = snap.get("recipe")
    src = snap.get("source")
    e = next((s for s in ctx.sources() if s["id"] == src), None)
    if not r or e is None:
        return None
    song = e["song"]
    tb = verify_state.timebase(song, r["timebase"]) or {}

    def url(key, iid):
        it = next((x for x in tb.get(key, []) or [] if isinstance(x, dict) and x.get("id") == iid), None)
        return _url_for(ctx, src, it["file"]) if it and it.get("file") else None
    un = verify_state.recipe_unaligned(song, r)
    return {"song": src, "timebase": r["timebase"],
            "vocal_url": None if un else url("vocals", r["vocal"]),
            "accompaniment_url": None if r["accompaniment"] == verify_state.NONE_ACC else url("accompaniments",
                                                                                              r["accompaniment"]),
            "rain_url": url("layers", "rain") if r.get("rain") else None,
            "aligned": not un, "loop": un, "tempo_ratio": verify_state.tempo_ratio(song, r["timebase"]),
            "gain_db": tb.get("gain_db")}


def state_view(ctx):
    snap = ctx.machine.snapshot()
    snap["media"] = media(ctx, snap)
    snap["source_info"] = source_info(ctx, snap.get("source"))
    snap["library_skipped"] = ctx.library_skipped
    snap["session"] = ctx.hub.summary()
    return snap


def handle_get(handler, app, path, query):
    if path == "/verify" or path in ("/verify/", "/verify/index.html") or path.startswith("/verify/static/"):
        return _static(handler, path)
    if path.startswith(("/verify/audio/recorded/", "/verify/audio/library/")):
        _recorded_audio(handler, app, path)
        return True
    if path == "/api/verify/state":
        ctx = ctx_of(app)
        try:
            since = int(_q(query, "since", "-1"))
        except ValueError:
            raise HttpError(400, "since must be an integer")
        try:
            wait = float(_q(query, "wait", "0"))
        except ValueError:
            raise HttpError(400, "wait must be a number of seconds")
        if wait != wait or wait < 0:
            raise HttpError(400, "wait must be >= 0")
        wait = min(wait, WAIT_MAX)
        if wait > 0 and since == ctx.machine.rev:   # since > rev: the server restarted, answer at once
            ctx.machine.wait_newer(since, wait, alive=lambda: not client_gone(handler))
            if client_gone(handler):
                handler.close_connection = True
                return True
        send_json(handler, state_view(ctx))
    elif path == "/api/verify/song":
        ctx = ctx_of(app)
        sid = _q(query, "id")
        s = public_song(ctx, sid) if sid else None
        if s is None:
            raise HttpError(404, f"unknown source {sid!r}")
        send_json(handler, s)
    elif path == "/api/verify/notes":
        notes = notes_load(app)
        if _q(query, "format") == "text":
            handler._send(200, notes_text(notes, notes_context(app)).encode("utf-8"), "text/plain; charset=utf-8")
        else:
            send_json(handler, notes)
    else:
        return False
    return True


# ------------------------------------------------------------------------------------------------ POST
def handle_post(handler, app, path, query, raw):
    if path == "/api/verify/clientlog":
        try:
            b = _json_body(raw)
        except HttpError:
            b = {"raw": raw[:4000].decode("utf-8", "replace")}
        rec = {"time": product_web.now(app).isoformat(timespec="seconds"),
               "line": json.dumps(b, ensure_ascii=False)[:4000]}
        try:
            ok = _append_capped(runs_dir(app) / "verify_client.log", json.dumps(rec, ensure_ascii=False) + "\n",
                                CLIENT_LOG_CAP)
        except OSError:
            ok = False
        send_json(handler, {"ok": bool(ok)})
        return True
    if not path.startswith("/api/verify/"):
        return False
    b = _json_body(raw)
    if path == "/api/verify/notes":
        send_json(handler, notes_post(app, b))
        return True
    ctx = ctx_of(app)
    m = ctx.machine
    if path == "/api/verify/connect":
        send_json(handler, connect(ctx, b.get("target"), via=request_origin(handler)))
    elif path == "/api/verify/gesture":
        g = b.get("gesture")
        with m.lock:
            fx = m.gesture(g, "page", simulated=True)
            ref = m.take_refusal()
        res = ctx.hub.perform(fx)
        out = {"ok": True, "rev": m.rev, "effects": res, "simulated": True}
        _refuse_or_fail(out, ref, res)
        out["state"] = state_view(ctx)
        send_json(handler, out)
    elif path == "/api/verify/intent":
        answer, fx = m.intent(b)
        res = []
        rest = []
        for e in fx:
            if e[0] == "cat_trial":
                res.append(cat_trial(ctx, e[1]["what"]))
            else:
                rest.append(e)
        res += ctx.hub.perform(rest)
        answer["effects"] = res
        if answer.get("ok"):
            _refuse_or_fail(answer, None, res)
        answer["state"] = state_view(ctx)
        send_json(handler, answer)
    elif path == "/api/verify/duo":
        op = b.get("op")
        if op not in ("reset", "long"):
            raise HttpError(400, "op must be reset or long")
        res = ctx.hub.perform([("duo", {"op": op})])
        send_json(handler, {"ok": all(r.get("ok") for r in res) if res else False, "effects": res,
                            "state": state_view(ctx)})
    elif path == "/api/verify/module":
        try:
            m.set_module(b.get("module"))
        except verify_state.IntentError as e:
            raise HttpError(400, str(e))
        send_json(handler, {"ok": True, "rev": m.rev, "state": state_view(ctx)})
    elif path == "/api/verify/m1":
        try:
            fx = m.m1_set(mode=b.get("mode"), tonic=b.get("tonic"))
        except verify_state.IntentError as e:
            raise HttpError(400, str(e))
        res = ctx.hub.perform(fx) if fx else []
        send_json(handler, {"ok": True, "rev": m.rev, "effects": res, "state": state_view(ctx)})
    elif path == "/api/verify/now":
        p = b.get("position_s")
        if isinstance(p, bool) or not isinstance(p, (int, float)) or p != p or p < 0:
            raise HttpError(400, "position_s must be a number >= 0")
        armed = b.get("armed")
        m.report_now(p, bool(b.get("playing")), None if armed is None else bool(armed))
        send_json(handler, {"ok": True, "rev": m.rev})
    else:
        return False
    return True


def _refuse_or_fail(out, ref, res):
    """ok false with reason_zh / reason_en when the machine refused or the board could not do it."""
    if ref:
        out.update(ok=False, reason_zh=ref[0], reason_en=ref[1])
        return
    bad = [r for r in res if r.get("ok") is False or r.get("ok") is None]
    if bad:
        en = "; ".join(f"{r.get('effect')}: {r.get('error')}" for r in bad)
        out.update(ok=False, reason_en=en, reason_zh="板子没做成：" + en)


def request_origin(handler):
    """Who sent a request, for the log: the page it came from (Referer path), else the client's name."""
    ref = str(handler.headers.get("Referer") or "")
    if ref:
        path = urllib.parse.urlparse(ref).path or "/"
        return f"page {path}"[:60]
    ua = str(handler.headers.get("User-Agent") or "").split(" ")[0]
    return (ua or "a client without User-Agent")[:60]


def connect(ctx, target, via=None):
    """The page's connect / disconnect. Says what it found whatever happens."""
    app, m, hub = ctx.app, ctx.machine, ctx.hub
    if target not in TARGETS:
        raise HttpError(400, f"target must be one of {', '.join(TARGETS)}")
    if not hub.connect_lock.acquire(timeout=15):
        raise HttpError(409, "another connect is still running")
    try:
        return _connect(ctx, target, via)
    finally:
        hub.connect_lock.release()


def _connect(ctx, target, via=None):
    app, m, hub = ctx.app, ctx.machine, ctx.hub
    found = found_now(app)
    hub.stop_thread()                              # before taking the link lock (app.connect / disconnect hold it)
    if target == "none":
        app.disconnect()
        m.board_disconnected("页面断开了", "disconnected by the page", "page")
        return {"ok": True, "found": found, "board": m.snapshot()["board"]}
    connector = getattr(app, "verify_connector", None) or app.connect
    try:
        connector(target)
    except Exception as e:                         # noqa: BLE001 - LinkError, serial errors: say them
        msg = f"{type(e).__name__}: {e}"
        m.board_disconnected(f"没连上（{target}）：{msg}", f"could not connect ({target}): {msg}", "page")
        return {"ok": False, "error": msg, "found": found, "board": m.snapshot()["board"]}
    lk = app.link
    if lk is None:
        return {"ok": False, "error": "no link after connecting", "found": found, "board": m.snapshot()["board"]}
    loader = getattr(app, "verify_engine_loader", None) or verify_engine.load
    ctx.engine = loader()
    hub.engine = ctx.engine
    m.set_engine(ctx.engine.state, ctx.engine.note)
    hub.start(lk, target, dict(app.link_info), via=via)
    fx = []
    if "spk" in m.board["cap"]:
        fx.append(("spk_gain", 0))                 # the stream gain starts at 0 on every connect
    if callable(getattr(lk, "take_settings", None)) and app.take_available():
        fx.append(("take_settings", {"volume": int(m.m1["volume"])}))   # the board's own take volume, once
    if m.output == "board":
        fx.append(("player", None))
    res = hub.perform(fx) if fx else []
    return {"ok": True, "found": found, "board": m.snapshot()["board"], "effects": res}


def found_now(app):
    from . import link as linkmod
    try:
        ports = linkmod.list_usb_serial()
    except Exception as e:                         # noqa: BLE001
        ports = [{"error": f"{type(e).__name__}: {e}"}]
    return {"usb_serial": ports,
            "board_ports": [p["device"] for p in ports if (p.get("vid"), p.get("pid")) ==
                            (linkmod.USB_VID, linkmod.USB_PID)],
            "simulator_built": linkmod.SIM_EXE.exists(), "simulator_path": str(linkmod.SIM_EXE)}


def cat_trial(ctx, what):
    """The product page's two quick trials, from the cat card: collect a note of today, the slow start."""
    app = ctx.app
    ld = product_web.loaded(app)
    cfg = product_web.config(app)
    if what == "note":
        t = product_web.now(app)
        song = product_web.current_song(ld, cfg) if ld else None
        res = product_state.day_add(product_web.runs_dir(app), t.date().isoformat(), t.isoformat(timespec="seconds"),
                                    "verify cat trial", False, "verify_page", song["id"] if song else None,
                                    product_web._song_melody_len(ld, song), cfg["threshold"])
        out = {"effect": "cat_trial", "what": what, "ok": True, "count": res["count"], "note_index": res["note_index"],
               "bloom_ready": res["bloom_ready"], "threshold": res["threshold"]}
    elif what == "slow_start":
        product_web._set_momentum(app, "start", True)
        mv = product_web.momentum_view(app, ld)
        out = {"effect": "cat_trial", "what": what, "ok": True, "mode": mv["mode"], "plan": mv["plan"],
               "demo": True}
    else:
        product_web._set_momentum(app, "stop", False)
        out = {"effect": "cat_trial", "what": what, "ok": True, "mode": "idle"}
    ctx.machine.cat_trial_done(what, {k: v for k, v in out.items() if k != "effect"})
    return out


# ------------------------------------------------------------------------------------------------ flaw notes
def notes_path(app):
    return runs_dir(app) / "verify_notes.json"


def notes_load(app):
    p = notes_path(app)
    empty = {"version": 1, "cards": {}, "updated": None}
    if not p.exists():
        return empty
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(d, dict) or not isinstance(d.get("cards"), dict):
            raise ValueError("not a notes object")
        return d
    except (OSError, ValueError) as e:
        return dict(empty, unreadable=f"{type(e).__name__}: {e}")


def _check_value(k, v):
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, str) and len(v) <= 40:
        return v
    raise HttpError(400, f"checks.{k} must be true, false, null or a short string")


def notes_post(app, b):
    """Validate the whole request first; then merge it into its card and write the file atomically."""
    card = b.get("card")
    if card not in CARDS:
        raise HttpError(400, f"card must be one of {', '.join(CARDS)}")
    checks = b.get("checks", {})
    if not isinstance(checks, dict) or len(checks) > 40:
        raise HttpError(400, "checks must be an object of at most 40 entries")
    for k, v in checks.items():
        if not KEY_RE.match(str(k)):
            raise HttpError(400, f"bad check name {k!r}")
        _check_value(k, v)
    labels = b.get("labels", {})
    if not isinstance(labels, dict) or len(labels) > 40 or any(
            not KEY_RE.match(str(k)) or not isinstance(v, str) or len(v) > 200 for k, v in labels.items()):
        raise HttpError(400, "labels must be an object {check name: text (<= 200 characters)}")
    if "text" in b and (not isinstance(b["text"], str) or len(b["text"]) > 4000):
        raise HttpError(400, "text must be a string of at most 4000 characters")
    if not checks and "text" not in b and not labels:
        raise HttpError(400, "nothing to save: give checks, labels or text")
    t = product_web.now(app).isoformat(timespec="seconds")
    with _NOTES_LOCK:
        p = notes_path(app)
        d = notes_load(app)
        if d.get("unreadable"):
            aside = p.with_name(f"verify_notes.unreadable-{time.strftime('%Y%m%d_%H%M%S')}.json")
            shutil.copy2(p, aside)                 # keep the bytes; never overwrite what could not be read
            d = {"version": 1, "cards": {}, "updated": None, "previous_unreadable_copied_to": aside.name}
        c = d["cards"].setdefault(card, {"checks": {}, "labels": {}, "text": "", "saves": 0})
        c.setdefault("checks", {}).update(checks)
        c.setdefault("labels", {}).update(labels)
        if "text" in b:
            c["text"] = b["text"]
        c["saves"] = int(c.get("saves", 0)) + 1
        c["updated"] = t
        d["updated"] = t
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix="verify_notes.", suffix=".tmp", dir=str(p.parent))
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    return {"ok": True, "card": card, "saved": c, "updated": t}


def notes_context(app):
    """What the flaw list is about: firmware (or none connected), bundle revision."""
    c = getattr(app, "verify_ctx", None)
    b = c.machine.board if c else {}
    if b.get("connected"):
        fw = f"{b.get('fw')} {b.get('ver')} on {'the simulator' if b.get('simulator') else 'the board'} ({b.get('port')})"
    else:
        fw = "no board connected now" + (f" (last: {b.get('fw')} {b.get('ver')})" if b.get("ver") else "")
    ld = product_web.loaded(app)
    bundle = f"revision {ld.bundle.get('revision')} ({ld.token})" if ld else "no bundle"
    return {"firmware": fw, "bundle": bundle}


def notes_text(d, info=None):
    """Every check of every card with its state (ticked / not ticked / not answered), then the note."""
    info = info or {}
    lines = ["Duet /verify flaw notes",
             f"last edit: {d.get('updated') or 'never'}",
             f"firmware: {info.get('firmware', '?')}",
             f"bundle: {info.get('bundle', '?')}", ""]
    if d.get("unreadable"):
        lines += [f"(the notes file could not be read: {d['unreadable']})", ""]
    for card in CARDS:
        c = (d.get("cards") or {}).get(card) or {}
        lines.append(f"[{card}] {CARD_TITLES[card]}" + (f"  (last edit {c['updated']})" if c.get("updated") else ""))
        checks = c.get("checks") or {}
        labels = c.get("labels") or {}
        keys = list(labels) + [k for k in checks if k not in labels]
        if not keys:
            lines.append("  (no checks saved for this card yet)")
        for k in keys:
            v = checks.get(k)
            state = {True: "ticked", False: "not ticked", None: "not answered"}.get(v, str(v)) \
                if not isinstance(v, str) else v
            lines.append(f"  - [{state}] {labels.get(k) or k}")
        text = (c.get("text") or "").strip()
        lines += (["  note: " + x for x in text.splitlines()] if text else ["  note: (none)"])
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
