"""Duet 1.0 HTTP layer (V1_CONTRACT.md section 5), called by the hook in webapp.Handler for `/v1`, `/v1/...` and
`/api/v1/...`.

    dispatch(handler, app, method)                         what the hook calls (reads the body itself)
    handle_get(handler, app, path, query) -> bool          True = handled
    handle_post(handler, app, path, query, body) -> bool

Pages: GET /v1 (and /v1/) -> web/v1.html; GET /v1/static/<file> -> web/v1/<file> (plain file names only, so no path
escape; MIME by extension).
API (JSON unless noted): GET /api/v1/info, POST /api/v1/open, POST /api/v1/upload?name= (raw bytes <= 40 MB, else
413), POST /api/v1/render, GET /api/v1/stem?render=&stem= (audio/wav), POST /api/v1/ab, POST /api/v1/keys/start,
POST /api/v1/keys/note, GET|POST /api/v1/context, POST /api/v1/feedback, POST /api/v1/clientlog, plus
GET /api/v1/status (warm-up state, memory) and GET /api/v1/session?id=.
Errors: unknown session / render / keys / demo -> 404, bad JSON or bad values -> 400, too large -> 413, anything else
-> 500 with a short message and one line (with the traceback) in runs/v1_server.log. Always JSON {"error": "..."}.

State on the app object (created lazily, under one lock): v1_engine (Engine), v1_prefs (v1_state.Preferences at
`app.v1_prefs_path` or the default runs/v1_preferences.json), v1_context (the last Context posted). Log folder:
`app.v1_log_dir` or esp32_base/runs. The first /v1 or /api/v1/info request starts Engine.warm() in a background
thread (unless `app.v1_no_warm` is true) so the first click on a demo is fast.
"""
from __future__ import annotations

import json
import mimetypes
import re
import threading
import time
import traceback
import urllib.parse
from pathlib import Path

from . import v1_device, v1_engine, v1_state

VERSION = "1.0.0"
WEB = Path(__file__).resolve().parent / "web"
STATIC = WEB / "v1"
RUNS = Path(__file__).resolve().parents[2] / "runs"
MAX_UPLOAD = 40 * 1024 * 1024
MAX_JSON = 4 * 1024 * 1024
MAX_DRAIN = 256 * 1024 * 1024
CLIENT_LOG_CAP = 1024 * 1024
SERVER_LOG_CAP = 5 * 1024 * 1024
MIME = {".js": "application/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8", ".json": "application/json; charset=utf-8", ".svg": "image/svg+xml",
        ".png": "image/png", ".ico": "image/x-icon", ".txt": "text/plain; charset=utf-8",
        ".wav": "audio/wav", ".mp3": "audio/mpeg"}
SAFE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,120}$")

_STATE_LOCK = threading.Lock()
_LOG_LOCK = threading.Lock()


class HttpError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = int(code)
        self.msg = str(msg)


# ------------------------------------------------------------------------------------------------ app state
def engine(app):
    e = getattr(app, "v1_engine", None)
    if e is None:
        with _STATE_LOCK:
            e = getattr(app, "v1_engine", None)
            if e is None:
                e = v1_engine.Engine()
                app.v1_engine = e
    return e


def prefs(app):
    p = getattr(app, "v1_prefs", None)
    if p is None:
        with _STATE_LOCK:
            p = getattr(app, "v1_prefs", None)
            if p is None:
                p = v1_state.Preferences(getattr(app, "v1_prefs_path", None))
                app.v1_prefs = p
    return p


def context(app):
    c = getattr(app, "v1_context", None)
    if c is None:
        c = v1_state.context_from_json({})
        app.v1_context = c
    return c


def log_dir(app):
    return Path(getattr(app, "v1_log_dir", None) or RUNS)


def start_warm(app):
    if getattr(app, "v1_no_warm", False):
        return
    if getattr(app, "v1_warm_thread", None) is not None:
        return
    eng = engine(app)

    def run():
        try:
            eng.warm()
        except Exception as e:                      # noqa: BLE001 - logged, the page still works (just slower)
            server_log(app, f"warm-up failed: {type(e).__name__}: {e}", traceback.format_exc())

    th = threading.Thread(target=run, name="v1-warm", daemon=True)
    with _STATE_LOCK:
        if getattr(app, "v1_warm_thread", None) is not None:
            return
        app.v1_warm_thread = th
    th.start()


def _append_capped(path, text, cap):
    """Append text unless the file would grow beyond cap bytes. Returns True if written."""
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
        _append_capped(log_dir(app) / "v1_server.log", line, SERVER_LOG_CAP)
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


def _read_body(handler, cap):
    try:
        n = int(handler.headers.get("Content-Length") or 0)
    except ValueError:
        raise HttpError(400, "bad Content-Length")
    if n < 0:
        raise HttpError(400, "bad Content-Length")
    if n > cap:
        # drain (so the client gets this answer, not a reset), then refuse
        left = min(n, MAX_DRAIN)
        while left > 0:
            chunk = handler.rfile.read(min(left, 1 << 20))
            if not chunk:
                break
            left -= len(chunk)
        if n > MAX_DRAIN:
            handler.close_connection = True
        raise HttpError(413, f"too large: {n} bytes (limit {cap // (1024 * 1024)} MB)")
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
    """Entry point of the webapp hook. Never raises; always answers."""
    path = "?"
    try:
        url = urllib.parse.urlparse(handler.path)
        path, query = url.path, urllib.parse.parse_qs(url.query)
        if method in ("GET", "HEAD"):
            ok = handle_get(handler, app, path, query)
        elif method == "POST":
            cap = MAX_UPLOAD if path == "/api/v1/upload" else MAX_JSON
            ok = handle_post(handler, app, path, query, _read_body(handler, cap))
        else:
            raise HttpError(405, f"method {method} not allowed")
        if not ok:
            send_error(handler, 404, f"not found: {path}")
    except HttpError as e:
        send_error(handler, e.code, e.msg)
    except v1_engine.NotFound as e:
        send_error(handler, 404, e.args[0] if e.args else "not found")
    except (BrokenPipeError, ConnectionResetError):
        pass
    except ValueError as e:
        server_log(app, f"400 {method} {path}: {e}", traceback.format_exc())
        send_error(handler, 400, str(e))
    except Exception as e:                         # noqa: BLE001 - never leave the page without an answer
        server_log(app, f"500 {method} {path}: {type(e).__name__}: {e}", traceback.format_exc())
        try:
            send_error(handler, 500, f"server error: {type(e).__name__}: {e}")
        except Exception:                          # noqa: BLE001 - the connection is gone
            pass


# ------------------------------------------------------------------------------------------------ GET
def _static(handler, path):
    if path in ("/v1", "/v1/", "/v1/index.html"):
        f = WEB / "v1.html"
    elif path.startswith("/v1/static/"):
        name = urllib.parse.unquote(path[len("/v1/static/"):])
        if not SAFE_NAME.match(name) or ".." in name:
            raise HttpError(404, "not found")
        f = (STATIC / name).resolve()
        if f.parent != STATIC.resolve() or not f.is_file():
            raise HttpError(404, "not found")
    else:
        return False
    if not f.is_file():
        raise HttpError(404, "not found")
    ctype = MIME.get(f.suffix.lower()) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
    handler._send(200, f.read_bytes(), ctype)
    return True


def info(app):
    demos = [{"id": d["id"], "title_zh": d["title_zh"], "title_en": d["title_en"], "bpm": d["bpm"],
              "key_name": d["key_name"], "M": d["M"], "source": d["source"]}
             for d in v1_engine.v1_demos.list_demos()]
    e = engine(app)
    return {"version": VERSION, "demos": demos, "prisms": v1_state.prism_list(),
            "default_settings": v1_state.default_settings(), "stems": list(v1_engine.STEMS),
            "device": v1_device.device_status(), "frames_hz": v1_engine.FRAMES_HZ, "sr": v1_engine.SR,
            "tension_note_zh": "张力是相对这首曲子自身的（本曲 5% 分位 -> 0.08，95% 分位 -> 0.92）",
            "tension_note_en": "Tension is relative to this piece (its 5th percentile -> 0.08, 95th -> 0.92)",
            "warm": e.warm_state, "limits": {"upload_mb": MAX_UPLOAD // (1024 * 1024), "max_seconds": 90}}


def context_reply(app, ctx):
    return {"context": ctx.to_dict(), "settings": v1_state.settings_for(ctx, prefs(app))}


def handle_get(handler, app, path, query):
    if path == "/v1" or path.startswith("/v1/"):
        start_warm(app)
        return _static(handler, path)
    if path == "/api/v1/info":
        start_warm(app)
        send_json(handler, info(app))
    elif path == "/api/v1/stem":
        rid, stem = _q(query, "render"), _q(query, "stem")
        if not rid or not stem:
            raise HttpError(400, "need ?render=<id>&stem=<name>")
        data = engine(app).stem_wav(rid, stem)
        handler._send(200, data, "audio/wav", {"Accept-Ranges": "none"})
    elif path == "/api/v1/context":
        send_json(handler, context_reply(app, context(app)))
    elif path == "/api/v1/status":
        e = engine(app)
        send_json(handler, {"warm": e.warm_state, "warm_seconds": e.warm_seconds, "memory": e.memory(),
                            "stats": dict(e.stats)})
    elif path == "/api/v1/session":
        sid = _q(query, "id")
        if not sid:
            raise HttpError(400, "need ?id=<session>")
        send_json(handler, engine(app).session(sid))
    else:
        return False
    return True


# ------------------------------------------------------------------------------------------------ POST
def _settings_arg(b):
    s = b.get("settings")
    if s is not None and not isinstance(s, dict):
        raise HttpError(400, "settings must be an object")
    return s


def handle_post(handler, app, path, query, body):
    if path == "/api/v1/upload":
        if not body:
            raise HttpError(400, "empty upload")
        name = (_q(query, "name") or "upload")[:120]
        try:
            pk = int(_q(query, "pickup_beats", "0"))
        except ValueError:
            raise HttpError(400, "pickup_beats must be an integer")
        if body[:4] == b"MThd" or name.lower().endswith((".mid", ".midi")):
            send_json(handler, engine(app).open_midi(body, name, pickup_beats=pk))
        else:
            send_json(handler, engine(app).open_audio(body, name, pickup_beats=pk))
        return True
    if path == "/api/v1/clientlog":
        b = _json_body(body)
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "msg": str(b.get("msg", ""))[:8000],
               "stack": str(b.get("stack", "") or "")[:6000], "where": str(b.get("where", "") or "")[:200],
               "ua": str(handler.headers.get("User-Agent", ""))[:200]}
        try:
            written = _append_capped(log_dir(app) / "v1_client.log", json.dumps(rec, ensure_ascii=False) + "\n",
                                     CLIENT_LOG_CAP)
        except OSError:
            written = False
        send_json(handler, {} if written else {"logged": False})
        return True
    b = _json_body(body)
    e = engine(app) if path != "/api/v1/context" and path != "/api/v1/feedback" else None
    if path == "/api/v1/open":
        if b.get("demo") is not None:
            out = e.open_demo(str(b["demo"]), pickup_beats=b.get("pickup_beats"))
        elif b.get("notes") is not None:
            out = e.open_notes(b["notes"], bpm=b.get("bpm"), tonic=b.get("tonic"), name=b.get("name", "notes"),
                               M=b.get("M", 4), pickup_beats=b.get("pickup_beats", 0) or 0, mode=b.get("mode"))
        elif b.get("session") is not None:
            out = e.session(str(b["session"]))
        else:
            raise HttpError(400, "need {demo: name} or {notes: [...]}")
        send_json(handler, out)
    elif path == "/api/v1/render":
        if not b.get("session"):
            raise HttpError(400, "need session")
        send_json(handler, e.render(str(b["session"]), _settings_arg(b), loop=b.get("loop"), cycle=b.get("cycle", 0)))
    elif path == "/api/v1/ab":
        if not b.get("session"):
            raise HttpError(400, "need session")
        send_json(handler, e.ab(str(b["session"]), _settings_arg(b)))
    elif path == "/api/v1/keys/start":
        send_json(handler, {"keys": e.keys_start(b.get("tonic", 0), b.get("voice", "v1"), b.get("bpm"))})
    elif path == "/api/v1/keys/note":
        if not b.get("keys"):
            raise HttpError(400, "need keys")
        if "midi" not in b:
            raise HttpError(400, "need midi")
        send_json(handler, e.keys_note(str(b["keys"]), b["midi"], b.get("t", time.time())))
    elif path == "/api/v1/context":
        ctx = v1_state.context_from_json(b.get("context", b))
        app.v1_context = ctx
        send_json(handler, context_reply(app, ctx))
    elif path == "/api/v1/feedback":
        ctx = v1_state.context_from_json(b["context"]) if isinstance(b.get("context"), dict) else context(app)
        verdict = b.get("verdict")
        if verdict not in ("like", "dislike"):
            raise HttpError(400, "verdict must be 'like' or 'dislike'")
        s = b.get("settings")
        if s is None:
            s = v1_state.settings_for(ctx, prefs(app))
        elif not isinstance(s, dict):
            raise HttpError(400, "settings must be an object")
        try:
            out = prefs(app).feedback(ctx, s, verdict)
        except OSError as ex:
            raise RuntimeError(f"could not save preferences: {ex}")
        send_json(handler, out)
    else:
        return False
    return True
