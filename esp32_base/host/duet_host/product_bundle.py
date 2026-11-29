"""Product bundle: find, validate and publish the result bundle (PRODUCT_CONTRACT.md section 4).

Layout on the Mac (`songs/` is git-ignored):

    songs/bundle/<stamp>/bundle.json, LICENSES.md, audio/..., DONE     one folder per sync, never overwritten
    songs/bundle_local/bundle.json, audio/..., DONE                     the Mac-made fallback (make_local_bundle.py)

`<stamp>` = `YYYYMMDD_HHMMSS_r<revision>`. The bundle's own files sit directly in the stamped folder (the tar's
`export_for_mac/` prefix is stripped by tools/sync_bundle.py). The fallback is addressed in URLs by the token
`local_r<revision>`.

    find_bundle(songs_dir) -> Loaded | None       newest valid stamped bundle, else the valid fallback, else None
    validate(folder, check_audio=True) -> (bundle | None, errors[list of str], warnings[list of str])
    public_bundle(loaded) -> dict                  section 5 `info.bundle`: songs without "analysis", file -> url
    resolve_file(songs_dir, token, rel) -> Path    path-safe file lookup for /product/audio/<token>/<rel>
    timebase(bundle, song_id, tb_id), song(bundle, song_id)

Validation is strict on what the page and the mixer rely on (ids, first timebase `orig`, first vocal `orig`, at
least one accompaniment, every file present, relative and inside the folder, aligned files exactly `frames` long
at `sr`) and lenient on everything else (missing lists and keys are allowed, per section 4). Only `soundfile.info`
is used to check audio (it reads the header, never the samples).
"""
from __future__ import annotations

import copy
import json
import re
import threading
from pathlib import Path

STAMP_RE = re.compile(r"^\d{8}_\d{6}_r\d+$")
LOCAL_RE = re.compile(r"^local_r\d+$")
SONG_ID_RE = re.compile(r"^[a-z0-9_]{3,32}$")
ITEM_ID_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")
PART_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,120}$")
AUDIO_EXT = (".flac", ".wav")
FILE_LISTS = ("vocals", "accompaniments", "layers", "stems_extra")

_LOCK = threading.Lock()
_CACHE: dict = {}          # (folder, mtime_ns, size) -> (bundle, errors, warnings)


class Loaded:
    """A validated bundle: folder, stamp token used in URLs, parsed bundle.json, warnings."""

    def __init__(self, folder: Path, token: str, bundle: dict, warnings: list, kind: str):
        self.folder = folder
        self.token = token
        self.bundle = bundle
        self.warnings = warnings
        self.kind = kind           # "colab" (stamped) or "local" (fallback)


# ------------------------------------------------------------------------------------------------ paths
def safe_rel(rel: str):
    """Split a bundle-relative path into parts; None if it is absolute, has '..', empty parts or odd characters."""
    if not isinstance(rel, str) or not rel or rel.startswith(("/", "\\")) or "\\" in rel or "\x00" in rel:
        return None
    parts = rel.split("/")
    for p in parts:
        if p in ("", ".", "..") or not PART_RE.match(p) or ".." in p:
            return None
    return parts


def inside(folder: Path, rel: str):
    """The file at `folder/rel` if rel is safe, no component is a symbolic link and it stays inside; else None."""
    parts = safe_rel(rel)
    if parts is None:
        return None
    cur = folder
    for p in parts:
        cur = cur / p
        if cur.is_symlink():
            return None
    try:
        real = cur.resolve()
        base = folder.resolve()
    except OSError:
        return None
    if base != real and base not in real.parents:
        return None
    return real


def bundle_folders(songs_dir: Path):
    """Stamped folders under songs/bundle, newest stamp first (stamps sort by time)."""
    root = Path(songs_dir) / "bundle"
    if not root.is_dir():
        return []
    out = [p for p in root.iterdir() if STAMP_RE.match(p.name) and p.is_dir() and not p.is_symlink()]
    return sorted(out, key=lambda p: p.name, reverse=True)


# ------------------------------------------------------------------------------------------------ validation
def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate(folder, check_audio=True):
    """(bundle or None, errors, warnings). bundle is None when errors is not empty."""
    folder = Path(folder)
    errors, warnings = [], []
    bj = folder / "bundle.json"
    if not (folder / "DONE").is_file():
        errors.append("DONE marker missing")
    if not bj.is_file() or bj.is_symlink():
        errors.append("bundle.json missing")
        return None, errors, warnings
    try:
        b = json.loads(bj.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        errors.append(f"bundle.json unreadable: {e}")
        return None, errors, warnings
    if not isinstance(b, dict):
        return None, errors + ["bundle.json is not an object"], warnings
    if b.get("schema") != 1:
        errors.append(f"schema must be 1, got {b.get('schema')!r}")
    if not isinstance(b.get("revision"), int) or isinstance(b.get("revision"), bool):
        errors.append("revision must be an integer")
    sr = b.get("sr")
    if not isinstance(sr, int) or isinstance(sr, bool) or not 8000 <= sr <= 192000:
        errors.append(f"sr must be an integer sample rate, got {sr!r}")
        sr = None
    songs = b.get("songs")
    if not isinstance(songs, list) or not songs:
        errors.append("songs must be a non-empty list")
        songs = []
    seen = set()
    for si, s in enumerate(songs):
        where = f"songs[{si}]"
        if not isinstance(s, dict):
            errors.append(f"{where} is not an object")
            continue
        sid = s.get("id")
        if not isinstance(sid, str) or not SONG_ID_RE.match(sid):
            errors.append(f"{where}.id {sid!r} does not match [a-z0-9_]{{3,32}}")
        elif sid in seen:
            errors.append(f"{where}.id {sid!r} repeated")
        seen.add(sid)
        where = f"song {sid}"
        ta = s.get("title_ascii")
        if ta is not None and (not isinstance(ta, str) or len(ta) > 21 or not ta.isascii()):
            warnings.append(f"{where}: title_ascii is not ASCII of at most 21 characters")
        tbs = s.get("timebases")
        if not isinstance(tbs, list) or not tbs:
            errors.append(f"{where}: timebases must be a non-empty list")
            continue
        tb_seen = set()
        for ti, tb in enumerate(tbs):
            if not isinstance(tb, dict):
                errors.append(f"{where}: timebases[{ti}] is not an object")
                continue
            tid = tb.get("id")
            if ti == 0 and tid != "orig":
                errors.append(f"{where}: the first timebase must be 'orig', got {tid!r}")
            if not isinstance(tid, str) or not ITEM_ID_RE.match(tid) or tid in tb_seen:
                errors.append(f"{where}: bad or repeated timebase id {tid!r}")
                continue
            tb_seen.add(tid)
            w = f"{where}/{tid}"
            frames = tb.get("frames")
            if not isinstance(frames, int) or isinstance(frames, bool) or frames <= 0:
                errors.append(f"{w}: frames must be a positive integer")
                frames = None
            if not _num(tb.get("tempo_ratio", 1.0)) or float(tb.get("tempo_ratio", 1.0)) <= 0:
                errors.append(f"{w}: tempo_ratio must be a positive number")
            vocals = tb.get("vocals", [])
            accs = tb.get("accompaniments")
            if not isinstance(vocals, list):
                errors.append(f"{w}: vocals must be a list")
                vocals = []
            if ti == 0 and (not vocals or not isinstance(vocals[0], dict) or vocals[0].get("id") != "orig"):
                errors.append(f"{w}: the first vocal of the first timebase must be 'orig'")
            if not isinstance(accs, list) or not accs:
                errors.append(f"{w}: accompaniments must be a non-empty list")
                accs = []
            for key in FILE_LISTS:
                lst = {"vocals": vocals, "accompaniments": accs}.get(key, tb.get(key, []))
                if not isinstance(lst, list):
                    errors.append(f"{w}: {key} must be a list")
                    continue
                ids = set()
                for it in lst:
                    if not isinstance(it, dict):
                        errors.append(f"{w}: an entry of {key} is not an object")
                        continue
                    iid = it.get("id")
                    if not isinstance(iid, str) or not ITEM_ID_RE.match(iid) or iid in ids:
                        errors.append(f"{w}: bad or repeated {key} id {iid!r}")
                        continue
                    ids.add(iid)
                    _check_file(folder, it, key, w, frames, sr, check_audio, errors, warnings)
    for k in ("refs", "models", "notes_zh", "notes_en"):
        if k in b and not isinstance(b[k], list):
            errors.append(f"{k} must be a list")
    return (None if errors else b), errors, warnings


def _check_file(folder, it, key, w, frames, sr, check_audio, errors, warnings):
    rel = it.get("file")
    label = f"{w}: {key} {it.get('id')}"
    f = inside(folder, rel) if isinstance(rel, str) else None
    if f is None:
        errors.append(f"{label}: file {rel!r} is not a safe relative path inside the bundle")
        return
    if not f.is_file():
        errors.append(f"{label}: file {rel} missing")
        return
    if f.suffix.lower() not in AUDIO_EXT:
        errors.append(f"{label}: file {rel} is not FLAC or WAV")
        return
    if not check_audio:
        return
    try:
        import soundfile as sf
        info = sf.info(str(f))
    except Exception as e:                      # noqa: BLE001 - any unreadable header is a bundle error
        errors.append(f"{label}: {rel} unreadable: {e}")
        return
    aligned = it.get("aligned", True) is not False and not it.get("loop")
    if sr and info.samplerate != sr:
        # an aligned file at another rate breaks the one-clock playback: error. An unaligned one (a generated backing
        # that plays on its own; the browser resamples on decode) only gets a warning, so one odd file cannot throw
        # away a whole new revision. The server mix refuses it either way.
        (errors if aligned else warnings).append(f"{label}: {rel} is {info.samplerate} Hz, bundle sr is {sr}")
    if aligned and frames and info.frames != frames:
        errors.append(f"{label}: {rel} has {info.frames} frames, timebase frames is {frames}")
    if key == "vocals" and info.channels != 1:
        warnings.append(f"{label}: vocal is not mono ({info.channels} channels)")


# ------------------------------------------------------------------------------------------------ loading
def _cached_validate(folder: Path):
    try:
        st = (folder / "bundle.json").stat()
        done = (folder / "DONE").exists()
    except OSError:
        return None, ["bundle.json missing"], []
    key = (str(folder), st.st_mtime_ns, st.st_size, done)
    with _LOCK:
        hit = _CACHE.get(key)
    if hit is not None:
        return hit
    res = validate(folder)
    with _LOCK:
        if len(_CACHE) > 64:
            _CACHE.clear()
        _CACHE[key] = res
    return res


def find_bundle(songs_dir):
    """The bundle the server uses: newest valid stamped folder, else the valid local fallback, else None.
    Cheap per call (a directory listing and stats; bundle.json is re-parsed only when it changed)."""
    songs_dir = Path(songs_dir)
    for folder in bundle_folders(songs_dir):
        b, errs, warns = _cached_validate(folder)
        if b is not None:
            return Loaded(folder, folder.name, b, warns, "colab")
    local = songs_dir / "bundle_local"
    if local.is_dir() and not local.is_symlink():
        b, errs, warns = _cached_validate(local)
        if b is not None:
            return Loaded(local, f"local_r{int(b.get('revision', 0))}", b, warns, "local")
    return None


def problems(songs_dir):
    """Why each candidate folder was skipped: [{folder, errors}] (for sync hints and the progress note)."""
    out = []
    songs_dir = Path(songs_dir)
    for folder in bundle_folders(songs_dir) + [songs_dir / "bundle_local"]:
        if folder.is_dir():
            _, errs, _ = _cached_validate(folder)
            if errs:
                out.append({"folder": str(folder.relative_to(songs_dir)), "errors": errs[:10]})
    return out


def resolve_file(songs_dir, token, rel):
    """The audio file for /product/audio/<token>/<rel>, or None (bad token, unsafe path, link, not audio)."""
    songs_dir = Path(songs_dir)
    if isinstance(token, str) and STAMP_RE.match(token):
        folder = songs_dir / "bundle" / token
    elif isinstance(token, str) and LOCAL_RE.match(token):
        folder = songs_dir / "bundle_local"
    else:
        return None
    if not folder.is_dir() or folder.is_symlink():
        return None
    f = inside(folder, rel)
    if f is None or not f.is_file() or f.suffix.lower() not in AUDIO_EXT:
        return None
    return f


# ------------------------------------------------------------------------------------------------ views
def audio_url(token, rel):
    return f"/product/audio/{token}/{rel}"


def public_bundle(ld: Loaded):
    """info.bundle (section 5): songs without "analysis", every "file" replaced by "url"."""
    b = ld.bundle
    songs = []
    for s in b.get("songs", []):
        s2 = {k: copy.deepcopy(v) for k, v in s.items() if k != "analysis"}
        s2["has_analysis"] = isinstance(s.get("analysis"), dict)
        for tb in s2.get("timebases", []):
            for key in FILE_LISTS:
                for it in tb.get(key, []) or []:
                    if isinstance(it, dict) and "file" in it:
                        it["url"] = audio_url(ld.token, it.pop("file"))
        songs.append(s2)
    return {"source": b.get("source", "colab" if ld.kind == "colab" else "local-fallback"),
            "revision": b.get("revision"), "created": b.get("created"), "stamp": ld.token, "sr": b.get("sr"),
            "songs": songs, "refs": b.get("refs", []), "models": b.get("models", []),
            "notes_zh": b.get("notes_zh", []), "notes_en": b.get("notes_en", []), "warnings": ld.warnings[:20]}


def song(bundle, song_id):
    for s in bundle.get("songs", []):
        if s.get("id") == song_id:
            return s
    return None


def timebase(bundle, song_id, tb_id):
    s = song(bundle, song_id)
    if s is None:
        return None
    for tb in s.get("timebases", []):
        if tb.get("id") == tb_id:
            return tb
    return None


def item(tb, key, item_id):
    for it in tb.get(key, []) or []:
        if isinstance(it, dict) and it.get("id") == item_id:
            return it
    return None
