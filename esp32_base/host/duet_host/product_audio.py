"""Product audio: byte-range file serving and the server-side mix (PRODUCT_CONTRACT.md section 5).

    send_stream(handler, fileobj, size, ctype, cache_control, etag=None)   200 / 206 / 416, honours HEAD
    mix(songs_dir, loaded, song_id, tb_id, vocal_id, acc_id, rain) -> ("path", Path) | ("bytes", bytes)

Range: one range per request ("bytes=a-b", "bytes=a-", "bytes=-n"); a multi-range request gets the whole file
(200), an unsatisfiable one 416 with `Content-Range: bytes */size`. The body is streamed in 64 KB chunks.

Mix: vocal + accompaniment (+ rain layer, tiled if shorter) summed at unity gain, stereo 16-bit WAV at the bundle's
sr. Refused (MixError -> 400) when the accompaniment is `aligned: false` or any file's real frame count
(soundfile.info) differs from the timebase's `frames`. vocal may be "none" (backing only). Two passes over the
files in blocks of 65536 frames (peak first, then write), so memory stays at a few MB whatever the length; one
gain <= 1 keeps the sum at or below -1 dBFS (the bundle already guarantees vocal + accompaniment below -1 dBFS;
the rain layer can add to that). Cache: `songs/_cache/mix_<key>.wav`, key = hash of (bundle stamp, recipe); written
to a temp name and renamed. Nothing is ever deleted: when the cache folder holds more than CACHE_CAP_BYTES the mix is
made in memory and not stored.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import tempfile
import threading
from pathlib import Path

from . import product_bundle

CHUNK = 64 * 1024
BLOCK = 65536
CACHE_CAP_BYTES = 400 * 1024 * 1024
CEILING = 10 ** (-1.0 / 20)
_RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")
_KEY_LOCKS: dict = {}
_KL = threading.Lock()


class MixError(ValueError):
    pass


class NotFound(KeyError):
    """Unknown song / timebase / file of a recipe (-> 404)."""


def parse_range(header, size):
    """(start, end) inclusive, None for 'whole file', or 'bad' when unsatisfiable."""
    if not header:
        return None
    h = header.strip()
    if "," in h:
        return None
    m = _RANGE.match(h)
    if not m or (not m.group(1) and not m.group(2)):
        return "bad" if h.startswith("bytes=") else None
    a, b = m.group(1), m.group(2)
    if a:
        start = int(a)
        end = min(int(b), size - 1) if b else size - 1
    else:
        n = int(b)
        if n == 0:
            return "bad"
        start, end = max(0, size - n), size - 1
    if start >= size or start > end:
        return "bad"
    return start, end


def send_stream(handler, f, size, ctype, cache_control, etag=None):
    rng = parse_range(handler.headers.get("Range"), size)
    common = {"Accept-Ranges": "bytes", "Cache-Control": cache_control}
    if etag:
        common["ETag"] = etag
    if rng == "bad":
        handler.send_response(416)
        handler.send_header("Content-Range", f"bytes */{size}")
        handler.send_header("Content-Length", "0")
        for k, v in common.items():
            handler.send_header(k, v)
        handler.end_headers()
        return
    if rng is None:
        start, end, code = 0, size - 1, 200
    else:
        (start, end), code = rng, 206
    n = end - start + 1 if size else 0
    handler.send_response(code)
    handler.send_header("Content-Type", ctype)
    handler.send_header("Content-Length", str(n))
    if code == 206:
        handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
    for k, v in common.items():
        handler.send_header(k, v)
    handler.end_headers()
    if handler.command == "HEAD" or n <= 0:
        return
    f.seek(start)
    left = n
    while left > 0:
        chunk = f.read(min(CHUNK, left))
        if not chunk:
            break
        handler.wfile.write(chunk)
        left -= len(chunk)


def send_path(handler, path: Path, ctype, cache_control):
    st = path.stat()
    etag = f'"{st.st_size:x}-{st.st_mtime_ns:x}"'
    with open(path, "rb") as f:
        send_stream(handler, f, st.st_size, ctype, cache_control, etag)


# ------------------------------------------------------------------------------------------------ mix
def _key_lock(key):
    with _KL:
        return _KEY_LOCKS.setdefault(key, threading.Lock())


def _cache_bytes(folder: Path):
    try:
        return sum(p.stat().st_size for p in folder.glob("mix_*.wav"))
    except OSError:
        return 0


def resolve_recipe(loaded, song_id, tb_id, vocal_id, acc_id, rain):
    """[(role, Path)] after every check; raises NotFound (404) or MixError (400)."""
    b = loaded.bundle
    if product_bundle.song(b, song_id) is None:
        raise NotFound(f"unknown song {song_id!r}")
    tb = product_bundle.timebase(b, song_id, tb_id)
    if tb is None:
        raise NotFound(f"unknown timebase {tb_id!r} for song {song_id!r}")
    frames = int(tb["frames"])
    parts = []
    if vocal_id not in (None, "", "none"):
        v = product_bundle.item(tb, "vocals", vocal_id)
        if v is None:
            raise NotFound(f"unknown vocal {vocal_id!r} in timebase {tb_id!r}")
        parts.append(("vocal", v))
    a = product_bundle.item(tb, "accompaniments", acc_id)
    if a is None:
        raise NotFound(f"unknown accompaniment {acc_id!r} in timebase {tb_id!r}")
    if a.get("aligned", True) is False:
        raise MixError(f"accompaniment {acc_id!r} is not aligned with the vocals: it cannot be mixed with them")
    parts.append(("acc", a))
    if rain:
        r = product_bundle.item(tb, "layers", "rain")
        if r is None:
            raise NotFound(f"timebase {tb_id!r} has no rain layer")
        parts.append(("rain", r))
    import soundfile as sf
    out = []
    for role, it in parts:
        p = product_bundle.inside(loaded.folder, it.get("file", ""))
        if p is None or not p.is_file():
            raise NotFound(f"file of {role} {it.get('id')!r} is missing")
        info = sf.info(str(p))
        if info.samplerate != int(b["sr"]):
            raise MixError(f"{role} {it['id']!r} is {info.samplerate} Hz, bundle sr is {b['sr']}")
        if role != "rain" and info.frames != frames:
            raise MixError(f"{role} {it['id']!r} has {info.frames} frames, timebase has {frames}: not aligned")
        out.append((role, p, info.frames))
    return out, frames, int(b["sr"])


def _blocks(files, frames):
    """Yield stereo float32 blocks of the summed parts (rain tiled)."""
    import numpy as np
    import soundfile as sf
    handles = [(role, sf.SoundFile(str(p)), n) for role, p, n in files]
    try:
        pos = 0
        while pos < frames:
            m = min(BLOCK, frames - pos)
            acc = np.zeros((m, 2), dtype=np.float32)
            for role, h, n in handles:
                got = 0
                while got < m:
                    if role == "rain" and h.tell() >= n:
                        h.seek(0)
                    x = h.read(m - got, dtype="float32", always_2d=True)
                    if not len(x):
                        if role == "rain" and n > 0:
                            h.seek(0)
                            continue
                        break
                    if x.shape[1] == 1:
                        x = np.repeat(x, 2, axis=1)
                    acc[got:got + len(x)] += x[:, :2]
                    got += len(x)
            yield acc
            pos += m
    finally:
        for _, h, _ in handles:
            h.close()


def _render(files, frames, sr, target):
    import numpy as np
    import soundfile as sf
    peak = 0.0
    for blk in _blocks(files, frames):
        peak = max(peak, float(np.max(np.abs(blk))) if len(blk) else 0.0)
    gain = min(1.0, CEILING / peak) if peak > 0 else 1.0
    with sf.SoundFile(target, "w", samplerate=sr, channels=2, subtype="PCM_16", format="WAV") as out:
        for blk in _blocks(files, frames):
            out.write(blk * gain)
    return gain, peak


def mix(songs_dir, loaded, song_id, tb_id, vocal_id, acc_id, rain):
    files, frames, sr = resolve_recipe(loaded, song_id, tb_id, vocal_id, acc_id, rain)
    key = hashlib.sha1(f"{loaded.token}|{song_id}|{tb_id}|{vocal_id}|{acc_id}|{int(bool(rain))}".encode()).hexdigest()[:20]
    folder = Path(songs_dir) / "_cache"
    path = folder / f"mix_{key}.wav"
    with _key_lock(key):
        if path.is_file():
            return "path", path
        folder.mkdir(parents=True, exist_ok=True)
        if _cache_bytes(folder) > CACHE_CAP_BYTES:
            buf = io.BytesIO()
            _render(files, frames, sr, buf)
            return "bytes", buf.getvalue()
        fd, tmp = tempfile.mkstemp(prefix=f"mix_{key}.", suffix=".part", dir=str(folder))
        os.close(fd)
        _render(files, frames, sr, tmp)
        os.replace(tmp, path)
        return "path", path
