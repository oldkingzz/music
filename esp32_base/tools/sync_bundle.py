"""Bring a result bundle onto the Mac (PRODUCT_CONTRACT.md sections 4 and 5).

    $PY tools/sync_bundle.py --session duet3            colab download of R/export_for_mac.tar, then unpack
    $PY tools/sync_bundle.py --from <dir or .tar>        the same from a local folder or tar
    options: --songs <songs dir> (default esp32_base/songs; tests pass a temporary one), --dry-run

Steps
 1. (--session) `colab download -s <session> /content/drive/MyDrive/duet_colab_run/export_for_mac.tar
    songs/_incoming/export_for_mac.download.tar`, then renamed to songs/_incoming/export_for_mac.tar (one tar on
    disk at a time: each download replaces the previous downloaded tar; nothing else is ever replaced).
 2. Check every member BEFORE writing anything: name starts with `export_for_mac/`, no absolute path, no `..`, only
    plain characters, only regular files and folders (no links, devices, fifos), total size <= MAX_BYTES, and
    enough free disk (total + 500 MB). A local folder is checked the same way (no symbolic links, regular files).
 3. Unpack into a new folder songs/_incoming/unpack_<time>/ (files are written one by one from the tar's file
    objects; tarfile.extract is never used, so no permissions, owners or links come along), with the
    `export_for_mac/` prefix stripped.
 4. Validate against section 4 (host/duet_host/product_bundle.validate, which also checks every audio header).
    Invalid: the folder stays in songs/_incoming/ for inspection, the errors are printed, exit code 1.
 5. If the newest stamped bundle already has a byte-identical bundle.json, nothing is unpacked at all (checked
    before step 3; exit 0). Otherwise a valid folder is renamed to songs/bundle/<YYYYMMDD_HHMMSS_r<revision>>/ (never overwritten). The
    running server picks it up on the next request.
 6. Summary: revision, songs, timebases, vocals / accompaniments per timebase, size, warnings.
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "host"))

from duet_host import product_bundle  # noqa: E402

REMOTE = "/content/drive/MyDrive/duet_colab_run/export_for_mac.tar"
PREFIX = "export_for_mac"
MAX_BYTES = 260 * 1024 * 1024        # contract: at most 200 MB; a little room, then refuse
FREE_MARGIN = 500 * 1024 * 1024


class SyncError(RuntimeError):
    pass


def _stamp_now():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def check_tar(path):
    """[(TarInfo, rel)] for every member to write; raises SyncError on anything unsafe."""
    out, total = [], 0
    with tarfile.open(path, "r:") as tf:
        for m in tf.getmembers():
            name = m.name
            if name.startswith("./"):
                name = name[2:]
            if name.rstrip("/") == PREFIX:
                if not m.isdir():
                    raise SyncError(f"member {m.name!r}: expected the {PREFIX}/ folder")
                continue
            if not name.startswith(PREFIX + "/"):
                raise SyncError(f"member {m.name!r} is outside {PREFIX}/")
            rel = name[len(PREFIX) + 1:].rstrip("/")
            if product_bundle.safe_rel(rel) is None:
                raise SyncError(f"member {m.name!r}: unsafe path")
            if m.issym() or m.islnk():
                raise SyncError(f"member {m.name!r} is a link")
            if not (m.isfile() or m.isdir()):
                raise SyncError(f"member {m.name!r} is not a regular file or folder")
            total += m.size if m.isfile() else 0
            out.append((m, rel))
    if total > MAX_BYTES:
        raise SyncError(f"tar holds {total / 1e6:.1f} MB, limit {MAX_BYTES / 1e6:.0f} MB")
    return out, total


def check_dir(src):
    """[(path, rel)] of the files of a local bundle folder (src itself or src/export_for_mac)."""
    src = Path(src)
    if (src / PREFIX).is_dir() and not (src / "bundle.json").exists():
        src = src / PREFIX
    if src.is_symlink() or not src.is_dir():
        raise SyncError(f"{src} is not a folder")
    out, total = [], 0
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src).as_posix()
        if product_bundle.safe_rel(rel) is None:
            raise SyncError(f"{rel!r}: unsafe path")
        if p.is_symlink():
            raise SyncError(f"{rel!r} is a symbolic link")
        if p.is_dir():
            continue
        if not p.is_file():
            raise SyncError(f"{rel!r} is not a regular file")
        total += p.stat().st_size
        out.append((p, rel))
    if total > MAX_BYTES:
        raise SyncError(f"folder holds {total / 1e6:.1f} MB, limit {MAX_BYTES / 1e6:.0f} MB")
    return out, total


def _free_ok(folder, need):
    free = shutil.disk_usage(folder).free
    if free < need + FREE_MARGIN:
        raise SyncError(f"not enough disk: {free / 1e9:.2f} GB free, need {(need + FREE_MARGIN) / 1e9:.2f} GB")


def unpack(source, dest):
    """Write the checked bundle into dest (a new folder). Returns bytes written."""
    source = Path(source)
    if source.is_file():
        members, total = check_tar(source)
        _free_ok(dest.parent, total)
        dest.mkdir(parents=True, exist_ok=False)
        with tarfile.open(source, "r:") as tf:
            for m, rel in members:
                target = dest / rel
                if m.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                with open(target, "xb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
        return total
    files, total = check_dir(source)
    _free_ok(dest.parent, total)
    dest.mkdir(parents=True, exist_ok=False)
    for p, rel in files:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "rb") as fi, open(target, "xb") as fo:
            shutil.copyfileobj(fi, fo, 1 << 20)
    return total


def download(session, incoming):
    incoming.mkdir(parents=True, exist_ok=True)
    part = incoming / "export_for_mac.download.tar"
    final = incoming / "export_for_mac.tar"
    cmd = ["colab", "download", "-s", session, REMOTE, str(part)]
    print("running:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    for line in (r.stdout + r.stderr).splitlines():
        if line.strip() and not line.startswith("[colab]"):
            print("  colab:", line)
    if r.returncode != 0 or not part.is_file():
        raise SyncError(f"colab download failed (exit {r.returncode})")
    os.replace(part, final)
    return final


def summary(folder, b, warns, total):
    lines = [f"bundle revision {b.get('revision')} ({b.get('source')}, created {b.get('created')}, sr {b.get('sr')}) "
             f"{total / 1e6:.1f} MB at {folder}"]
    for s in b.get("songs", []):
        lines.append(f"  song {s['id']}: {s.get('title')} / {s.get('artist')} [{s.get('license')}]"
                     f"{'' if isinstance(s.get('analysis'), dict) else ' (no analysis)'}")
        for tb in s.get("timebases", []):
            v = ", ".join(f"{x['id']}({x.get('kind')})" for x in tb.get("vocals", []))
            a = ", ".join(f"{x['id']}{'' if x.get('aligned', True) else '[not aligned]'}" for x in tb.get("accompaniments", []))
            lines.append(f"    {tb['id']}: {tb.get('frames')} frames ({tb.get('duration_s')} s); vocals {v}; backings {a}; "
                         f"layers {', '.join(x['id'] for x in tb.get('layers', []) or []) or '-'}")
    for w in warns:
        lines.append(f"  warning: {w}")
    return "\n".join(lines)


def _bundle_json_bytes(source):
    """bundle.json of the source without unpacking it (None if absent)."""
    source = Path(source)
    if source.is_file():
        with tarfile.open(source, "r:") as tf:
            for name in (PREFIX + "/bundle.json", "./" + PREFIX + "/bundle.json"):
                try:
                    m = tf.getmember(name)
                except KeyError:
                    continue
                if m.isfile() and m.size < 16 * 1024 * 1024:
                    return tf.extractfile(m).read()
        return None
    if (source / PREFIX).is_dir() and not (source / "bundle.json").exists():
        source = source / PREFIX
    f = source / "bundle.json"
    return f.read_bytes() if f.is_file() and not f.is_symlink() else None


def sync(source, songs_dir, dry_run=False):
    songs_dir = Path(songs_dir)
    incoming = songs_dir / "_incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    if Path(source).is_file():
        check_tar(source)                  # refuse a hostile tar before reading anything out of it
    newest = product_bundle.bundle_folders(songs_dir)
    bj = _bundle_json_bytes(source)
    if bj is not None and newest and (newest[0] / "bundle.json").is_file() and \
            (newest[0] / "bundle.json").read_bytes() == bj and (newest[0] / "DONE").is_file():
        print(f"already have this bundle as songs/bundle/{newest[0].name}; nothing new made")
        return 0, newest[0]
    base = f"unpack_{_stamp_now()}_{os.getpid()}"
    work, i = incoming / base, 1
    while work.exists():
        work, i = incoming / f"{base}_{i}", i + 1
    total = unpack(source, work)
    b, errs, warns = product_bundle.validate(work)
    if errs:
        print(f"INVALID bundle, left for inspection in {work}:")
        for e in errs[:40]:
            print("  -", e)
        return 1, work
    print(summary(work, b, warns, total))
    if dry_run:
        print(f"dry run: valid; not moved into songs/bundle/ (left in {work})")
        return 0, work
    root = songs_dir / "bundle"
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(5):
        stamp = f"{_stamp_now()}_r{int(b['revision'])}"
        target = root / stamp
        if not target.exists():
            break
        time.sleep(1.1)
    else:
        raise SyncError("could not find a free stamp")
    os.rename(work, target)
    print(f"installed as songs/bundle/{stamp} (the server uses it from the next request)")
    return 0, target


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bring the Colab result bundle onto the Mac (unpack + validate)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--session", help="colab session to download from (duet3)")
    g.add_argument("--from", dest="src", help="a local bundle folder or tar")
    ap.add_argument("--songs", default=str(ROOT / "songs"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        src = download(a.session, Path(a.songs) / "_incoming") if a.session else Path(a.src)
        code, _ = sync(src, a.songs, a.dry_run)
    except (SyncError, tarfile.TarError, OSError, subprocess.TimeoutExpired) as e:
        print(f"sync failed: {type(e).__name__}: {e}")
        return 2
    return code


if __name__ == "__main__":
    sys.exit(main())
