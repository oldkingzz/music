#!/usr/bin/env python3
"""Duet: one launcher for macOS, Windows and Linux. It uses the Python standard library only.

    python duet.py setup            make .venv here and install requirements.txt (once per computer)
    python duet.py check            what is ready on this computer: Python, packages, board, songs, colab
    python duet.py panel            start the panel, connect the board, keep it connected (Ctrl-C stops)
    python duet.py cloud up         start the Colab worker (needed for the cloud features); also: status, down

On Windows type `py duet.py ...` if `python` is not found. Step by step: SETUP.md.

What `panel` does besides starting the server (tools/run_panel.sh only starts it):
  * connects the board as soon as one is plugged in, and again after the cable was loose;
  * after every connection sets the two volumes (the board mutes its speaker stream on each new connection);
  * if songs/fixed_s1/long_press.wav exists (and optionally four_presses.wav), turns the one-take flow on.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE / ".venv"
VENV_PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PACKAGES = ("numpy", "scipy", "soundfile", "serial", "mido")      # import names of requirements.txt
FIXED = HERE / "songs" / "fixed_s1"


def say(*a):
    print(*a, flush=True)


def child_env():
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"            # the code, the page and the logs contain Chinese; Windows defaults to a local code page
    env["PYTHONIOENCODING"] = "utf-8"
    for k in list(env):                # the panel talks to 127.0.0.1 only: a proxy setting must not catch that
        if k.lower() == "no_proxy":
            del env[k]
    env["NO_PROXY"] = "127.0.0.1,localhost"
    return env


def need_venv():
    if not VENV_PY.exists():
        sys.exit(f"No .venv yet. Run first:   {Path(sys.executable).name} duet.py setup")


# ------------------------------------------------------------------------------------------------------------ setup
def cmd_setup(a):
    v = sys.version_info
    say(f"Python {v.major}.{v.minor}.{v.micro} at {sys.executable}")
    if not (3, 11) <= (v.major, v.minor) <= (3, 13):
        say("  note: Duet was developed on Python 3.11. 3.11, 3.12 or 3.13 are the safe choices; this one may still work.")
    if not VENV_PY.exists():
        say(f"making {VENV} ...")
        subprocess.check_call([sys.executable, "-m", "venv", str(VENV)])
    say("installing the packages of requirements.txt (about 250 MB, a few minutes) ...")
    subprocess.check_call([str(VENV_PY), "-m", "pip", "install", "--upgrade", "pip"], env=child_env())
    subprocess.check_call([str(VENV_PY), "-m", "pip", "install", "-r", str(HERE / "requirements.txt")], env=child_env())
    say("\nsetup done. Next:   python duet.py check")


# ------------------------------------------------------------------------------------------------------------ check
def board_ports():
    code = ("import sys, json; sys.path.insert(0, 'host'); from duet_host import link; "
            "print(json.dumps({'boards': link.find_board_ports(), 'all': link.list_usb_serial()}))")
    out = subprocess.run([str(VENV_PY), "-c", code], cwd=str(HERE), env=child_env(), capture_output=True, text=True,
                         encoding="utf-8", timeout=30)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip().splitlines()[-1] if out.stderr.strip() else "could not list the ports")
    return json.loads(out.stdout.strip().splitlines()[-1])


def fixed_songs():
    files = [FIXED / "long_press.wav", FIXED / "four_presses.wav"]
    return [f for f in files if f.is_file()] if files[0].is_file() else []


def cmd_check(a):
    ok = True
    say(f"system         {sys.platform}, Python {sys.version.split()[0]}")
    if not VENV_PY.exists():
        say("packages       NOT READY: no .venv. Run:  python duet.py setup")
        return 1
    code = "import importlib, sys\nbad = []\nfor m in %r:\n    try: importlib.import_module(m)\n    except Exception as e: bad.append(m + ' (' + type(e).__name__ + ')')\nprint(','.join(bad))" % (PACKAGES,)
    out = subprocess.run([str(VENV_PY), "-c", code], env=child_env(), capture_output=True, text=True, encoding="utf-8")
    bad = out.stdout.strip()
    say("packages       " + ("ok" if not bad and out.returncode == 0 else "NOT READY: " + (bad or out.stderr.strip()[-200:]) + ". Run:  python duet.py setup"))
    ok &= not bad and out.returncode == 0
    try:
        p = board_ports()
        if len(p["boards"]) == 1:
            say(f"board          ok: {p['boards'][0]}")
        elif not p["boards"]:
            others = ", ".join(f"{x['device']} ({x['vid']:04X}:{x['pid']:04X})" for x in p["all"]) or "none"
            say(f"board          not plugged in (looking for USB id 303A:1001; other USB serial ports: {others})")
        else:
            say(f"board          more than one: {p['boards']}. The panel connects only when exactly one is plugged in.")
    except Exception as e:                                   # noqa: BLE001
        say(f"board          could not look: {e}")
        ok = False
    fs = fixed_songs()
    say("one-take songs " + (", ".join(f.name for f in fs) if fs else
                             "none (songs/fixed_s1/long_press.wav is missing): a long press runs the two-take flow"))
    lib = HERE / "songs" / "library"
    n = len([d for d in lib.iterdir() if (d / "DONE").is_file()]) if lib.is_dir() else 0
    say(f"song library   {n} song(s) in songs/library" + ("" if n else " (it fills up as you make songs with the cloud features)"))
    colab = os.environ.get("DUET_COLAB_BIN") or shutil.which("colab")
    say("colab tool     " + (colab if colab else "not installed: only needed for the cloud features (SETUP.md, part 4)"))
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------------------ panel
def api(port, path, body=None, timeout=25):
    url = f"http://127.0.0.1:{port}{path}"
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))     # never through a proxy
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def keeper(port, spk, take_volume, stop):
    """Connect the board when it is there and not connected; after each new connection set the volumes."""
    told = None
    while not stop.is_set():
        try:
            st = api(port, "/api/verify/state", timeout=5)
        except Exception:                                    # noqa: BLE001 - the server is starting or stopping
            stop.wait(1.0)
            continue
        if not st.get("board", {}).get("connected"):
            try:
                r = api(port, "/api/verify/connect", {"target": "auto"})
            except Exception as e:                           # noqa: BLE001
                r = {"ok": False, "error": str(e)}
            if r.get("ok") and r.get("board", {}).get("connected", True):
                b = r.get("board", {})
                say(f"[duet] board connected: firmware {b.get('fw')} {b.get('ver')} on {b.get('port')}")
                for body in ({"spk_gain": spk}, {"output": "board"}, {"m1": {"volume": take_volume}}):
                    try:
                        api(port, "/api/verify/intent", body)
                    except Exception as e:                   # noqa: BLE001 - e.g. a board without a speaker stream
                        say(f"[duet]   could not set {body}: {e}")
                say(f"[duet]   song volume {spk}, the board's own volume {take_volume}, sound out of the board speaker")
                told = None
            else:
                why = str(r.get("error") or r.get("board", {}).get("reason_en") or "no board")
                if why != told:
                    say(f"[duet] waiting for the board: {why}")
                    told = why
        stop.wait(3.0)


def cmd_panel(a):
    need_venv()
    env = child_env()
    fs = fixed_songs()
    if "DUET_DUO_FIXED_S1" in env:
        say("[duet] one-take flow: DUET_DUO_FIXED_S1 is set by you: " + env["DUET_DUO_FIXED_S1"])
    elif fs:
        env["DUET_DUO_FIXED_S1"] = ",".join(str(f) for f in fs)
        say("[duet] one-take flow ON: long press = " + fs[0].name + (", four quick presses = " + fs[1].name if len(fs) > 1 else ""))
    else:
        say("[duet] one-take flow off (no songs/fixed_s1/long_press.wav): a long press runs the two-take flow")
    url = f"http://127.0.0.1:{a.port}/verify"
    p = subprocess.Popen([str(VENV_PY), "-m", "duet_host.webapp", "--port", str(a.port)], cwd=str(HERE / "host"), env=env)
    stop = threading.Event()
    if not a.no_connect:
        threading.Thread(target=keeper, args=(a.port, a.spk, a.take_volume, stop), daemon=True).start()
    say(f"[duet] the page: {url}   (Ctrl-C here stops everything)")
    if a.open:
        import webbrowser
        threading.Timer(2.0, lambda: webbrowser.open(url)).start()
    def _term(*_):                      # a plain `kill` stops the server too, not only Ctrl-C
        raise KeyboardInterrupt
    import signal
    signal.signal(signal.SIGTERM, _term)
    try:
        return p.wait()
    except KeyboardInterrupt:
        say("\n[duet] stopping")
        return 0
    finally:
        stop.set()
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=5)
            except Exception:                                # noqa: BLE001
                p.kill()


# ------------------------------------------------------------------------------------------------------------ cloud
def cmd_cloud(a):
    need_venv()
    if not (os.environ.get("DUET_COLAB_BIN") or shutil.which("colab")):
        sys.exit("The `colab` command is not installed (or not on PATH). SETUP.md, part 4, shows how:\n"
                 "    uv tool install google-colab-cli      then      colab usage      (log in once in the browser)")
    if a.what == "down":
        say("[duet] stopping the Colab session (it costs compute units for as long as it exists) ...")
    r = subprocess.call([str(VENV_PY), "-u", str(HERE / "tools" / "fast_cloud.py"), a.what], cwd=str(HERE), env=child_env())
    if a.what == "up" and r == 0:
        say("\n[duet] the worker is up. STOP IT WHEN YOU ARE DONE:   python duet.py cloud down")
    return r


def main():
    ap = argparse.ArgumentParser(description="Duet launcher (macOS, Windows, Linux). Step by step: SETUP.md")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup", help="make .venv and install the packages (once)")
    sub.add_parser("check", help="what is ready on this computer")
    p = sub.add_parser("panel", help="start the panel and keep the board connected")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--spk", type=int, default=60, help="volume of songs through the board speaker, 0..100 (default 60)")
    p.add_argument("--take-volume", type=int, default=40, help="the board's own volume for takes and live harmony (default 40)")
    p.add_argument("--no-connect", action="store_true", help="only start the server; connect on the page yourself")
    p.add_argument("--open", action="store_true", help="also open the page in the browser")
    c = sub.add_parser("cloud", help="the Colab worker for the cloud features")
    c.add_argument("what", choices=("up", "status", "down"))
    a = ap.parse_args()
    return {"setup": cmd_setup, "check": cmd_check, "panel": cmd_panel, "cloud": cmd_cloud}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
