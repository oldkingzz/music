#!/usr/bin/env python3
"""Bring the fast path's Colab worker up or down (colab/fast_worker.py on a GPU VM).

    python3 tools/fast_cloud.py up        new session (H100, else A100), install, start the worker, wait for READY
    python3 tools/fast_cloud.py status    is the session there, is the worker alive
    python3 tools/fast_cloud.py down      stop the session (stops the billing)

About 4 to 5 minutes for `up`. The session costs compute units for as long as it exists (A100: about 8 per hour).
Colab reclaims a VM whose kernel sits idle; the panel pings it every few minutes while it runs (fast_job.keepalive).
Needs no Google Drive. Uses only the `colab` command line tool; installs nothing on this Mac.
"""
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
SESSION = os.environ.get("DUET_COLAB_SESSION", "duetlive")

SETUP = r'''
import os, subprocess
os.makedirs('/content/duet/logs', exist_ok=True)
subprocess.run('cd /content && tar xzf /content/pkg.tgz', shell=True, check=True)
sh = """
set -x
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq fluidsynth rubberband-cli libsndfile1 flac
apt-get install -y -qq musescore-general-soundfont || echo MSCORE_SF_FAIL
apt-get install -y -qq fluid-soundfont-gm || echo FLUIDR3_FAIL
echo SYS_FINISHED
"""
open('/content/duet/sys_setup.sh', 'w').write(sh)
all_sh = """
bash /content/duet/sys_setup.sh > /content/duet/logs/sys_setup.log 2>&1 &
bash /content/duet/c2_setup_env.sh > /content/duet/setup.log 2>&1 || exit 1
export UV_SYSTEM_PYTHON=false
uv pip install --python /content/duet/svenv/bin/python demucs pretty_midi pyloudnorm mido pyworld >> /content/duet/setup.log 2>&1
wait
mkdir -p /content/duet/jobs
cd /content/duet/seed-vc && nohup /content/duet/svenv/bin/python /content/duet/fast_worker.py > /content/duet/logs/fast_worker.log 2>&1 &
"""
open('/content/duet/all_setup.sh', 'w').write(all_sh)
subprocess.Popen('nohup bash /content/duet/all_setup.sh > /content/duet/logs/all_setup.log 2>&1 &', shell=True)
print('SETUP_STARTED')
'''

WAIT = r'''
import os, time, subprocess
t0 = time.time()
while time.time() - t0 < 100 and not os.path.exists('/content/duet/jobs/READY'):
    time.sleep(2)
print('WORKER_READY' if os.path.exists('/content/duet/jobs/READY') else 'WORKER_NOT_YET')
print(subprocess.run("tail -c 300 /content/duet/setup.log | tail -2; grep -v -i -E 'warn|deprecat|it/s' /content/duet/logs/fast_worker.log 2>/dev/null | tail -c 400",
                     shell=True, capture_output=True, text=True).stdout)
'''


def colab(*args, inp=None, timeout=200):
    try:
        r = subprocess.run(["colab", *args], input=inp, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return 124, "timeout"


def package():
    tmp = Path(tempfile.mkdtemp(prefix="duet_fast_"))
    tgz = tmp / "pkg.tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        for f in sorted((HERE / "host/duet_host").glob("*.py")):
            tf.add(f, arcname=f"duet/duet_host/{f.name}")
        tf.add(HERE / "host/duet_host/v1_data", arcname="duet/duet_host/v1_data")
        for n in ("c2_setup_env.sh", "c2_vc_lib.py", "fast_worker.py", "fast_harmony.py"):
            if (HERE / "colab" / n).is_file():
                tf.add(HERE / "colab" / n, arcname=f"duet/{n}")
        tf.add(HERE / "colab/c3_lib.py", arcname="duet/c3/c3_lib.py")
    return tgz


def up():
    code, out = colab("sessions")
    if f"[{SESSION}]" not in out:
        got = False
        for attempt in range(12):                              # Colab often answers "Service Unavailable" for a while
            # best first (the owner, 11-29 evening: "the best card you can get now"). G4 is left out: its card needs
            # a newer CUDA build than the Seed-VC environment's torch 2.4
            for gpu in ("H100", "A100", "L4", "T4"):
                code, out = colab("new", "--gpu", gpu, "-s", SESSION, timeout=300)
                if "READY" in out:
                    print("session", SESSION, "on", gpu, "(attempt %d)" % (attempt + 1), flush=True)
                    got = True
                    break
            if got:
                break
            print("  no H100 / A100 yet (attempt %d): %s" % (attempt + 1, out.strip().splitlines()[-1][-80:] if out.strip() else ""), flush=True)
            time.sleep(25)
        if not got:
            sys.exit("no GPU session after 12 attempts: " + out[-300:])
    tgz = package()
    for _ in range(3):
        code, out = colab("upload", "-s", SESSION, str(tgz), "/content/pkg.tgz", timeout=120)
        if "Uploaded" in out:
            break
    else:
        sys.exit("upload failed: " + out[-300:])
    for _ in range(3):
        code, out = colab("exec", "-s", SESSION, inp=SETUP, timeout=60)
        if "SETUP_STARTED" in out:
            break
    else:
        sys.exit("setup did not start: " + out[-300:])
    t0 = time.time()
    while time.time() - t0 < 900:
        code, out = colab("exec", "-s", SESSION, inp=WAIT, timeout=150)
        if "WORKER_READY" in out:
            print("worker READY after %.0f s" % (time.time() - t0), flush=True)
            return
        print("  waiting (%.0f s)" % (time.time() - t0), out.strip().splitlines()[-1][-120:] if out.strip() else "", flush=True)
    sys.exit("the worker did not come up in 15 minutes")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "up":
        up()
    elif cmd == "down":
        print(colab("stop", "-s", SESSION)[1][-200:])
        print(colab("sessions")[1][-200:])
    else:
        print(colab("sessions")[1][-300:])
        print(colab("exec", "-s", SESSION, inp="import os,time\nhb='/content/duet/jobs/HEARTBEAT'\nprint('WORKER', 'up' if os.path.exists(hb) and time.time()-float(open(hb).read() or 0) < 30 else 'down')\n", timeout=60)[1][-200:])
        print(colab("usage")[1][-200:])


if __name__ == "__main__":
    main()
