"""/verify: the two-take live flow (0.7.1). Four long presses on the board's button:

    idle / ready / error --long--> rec1   the board's microphone is recorded on the Mac (song 1: the tune)
    rec1  --long--> wait2                 song 1 is saved; time to cue the second song
    wait2 --long--> rec2                  song 2: the voice
    rec2  --long--> processing            both go to the Colab worker (fast_job.py): split, new voice, piano + cello
    processing --> ready                  the result is a library song, selected and playing; 2x / 3x work on it

A recording stops by itself after MAX_S seconds. The audio is the board's own microphone: LIVE_CTRL listen + monitor
makes the board send every 16 ms hop it hears (MIC_HOP, 16 kHz int16), collected here on the session thread.
Every call into this class is made by the hub's session thread (it holds the link), except the processing thread,
which touches only the machine and the hub's public perform().
"""
from __future__ import annotations

import os
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from . import fast_job, proto

MAX_S = 40.0
MIN_S = 5.0
RATE = 16000
HOP = 256
ACTIVE = ("rec1", "wait2", "rec2", "processing")


def hop_db(pcm):
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0
    return float(20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-9)) if len(x) else -90.0


class Duo:
    def __init__(self, hub):
        self.hub = hub
        self.rec = None                  # {"which", "t0", "hops": [bytes], "lost", "last_seq", "peak"}
        self.takes = {}                  # 1 / 2 -> int16 array
        self.folder = None
        self.thread = None
        self.job = 0                     # bumps at every reset: an older processing thread's result is dropped
        self.solo = False                # one take only: her voice + a harmony voice made afterwards (Module 1 "cloud")
        threading.Thread(target=self._keepalive, name="duet-colab-keepalive", daemon=True).start()

    def _keepalive(self):
        """Colab reclaims a VM whose kernel sits idle (seen on 11-29 after about 25 minutes): a tiny exec every
        4 minutes while a board session runs. No session on the VM side: the call fails quietly."""
        while True:
            time.sleep(240)
            if self.hub.running and self.rec is None and self.m.duo["state"] != "processing":
                try:
                    ok, text = fast_job.ready(timeout=40)
                    with self.m.lock:
                        self.m.duo["cloud"] = {"ok": bool(ok), "at": time.strftime("%H:%M:%S"), "text": text[:80]}
                except Exception:        # noqa: BLE001
                    pass

    # ------------------------------------------------------------------------------------------ helpers
    @property
    def m(self):
        return self.hub.m

    def _runs(self):
        root = Path(self.hub.songs_dir()).parent / "runs" / "duo"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _mic(self, lk, on):
        app = self.hub.app
        if not app.live_available():
            raise RuntimeError("this firmware has no live mode (INFO live)")
        if on:
            app.live.update(listen=True, sing=False, monitor=True, fake=(lk.kind == "sim"), guard=0)
            lk.mic_hops.clear()
        else:
            app.live.update(listen=False, sing=False, monitor=False)
        app._live_apply(lk, wait_hw=False)

    # ------------------------------------------------------------------------------------------ the button
    def act(self, lk, arg):
        op = arg.get("op")
        st = self.m.duo["state"]
        if op == "reset":
            return self.reset(lk, "page")
        if op == "solo":
            if st in ("idle", "ready", "error"):
                self.solo = True
                return self._start(lk, 1)
            if st == "rec1" and self.solo:
                return self._stop(lk)
            self.m.say("board", "两段实录进行中，先 Reset", "the two-take flow is running; Reset first")
            return {"duo": st}
        if op != "long":
            raise ValueError(f"unknown duo op {op!r}")
        if st in ("idle", "ready", "error"):
            self.solo = False
            fixed = os.environ.get("DUET_DUO_FIXED_S1")         # 12-07 demo: song 1 is a file, only the voice is recorded
            if fixed:                                           # several files, split by ",": one after another
                files = [f for f in fixed.split(",") if f.strip()]
                pick = arg.get("pick")                          # long press 0, three presses 1; None: take turns
                self._fixed_i = int(pick) if pick is not None else getattr(self, "_fixed_i", -1) + 1
                fixed = files[self._fixed_i % len(files)].strip() if files else ""
            if fixed and self._load_fixed(fixed):
                return self._start(lk, 2)
            return self._start(lk, 1)
        if st == "rec1":
            return self._stop(lk)
        if st == "wait2":
            return self._start(lk, 2)
        if st == "rec2":
            return self._stop(lk)
        self.m.say("board", "还在生成，长按先不管用（网页上有 Reset）", "still generating; a long press does nothing now (Reset is on the page)")
        return {"duo": st}

    def _load_fixed(self, path):
        """One-take variant: song 1 (the tune) comes from a 16 kHz wav file instead of the microphone. True when it
        is loaded; the caller then records song 2 (the voice) at once. False: the normal two-take flow runs."""
        try:
            import soundfile as sf
            y, sr = sf.read(str(path), dtype="int16", always_2d=True)
            if sr != RATE:
                raise ValueError(f"{sr} Hz, need {RATE}")
            x = y[:, 0][: int(MAX_S * RATE)].copy()
            if len(x) < MIN_S * RATE:
                raise ValueError("shorter than %g s" % MIN_S)
        except Exception as e:                   # noqa: BLE001
            self.m.say("server", f"固定的第 1 首读不了（{e}），改走两段流程", f"the fixed song 1 could not be read ({e}); two-take flow instead")
            return False
        self.job += 1
        self.takes = {1: x}
        self.folder = self._runs() / time.strftime("%Y%m%d_%H%M%S")
        self.folder.mkdir(parents=True, exist_ok=True)
        try:
            sf.write(str(self.folder / "s1_raw.wav"), x, RATE, subtype="PCM_16")
        except Exception:                        # noqa: BLE001
            pass
        secs = len(x) / RATE
        self.m.duo_set("server", f"一段流程：第 1 首用文件 {Path(path).name}（{secs:.1f} 秒），现在录人声",
                       f"one-take flow: song 1 is the file {Path(path).name} ({secs:.1f} s); recording the voice now",
                       state="wait2", s1_s=round(secs, 1), s2_s=None, t0=None, level=None, error=None, stage=None, solo=False)
        return True

    def reset(self, lk, cause):
        self.job += 1
        if self.rec is not None:
            self.rec = None
            try:
                self._mic(lk, False)
            except Exception:                    # noqa: BLE001
                pass
        self.takes = {}
        self.m.duo_set(cause, "两段实录：重来，回到空闲", "two-take flow: reset, back to idle", state="idle", stage=None,
                       error=None, s1_s=None, s2_s=None, t0=None, level=None)
        return {"duo": "idle"}

    def _start(self, lk, which):
        app = self.hub.app
        with app.live_lock:
            busy = app.take.get("state", 0) != proto.TS_IDLE
        if busy:                             # the board began a take by itself on the press: drop it
            with app.live_lock:
                ts = app.take.get("state", 0)
            app._take_ctrl(lk, proto.TK_CMD_STOP if ts == proto.TS_RECORDING else proto.TK_CMD_STOP_PLAYBACK)
        if self.m.m1.get("live"):
            app.live_stop()
            self.m.m1_live(False, "server", "模块 1 实时和声：停了（要录音）", "Module 1 real-time harmony: stopped (recording)")
        if which == 1:
            self.job += 1
            self.takes = {}
            self.folder = self._runs() / time.strftime("%Y%m%d_%H%M%S")
            self.folder.mkdir(parents=True, exist_ok=True)
        self._mic(lk, True)
        self.rec = {"which": which, "t0": time.monotonic(), "hops": [], "lost": 0, "last_seq": None, "peak": -90.0}
        self.m.duo_set("board", ("事后和声：开始录（板子麦克风，最多 %g 秒，再按一下停）" % MAX_S) if self.solo else
                       f"两段实录：开始录第 {which} 首（板子麦克风，最多 {MAX_S:g} 秒，长按停）",
                       f"harmony afterwards: recording (at most {MAX_S:g} s, press once more to stop)" if self.solo else
                       f"two-take flow: recording song {which} (board microphone, at most {MAX_S:g} s, long press stops)",
                       state=f"rec{which}", t0=self.m.clock(), level=None, error=None, stage=None, solo=self.solo,
                       **({"s1_s": None, "s2_s": None} if which == 1 else {}))
        return {"duo": f"rec{which}"}

    def start_with_live(self, lk):
        """Module 1 "livecloud": the live mode is already listening with the monitor on; collect what it hears."""
        self.job += 1
        self.solo = True
        self.takes = {}
        self.folder = self._runs() / time.strftime("%Y%m%d_%H%M%S")
        self.folder.mkdir(parents=True, exist_ok=True)
        lk.mic_hops.clear()
        self.rec = {"which": 1, "t0": time.monotonic(), "hops": [], "lost": 0, "last_seq": None, "peak": -90.0}
        self.m.duo_set("board", f"模块 1：实时和声的同时在录音（最多 {MAX_S:g} 秒，再按一下结束并送云端）",
                       f"Module 1: recording while the board harmonises (at most {MAX_S:g} s; press once more to end and send)",
                       state="rec1", t0=self.m.clock(), level=None, error=None, stage=None, solo=True, s1_s=None, s2_s=None)

    def tick(self, lk):
        """Session thread, every pass: collect the hops; stop a recording that reached MAX_S."""
        r = self.rec
        if r is None:
            return
        got = 0
        while True:
            try:
                h = lk.mic_hops.popleft()
            except IndexError:
                break
            if r["last_seq"] is not None:
                gap = ((h["seq"] - r["last_seq"]) & 0xFF) - 1
                if gap > 0:
                    r["lost"] += gap
                    r["hops"].append(b"\x00" * (2 * HOP * gap))
            r["last_seq"] = h["seq"]
            r["hops"].append(h["pcm"])
            got += 1
        if got:
            db = hop_db(r["hops"][-1])
            r["peak"] = max(r["peak"], db)
            lvl = int(round(db / 3.0) * 3)
            if lvl != self.m.duo.get("level"):
                with self.m.lock:
                    self.m.duo["level"] = lvl
        if time.monotonic() - r["t0"] >= MAX_S:
            self._stop(lk, auto=True)

    def _stop(self, lk, auto=False):
        r, self.rec = self.rec, None
        if r is None:
            return {"duo": self.m.duo["state"]}
        time.sleep(0.05)
        self.rec = r
        self.tick_drain_only(lk)
        self.rec = None
        self._mic(lk, False)
        if self.m.m1.get("live"):
            self.m.m1_live(False, "server", "模块 1 实时和声：停了", "Module 1 real-time harmony: stopped")
        which = r["which"]
        x = np.frombuffer(b"".join(r["hops"]), dtype="<i2").copy()
        inj = os.environ.get("DUET_DUO_INJECT")                 # tests: use these files instead of the microphone
        injected = False
        if inj and (Path(inj) / f"s{which}.wav").is_file():
            import soundfile as sf
            y, sr = sf.read(str(Path(inj) / f"s{which}.wav"), dtype="int16", always_2d=True)
            if sr == RATE:
                x, injected = y[:, 0].copy(), True
        secs = len(x) / RATE
        try:
            import soundfile as sf
            sf.write(str(self.folder / f"s{which}_raw.wav"), x, RATE, subtype="PCM_16")
        except Exception as e:                   # noqa: BLE001 - the flow goes on without the file
            self.m.say("server", f"原始录音没存下来：{e}", f"the raw recording was not saved: {e}")
        note_zh = f"{secs:.1f} 秒，丢 {r['lost']} 帧，最响 {r['peak']:.0f} dB" + ("（到 40 秒自动停）" if auto else "") \
            + ("（测试：用的是注入的文件，不是麦克风）" if injected else "")
        note_en = f"{secs:.1f} s, {r['lost']} hops lost, loudest {r['peak']:.0f} dB" + (" (stopped at 40 s)" if auto else "") \
            + (" (test: injected file, not the microphone)" if injected else "")
        if secs < MIN_S:
            back = "idle" if which == 1 else "wait2"
            self.m.duo_set("board", f"两段实录：第 {which} 首太短（{note_zh}），至少 {MIN_S:g} 秒，再长按重录",
                           f"two-take flow: song {which} too short ({note_en}), {MIN_S:g} s at least; long press to record again",
                           state=back, t0=None, level=None)
            return {"duo": back}
        self.takes[which] = x
        if which == 1 and self.solo:
            self.m.duo_set("board", f"事后和声：录好了（{note_zh}），送去云端", f"harmony afterwards: saved ({note_en}), generating",
                           state="processing", s1_s=round(secs, 1), t0=self.m.clock(), stage="0/3 SEND", level=None)
            job = self.job
            self.thread = threading.Thread(target=self._process, args=(job, dict(self.takes), self.folder, True),
                                           name="duet-verify-duo", daemon=True)
            self.thread.start()
            return {"duo": "processing"}
        if which == 1:
            self.m.duo_set("board", f"两段实录：第 1 首录好（{note_zh}）。换下一首，再长按开始录第 2 首",
                           f"two-take flow: song 1 saved ({note_en}). Cue the next song, then long press to record song 2",
                           state="wait2", s1_s=round(secs, 1), t0=None, level=None)
            return {"duo": "wait2"}
        self.m.duo_set("board", f"两段实录：第 2 首录好（{note_zh}），开始生成",
                       f"two-take flow: song 2 saved ({note_en}), generating", state="processing", s2_s=round(secs, 1),
                       t0=self.m.clock(), stage="0/3 SEND", level=None)
        job = self.job
        self.thread = threading.Thread(target=self._process, args=(job, dict(self.takes), self.folder),
                                       name="duet-verify-duo", daemon=True)
        self.thread.start()
        return {"duo": "processing"}

    def tick_drain_only(self, lk):
        r = self.rec
        while True:
            try:
                h = lk.mic_hops.popleft()
            except IndexError:
                return
            r["hops"].append(h["pcm"])

    # ------------------------------------------------------------------------------------------ off the thread
    def _process(self, job, takes, folder, solo=False):
        m = self.m
        t0 = time.monotonic()
        try:
            import soundfile as sf
            y1, f1 = fast_job.prepare(takes[1], RATE)
            y2, f2 = fast_job.prepare(takes[2], RATE) if not solo else (None, None)
            sf.write(str(folder / "s1.wav"), y1, RATE, subtype="PCM_16")
            if not solo:
                sf.write(str(folder / "s2.wav"), y2, RATE, subtype="PCM_16")
            sid = "live_" + folder.name[4:]                      # live_MMDD_HHMMSS

            def stage(s):
                if job == self.job:
                    with m.lock:
                        m.duo["stage"] = s

            info = fast_job.run(y1, y2, RATE, self.hub.songs_dir(), sid, title="现场 " + folder.name[9:11] + ":" +
                                folder.name[11:13], on_stage=stage, mode="harmony" if solo else "voice")
            if job != self.job:
                return
            self.hub.on_library()
            secs = time.monotonic() - t0
            w = info.get("pitch_within_50c")
            if solo:
                h = info.get("harmony") or {}
                m.duo_set("server", f"事后和声：好了，用了 {secs:.0f} 秒（云端 {info['timing']['vm']['total_s']:.0f} 秒）。"
                          f"{h.get('notes')} 个音，调 {info.get('key')}。按 2 下换：只加和声 / 和声 + 钢琴 / 只钢琴",
                          f"harmony afterwards: done in {secs:.0f} s ({info['timing']['vm']['total_s']:.0f} s on the VM), "
                          f"{h.get('notes')} notes, key {info.get('key')}. 2x cycles the backings",
                          state="ready", stage=None, t0=None, result=dict(info, prepare=[f1], seconds=round(secs, 1)))
            else:
              m.duo_set("server",
                      f"两段实录：生成好了，用了 {secs:.0f} 秒（云端 {info['timing']['vm']['total_s']:.0f} 秒）。音高吻合 {w}"
                      "（没有人工检查）。按 2 下切伴奏，按 3 下切嗓子",
                      f"two-take flow: done in {secs:.0f} s ({info['timing']['vm']['total_s']:.0f} s on the VM). Pitch "
                      f"agreement {w} (unchecked). 2x = backing, 3x = voice",
                      state="ready", stage=None, t0=None, result=dict(info, prepare=[f1, f2], seconds=round(secs, 1)))
            fx = []
            first = ("harmony_piano" if "harmony_piano" in info["accompaniments"] else "harmony") if solo else (
                "orig" if "orig" in info["accompaniments"] else info["accompaniments"][0])
            for body in ({"source": sid}, {"output": "board"}, {"recipe": {"vocal": "orig", "accompaniment": first}},
                         {"play": True}):
                try:
                    _, e = m.intent(body)
                    fx += e
                except Exception as ex:          # noqa: BLE001 - e.g. no board speaker: stay on the Mac's output
                    m.say("server", f"（{list(body)[0]} 没设成：{ex}）", f"({list(body)[0]} not applied: {ex})")
            with m.lock:
                m.module = 2 if solo else 3
            self.hub.perform(fx or [("player", None)], wait=5.0)
        except Exception as e:                   # noqa: BLE001
            if job != self.job:
                return
            m.duo_set("server", f"两段实录：没做成：{e}。长按重新开始", f"two-take flow failed: {e}. Long press starts over",
                      state="error", stage=None, t0=None, error=str(e)[:200],
                      extra={"trace": traceback.format_exc()[-800:]})
