"""/verify: the board side. One background thread per verify session talks to the board; nothing else of /verify does.

    hub = Hub(app, machine)
    hub.start(lk, target)       after app.connect(target): the session thread starts (beats, events, OLED / RGB)
    hub.perform(effects)        effects from verify_state.Machine; board ones run on the session thread
    hub.stop(reason_zh, reason_en, cause)

Sharing the panel's link (app.link under app.link_lock) with the old pages (/dev live and take sections):
  * The session thread only runs between a /verify connect and a /verify disconnect (or the link going away). While
    it is not running, /verify sends nothing at all and the old pages work exactly as before.
  * While it runs, every tick takes app.link_lock (an RLock, with a 0.5 s timeout: a /dev board recording can hold it
    for a minute; the board then shows "busy" and the Mac's beats pause, so the board may act alone).
  * The live / take bookkeeping stays the panel's own: the thread calls app._live_pump() (the one consumer of
    link.take_states / link.live_notes) and reads app.take, app.take_rec, app.take_picture. /dev's take buttons keep
    working; the take changes they cause show up here with cause "board" (the board reported them).
  * If /dev connects elsewhere or disconnects (app.link is no longer this link), or the link dies (lk.error), the
    thread ends and the state says board.connected false with the reason. It never closes a link it does not own:
    only a /verify disconnect calls app.disconnect().
  * /api/state carries "verify": {session, target, note} so /dev can see the session.

The adapter maps the section-3 driver names (hello's cap / spk_fs, host_beat, oled_text, rgb, board_state, spk_ctrl,
spk_write, events) onto whatever the link has; a missing name is reported once in the log and in board.missing.
"""
from __future__ import annotations

import contextlib
import threading
import time
import traceback

from . import proto, verify_duo

BEAT_S = 1.0
PUSH_REFRESH_S = 2.0
DISPLAY_TTL_S = 6.0
QUERY_S = 1.0
TICK_S = 0.05
LOCK_WAIT_S = 0.5
GET_LINK_S = 2.0           # how long get_link() waits for the link by default
CAP_LETTERS = {"b": "btn", "o": "oled", "r": "rgb", "s": "spk"}
SECTION3 = ("host_beat", "oled_text", "rgb", "board_state", "events", "spk_ctrl", "spk_write")
OPTIONAL = ("take_settings",)    # firmware 0.7.0: the board's own playback volume / transpose / tempo


def norm_cap(cap):
    """cap as a sorted list of names: a set / list of names, or FW's letter string ("bor")."""
    if cap is None:
        return []
    if isinstance(cap, str):
        if "," in cap:
            return sorted(x.strip() for x in cap.split(",") if x.strip())
        return sorted({CAP_LETTERS.get(c, c) for c in cap})
    return sorted(str(x) for x in cap)


class Adapter:
    """The section-3 calls on one link; every call is made by the session thread while it holds app.link_lock."""

    def __init__(self, lk, info):
        self.lk = lk
        self.info = info
        self.cap = norm_cap(info.get("cap"))
        self.missing = [n for n in SECTION3 if not callable(getattr(lk, n, None))]

    def has(self, name):
        return name not in self.missing

    def beat(self):
        if self.has("host_beat"):
            self.lk.host_beat()

    def events(self):
        return list(self.lk.events() or []) if self.has("events") else []

    def oled(self, lines, breathe, ttl):
        if self.has("oled_text") and "oled" in self.cap:
            self.lk.oled_text(list(lines), breathe=bool(breathe), ttl_s=float(ttl))
            return True
        return False

    def rgb(self, c, ttl):
        if self.has("rgb") and "rgb" in self.cap:
            self.lk.rgb(int(c["r"]), int(c["g"]), int(c["b"]), mode=c["mode"], ttl_s=float(ttl))
            return True
        return False

    def board_state(self):
        if self.has("board_state") and ("oled" in self.cap or "rgb" in self.cap or "btn" in self.cap):
            return self.lk.board_state(timeout=0.5)
        return None

    def spk_gain(self, n):
        if not (self.has("spk_ctrl") and "spk" in self.cap):
            raise RuntimeError("no speaker stream on this firmware")
        self.lk.spk_ctrl("gain", gain=int(n))


class BoardBusy(LookupError):
    """get_link(): the link exists but another panel task holds it."""


def _clean(d):
    if not isinstance(d, dict):
        return d
    out = {}
    for k, v in d.items():
        if k in ("rx_time", "rtt_us", "seq", "reply") or k.startswith("_"):
            continue
        out[k] = sorted(v) if isinstance(v, (set, frozenset)) else v
    return out


class Hub:
    def __init__(self, app, machine, engine=None, songs_dir=None):
        self.app = app
        self.m = machine
        self.engine = engine
        self.songs_dir = songs_dir
        self.lock = threading.Lock()                 # guards the fields below, never held across a link call
        self.connect_lock = threading.Lock()         # one /verify connect / disconnect at a time
        self.thread = None
        self.stop_ev = threading.Event()
        self.lk = None
        self.ad = None
        self.target = None
        self.queue = []                              # [(effects, done Event, results list)]
        self.player = None
        self.player_song = None
        self.seen_take = None                        # (state, take_rev) last reported to the machine
        self.pushed_seq = -1
        self.ticks = 0
        self.errors = 0
        self.last_error = None
        self.duo = verify_duo.Duo(self)              # 0.7.1: the two-take live flow

    # -------------------------------------------------------------------------------------------- session
    @property
    def running(self):
        th = self.thread
        return th is not None and th.is_alive()

    def start(self, lk, target, info, via=None):
        self.stop_thread()
        ad = Adapter(lk, info)
        with self.lock:
            self.lk, self.ad, self.target = lk, ad, target
            self.queue = []
            self.seen_take = None
            self.pushed_seq = -1
            self.stop_ev = threading.Event()
        self.m.board_connected(dict(info, cap=ad.cap), target, lk.kind, lk.port, via=via)
        if ad.missing:
            self.m.say("server", "驱动缺少第 3 节的调用：" + ", ".join(ad.missing) + "（这些功能先不用）",
                       "the driver lacks section-3 calls: " + ", ".join(ad.missing) + " (those features are off)")
        self.m.note_board(missing=list(ad.missing))
        self._make_player()
        th = threading.Thread(target=self._run, args=(lk, ad, self.stop_ev), name="duet-verify", daemon=True)
        self.thread = th
        th.start()

    def stop_thread(self, timeout=3.0):
        """End the session thread (if any) and wait for it. Never called with app.link_lock held by this thread."""
        th = self.thread
        self._close_player()                         # first: it may still reach the board through get_link
        self._silence_stream()
        self.stop_ev.set()
        if th is not None and th is not threading.current_thread():
            th.join(timeout)
        self.thread = None
        with self.lock:
            q, self.queue = self.queue, []
        for fx, done, res in q:
            res.append({"ok": False, "error": "the verify session ended"})
            done.set()

    def _silence_stream(self):
        """Best effort before a session ends: stream stop and gain 0 (only with a live link that has "spk")."""
        ad = self.ad
        if ad is None or "spk" not in ad.cap or not ad.has("spk_ctrl"):
            return
        try:
            with self.get_link(timeout=1.0):
                ad.lk.spk_ctrl("stop")
                ad.lk.spk_ctrl("gain", gain=0)
        except Exception:                            # noqa: BLE001 - gone already: nothing to silence
            pass

    def summary(self):
        return {"session": self.running, "target": self.target if self.running else None,
                "note": ("/verify owns a session on this link: it sends host beats, OLED text and RGB and reads the "
                         "button; /dev's take and live sections still work through the same lock")
                if self.running else "no /verify session: /verify sends nothing to the board",
                "ticks": self.ticks, "errors": self.errors, "last_error": self.last_error}

    # -------------------------------------------------------------------------------------------- effects
    def perform(self, effects, wait=3.0):
        """Run effects: board ones on the session thread (waits up to `wait` s for them), the rest here or on their
        own thread. Returns a list of {effect, ok, error?} for the answer."""
        board_fx, out = [], []
        for e in effects:
            kind = e[0]
            if kind in ("take", "spk_gain", "player", "take_settings", "duo", "live"):
                board_fx.append(e)
            elif kind == "render":
                threading.Thread(target=self._render, name="duet-verify-render", daemon=True).start()
                out.append({"effect": "render", "ok": True, "started": True})
            elif kind == "weather":
                threading.Thread(target=self.refresh_weather, name="duet-verify-weather", daemon=True).start()
        if board_fx:
            if not self.running:
                for e in board_fx:
                    if e[0] == "player":
                        continue                     # output mac: the page plays, nothing to do
                    out.append({"effect": e[0], "ok": False, "error": "the board is not connected"})
                return out
            done, res = threading.Event(), []
            with self.lock:
                self.queue.append((board_fx, done, res))
            if not done.wait(wait):
                out.append({"effect": "board", "ok": None, "error": f"queued; the board did not finish within {wait} s"})
            out += res
        return out

    # -------------------------------------------------------------------------------------------- the thread
    def _run(self, lk, ad, stop_ev):
        app, m = self.app, self.m
        clocks = {"beat": 0.0, "push": 0.0, "query": 0.0}
        reason = None
        while not stop_ev.is_set():
            if app.link is not lk:
                reason = ("面板（/dev）断开了或连到了别处", "the panel (/dev) disconnected or connected elsewhere")
                break
            if lk.error:
                reason = (f"连接断了：{lk.error}", f"link down: {lk.error}")
                break
            try:
                with self.get_link(timeout=LOCK_WAIT_S):
                    self._one_tick(lk, ad, clocks)
            except BoardBusy:
                m.note_board(busy="the link is busy with another panel task (a /dev recording, playback or job)")
                continue
            except LookupError:
                pass                                 # gone: the checks at the top of the loop say why
            stop_ev.wait(TICK_S)
        if reason is not None:
            self._close_player()
            with self.lock:
                q, self.queue = self.queue, []
            for fx, done, res in q:
                res.append({"ok": False, "error": reason[1]})
                done.set()
            m.board_disconnected(reason[0], reason[1], "board" if lk.error else "server")

    def _one_tick(self, lk, ad, clocks):
        """One pass of the session thread; the caller holds the link through get_link()."""
        app, m = self.app, self.m
        try:
            m.note_board(busy=None)
            now = time.monotonic()
            self._tick(lk, ad)                       # events first: spk levels reach the player without delay
            if m.duo["state"] != "idle":
                self.duo.tick(lk)                    # a running recording: collect the microphone hops
                m.refresh_display()                  # its clock and level move by themselves
            if now - clocks["beat"] >= BEAT_S:
                clocks["beat"] = now
                ad.beat()
            if m.display_seq != self.pushed_seq or now - clocks["push"] >= PUSH_REFRESH_S:
                m.refresh_display()
                with m.lock:
                    lines, br, rgb, seq = list(m.oled), m.breathe, dict(m.rgb), m.display_seq
                ad.oled(lines, br, DISPLAY_TTL_S)
                ad.rgb(rgb, DISPLAY_TTL_S)
                self.pushed_seq, clocks["push"] = seq, now
            if now - clocks["query"] >= QUERY_S:
                clocks["query"] = now
                try:
                    st = ad.board_state()
                except Exception as e:               # noqa: BLE001 - a missed read-back is not fatal
                    st = {"error": f"{type(e).__name__}: {e}"}
                if st is not None:
                    st = _clean(st)
                    with m.lock:
                        m.board["readback"] = st
                    if "host_present" in st:
                        m.note_board(host_present=bool(st["host_present"]))
            self.ticks += 1
        except Exception as e:                       # noqa: BLE001 - one bad tick must not end the session
            self.errors += 1
            self.last_error = f"{type(e).__name__}: {e}"
            if lk.error or app.link is not lk:
                return
            if self.errors in (1, 10, 100):
                m.say("server", f"板子线程出错（第 {self.errors} 次）：{self.last_error}",
                      f"board thread error (#{self.errors}): {self.last_error}",
                      extra={"trace": traceback.format_exc()[-600:]})

    @contextlib.contextmanager
    def get_link(self, timeout=GET_LINK_S):
        """The ONE way to reach the board for /verify (the session thread and BoardPlayer alike):
            with hub.get_link() as link: link.spk_write(chunk)
        Holds app.link_lock while inside. Raises LookupError when no verify session has a live link, and BoardBusy
        (a LookupError) when another panel task holds the link for longer than `timeout` seconds."""
        app = self.app
        lk = self.lk
        if lk is None or app.link is not lk or lk.error or self.stop_ev.is_set():
            raise LookupError("no board connected to /verify")
        if not app.link_lock.acquire(timeout=timeout):
            raise BoardBusy(f"the link is busy (another panel task held it for {timeout:g} s)")
        try:
            if app.link is not lk or lk.error:
                raise LookupError("the board went away")
            yield lk
        finally:
            app.link_lock.release()

    def _tick(self, lk, ad):
        app, m = self.app, self.m
        evs = ad.events()
        for ev in evs:                               # spk levels first (BoardPlayer paces by them)
            if ev.get("kind") == "spk" and self.player is not None and callable(getattr(self.player, "on_spk", None)):
                try:
                    self.player.on_spk(dict(ev))
                except Exception:                    # noqa: BLE001
                    pass
        if app.live_available():
            app._live_pump()
        for ev in evs:
            try:
                self._event(lk, ad, ev)
            except Exception as e:                   # noqa: BLE001 - log it, keep the rest of the batch
                m.say("server", f"板子发来一个看不懂的事件：{type(e).__name__}: {e}",
                      f"an event from the board could not be handled: {type(e).__name__}: {e}",
                      extra={"event": {k: v for k, v in ev.items() if isinstance(v, (str, int, float, bool))}})
        self._after_events(lk, ad)

    def _event(self, lk, ad, ev):
        """One item of link.events(). /verify is the ONLY consumer of that queue: spk events also go to the
        BoardPlayer (player.on_spk(ev), if it has that method), which paces its sender by them."""
        m = self.m
        if True:
            k = ev.get("kind")
            if k == "button":
                fx = m.gesture(ev.get("gesture"), "board", immediate=bool(ev.get("immediate")),
                               acted=bool(ev.get("acted")), host_present=ev.get("host_present"), t_ms=ev.get("t_ms"))
                self._run_effects(lk, ad, fx, [])
            elif k == "spk":
                sp = _clean(ev)
                prev = m.board.get("spk") or {}
                with m.lock:
                    m.board["spk"] = sp
                if (prev.get("open"), prev.get("muted"), prev.get("gain")) != (sp.get("open"), sp.get("muted"),
                                                                               sp.get("gain")):
                    m.note_board(spk_flags={"open": sp.get("open"), "muted": sp.get("muted"), "gain": sp.get("gain")})

    def _after_events(self, lk, ad):
        m = self.m
        self._track_take()
        with self.lock:
            q, self.queue = self.queue, []
        for fx, done, res in q:
            try:
                self._run_effects(lk, ad, fx, res)
            finally:
                done.set()
        if self.player is not None:
            try:
                m.note_player(_clean(self.player.status()))
            except Exception as e:                   # noqa: BLE001
                m.note_player({"error": f"{type(e).__name__}: {e}"})

    def _run_effects(self, lk, ad, fx, res):
        for e in fx:
            kind, arg = e
            try:
                if kind == "take":
                    r = self._take(lk, arg)
                elif kind == "spk_gain":
                    ad.spk_gain(arg)
                    r = {"gain": arg}
                elif kind == "player":
                    r = self._player_sync()
                elif kind == "take_settings":
                    r = self._take_settings(lk, arg)
                elif kind == "duo":
                    r = self.duo.act(lk, arg)
                elif kind == "live":
                    r = self._live(lk, arg)
                elif kind == "weather":
                    threading.Thread(target=self.refresh_weather, daemon=True).start()
                    r = {}
                else:
                    r = {}
                res.append(dict({"effect": kind, "ok": True}, **(r or {})))
            except Exception as ex:                  # noqa: BLE001 - say it, in the answer and the log
                msg = f"{type(ex).__name__}: {ex}"
                res.append({"effect": kind, "ok": False, "error": msg})
                self.m.say("server", f"没做成（{kind}）：{msg}", f"failed ({kind}): {msg}")

    # -------------------------------------------------------------------------------------------- take mode
    def _take_settings(self, lk, arg):
        """The board's own take playback volume (and transpose / tempo if given): TK_CMD_SETTINGS (0.7.0).
        The board's answer is read back into m1.volume_board."""
        fn = getattr(lk, "take_settings", None)
        if not callable(fn):
            raise RuntimeError("this driver has no take_settings (firmware 0.7.0)")
        if not self.app.take_available():
            raise RuntimeError("this firmware has no take mode (INFO take)")
        d = fn(**{k: arg[k] for k in ("volume", "transpose", "tempo") if k in arg})
        self.m.note_take({"volume_board": d.get("volume")})
        return {"volume_board": d.get("volume")}

    def _live(self, lk, arg):
        """Module 1 in real time (0.7.1): the board listens and sings the harmony at once (firmware live mode with
        the guard, so it does not follow its own speaker). A take the board began by itself on the press is dropped."""
        app, m = self.app, self.m
        op = arg.get("op")
        if op == "stop_send":                                # 0.7.1: the recording made meanwhile goes to the cloud
            r = self.duo._stop(lk)                           # (turns the microphone and the live mode off too)
            if m.m1.get("live"):
                m.m1_live(False, "server", "模块 1 实时和声：停了", "Module 1 real-time harmony: stopped")
            return dict(r, live=False)
        if op == "stop":
            app.live_stop()
            m.m1_live(False, "server", "模块 1 实时和声：停了", "Module 1 real-time harmony: stopped")
            return {"live": False}
        with app.live_lock:
            st = app.take.get("state", 0)
        if st == proto.TS_RECORDING:
            app._take_ctrl(lk, proto.TK_CMD_STOP)            # the board started a take on the press: drop it
        elif st == proto.TS_PLAYING:
            app._take_ctrl(lk, proto.TK_CMD_STOP_PLAYBACK)
        tonic, guard = int(m.m1.get("tonic", 0)), int(m.m1.get("guard", 35))
        app.live_start({"fake": lk.kind == "sim", "sing": True, "volume": int(m.m1.get("volume", 20)),
                        "plugin": "third_below", "tonic": tonic, "guard": guard})
        m.m1_live(True, "server", f"模块 1 实时和声：开着（音量 {m.m1.get('volume', 20)}，门限 -{guard} dB）",
                  f"Module 1 real-time harmony: on (volume {m.m1.get('volume', 20)}, guard -{guard} dB)")
        if op == "start_rec":                                # record what she sings while the board harmonises
            app.live["monitor"] = True
            app._live_apply(lk, wait_hw=False)
            self.duo.start_with_live(lk)
        return {"live": True, "tonic": tonic, "recording": op == "start_rec"}

    def _take(self, lk, arg):
        app = self.app
        if not app.take_available():
            raise RuntimeError("this firmware has no take mode (INFO take)")
        op = arg.get("op")
        with app.live_lock:
            st = app.take.get("state", 0)
        if op == "toggle":
            op = {proto.TS_IDLE: "start", proto.TS_RECORDING: "stop_play", proto.TS_PLAYING: "stop_playback"}.get(st,
                                                                                                                "start")
        tr, tp = int(self.m.m1.get("transpose", 0)), int(self.m.m1.get("tempo", proto.TEMPO_DEFAULT))
        if op == "start":
            if app.live["listen"] or app.live["sing"]:
                app._live_off_quiet(lk)
            fake = lk.kind == "sim"          # the simulator has no microphone: its built-in melody, labelled
            tr, tp, _ = app._take_tt_or_default(tr, tp)
            t = app._take_ctrl(lk, proto.TK_CMD_START, fake=fake, melody=True, harmony=True,
                               volume=int(self.m.m1.get("volume", 20)), bpm=app.live["bpm"], transpose=tr, tempo=tp)
        elif op == "stop_play":
            t = app._take_ctrl(lk, proto.TK_CMD_STOP_PLAY)
        elif op == "stop_playback":
            t = app._take_ctrl(lk, proto.TK_CMD_STOP_PLAYBACK)
        elif op == "play":
            tr, tp, _ = app._take_tt_or_default(int(arg.get("transpose", 0)), int(arg.get("tempo", 100)))
            if app.live["listen"] or app.live["sing"]:
                app._live_off_quiet(lk)
            t = app._take_ctrl(lk, proto.TK_CMD_PLAY, melody=True, harmony=True,
                               volume=int(self.m.m1.get("volume", 20)), transpose=tr, tempo=tp)
        else:
            raise ValueError(f"unknown take op {op!r}")
        self._track_take(cause="page")
        return {"op": op, "take_state": t.get("state_name"), "result": t.get("result_name")}

    def _track_take(self, cause="board"):
        """Mirror the panel's take bookkeeping into m1; a state change adds one log line."""
        app, m = self.app, self.m
        with app.live_lock:
            t = dict(app.take)
            rec = list(app.take_rec)
            pic = app.take_picture
            rev = app.take_rev
            level = app.live_state.get("level") if isinstance(app.live_state, dict) else None
        st = t.get("state_name") or proto.TS_NAMES.get(t.get("state", 0), "idle")
        if st == "recording":
            notes = [takemod_name(r["midi"]) for r in rec if r.get("kind") == proto.LN_HEARD_ON]
            harmony = []
        elif pic:
            notes = [n["name"] for n in pic["notes"]]
            harmony = [n["duet_name"] for n in pic["notes"]]
        else:
            notes, harmony = [], []
        eng_ready = bool(self.engine and self.engine.ready)
        has_take = bool(pic and pic["notes"]) and st == "idle"
        why = "" if (has_take and eng_ready) else (
            "no finished take with notes yet" if not has_take else
            "the audio engine is not available: " + (self.engine.note if self.engine else "not loaded"))
        why_zh = "" if (has_take and eng_ready) else (
            "还没有录好、而且听到了音的一段" if not has_take else
            "音频引擎用不了，做不出伴奏：" + (self.engine.note if self.engine else "没装上"))
        if level is not None:
            level = int(round(float(level) / 3.0) * 3)    # 3 dB steps: a level change is a few rev bumps, not 10/s
        m1 = {"state": st, "level": level if st == "recording" else None, "notes": notes, "harmony": harmony,
              "can_send": has_take and eng_ready, "can_send_why": why,
              "can_send_why_zh": why_zh, "can_send_why_en": why, "fake_mic": bool(t.get("fake")),
              "take_rev": rev, "board_notes": t.get("notes"), "result": t.get("result_name"),
              "kept": t.get("result") == proto.TR_KEPT,
              **({"volume_board": t["volume"]} if t.get("volume") is not None else {})}
        key = (st, rev)
        transition = None
        if self.seen_take is not None and key[0] != self.seen_take[0]:
            sim = getattr(self.lk, "kind", None) == "sim"
            src = ("（模拟器自带的旋律）" if sim else "（板子自带的测试旋律，不是麦克风）") if t.get("fake") else ""
            src_en = (" (the simulator's built-in melody)" if sim else
                      " (the board's built-in test melody, not the microphone)") if t.get("fake") else ""
            transition = {
                "recording": ("板子开始录" + src, "the board is recording" + src_en),
                "playing": (f"板子在放录的这一段和和声（{t.get('notes')} 个音）",
                            f"the board plays the take with harmony ({t.get('notes')} notes)"),
                "idle": ("板子停了" + (f"，录到 {t.get('notes')} 个音" if self.seen_take[0] == "recording" else ""),
                         "the board stopped" + (f", {t.get('notes')} notes in the take"
                                                if self.seen_take[0] == "recording" else "")),
            }.get(st)
        if transition and t.get("result") == proto.TR_KEPT and self.seen_take[0] == "recording":
            transition = ("板子停了：录得太短、没听到音，保留上一段（"
                          f"{len(notes)} 个音）" + ("，开始放上一段" if st == "playing" else ""),
                          "the board stopped: too short and no note heard, the previous take is kept "
                          f"({len(notes)} notes)" + ("; it plays the previous take" if st == "playing" else ""))
        self.seen_take = key
        m.note_take(m1, transition, cause=cause)

    # -------------------------------------------------------------------------------------------- board stream
    def _make_player(self):
        self._close_player()
        eng = self.engine
        if not (eng and eng.ready and self.ad and "spk" in self.ad.cap):
            return
        lk = self.lk
        try:
            self.player = eng.player_class(self.get_link, self.catalog_fn(), clock=time.monotonic)
            self.player_song = None
        except Exception as e:                       # noqa: BLE001
            self.player = None
            self.m.say("server", f"板子播放器没起来：{e}", f"the board player did not start: {e}")

    catalog_fn = staticmethod(lambda: None)          # set by verify_web: what BoardPlayer gets as its bundle

    def _close_player(self):
        p, self.player = self.player, None
        if p is not None:
            try:
                p.close()
            except Exception:                        # noqa: BLE001
                pass

    def _player_sync(self):
        m, p = self.m, self.player
        if p is None:
            return {"player": None}
        with m.lock:
            out, src, recipe, playing, pos = m.output, m.source, dict(m.recipe or {}), m.playing, m._now_pos()
        if out != "board":
            p.pause()
            return {"player": "paused (output mac)"}
        if self.player_song != src:
            p.load(src)
            self.player_song = src
        p.set_recipe(recipe)
        st = p.status() or {}
        if abs(float(st.get("position_s") or 0.0) - pos) > 0.3:
            p.seek(pos)
        (p.play if playing else p.pause)()
        return {"player": "playing" if playing else "paused"}

    # -------------------------------------------------------------------------------------------- off the thread
    def _render(self):
        """send_to_m2: the audio engine turns the take into the recorded source (seconds, never on the board thread)."""
        app, m = self.app, self.m
        try:
            with app.live_lock:
                pic = app.take_picture
            if not pic or not pic["notes"]:
                raise RuntimeError("no finished take with notes")
            stamp = time.strftime("%Y%m%d_%H%M%S")
            out_dir = self.songs_dir() / "recorded" / stamp
            notes = [{"midi": n["midi"], "on_ms": n["on_ms"], "off_ms": n["off_ms"]} for n in pic["notes"]]
            entry = self.engine.render(notes, tonic=None, bpm=None, out_dir=out_dir)
            self.on_recorded(entry, out_dir, stamp)
        except Exception as e:                       # noqa: BLE001
            m.recorded_failed(str(e)[:200], f"{type(e).__name__}: {e}"[:300])
            return
        self.perform([("player", None)], wait=3.0)

    on_recorded = staticmethod(lambda entry, folder, stamp: None)   # set by verify_web
    on_library = staticmethod(lambda: None)                         # set by verify_web: a library folder appeared

    def refresh_weather(self):
        fn = self.weather_fn
        try:
            r = fn()
        except Exception as e:                       # noqa: BLE001
            r = (False, f"weather offline ({type(e).__name__})", "天气连不上（离线）")
        self.m.set_weather(*r)

    weather_fn = staticmethod(lambda: (False, "weather: not wired", "天气：没接上"))   # set by verify_web


def takemod_name(midi):
    from . import audio_notes
    return audio_notes.midi_name(int(midi))

