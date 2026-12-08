"""/verify: the one owner of state (VERIFY_CONTRACT.md section 4). Pure: no link, no HTTP, no threads of its own.

    m = Machine(sources_fn, clock=time.monotonic, wall=datetime.now)
    effects = m.gesture("double", cause="board", acted=False)       # the board's button or the page's buttons
    answer, effects = m.intent({"source": "frost_dreamers"})         # the page's direct choices
    snap = m.snapshot()                                              # the JSON of GET /api/verify/state (most of it)

Every call that changes something bumps `rev` exactly once and records the cause ("board" | "page" | "server") in
`last_change`; transitions also add one line to `log` (newest last here, the web layer reverses it). Data that only
moves (position, level, the clock text) is computed when the state is read and does not bump `rev`.

Effects are what the board side must do, returned as tuples for verify_board.Hub to perform in its one thread:
    ("take", {"op": "toggle" | "play" | "stop_playback", "transpose", "tempo"})   take mode on the board
    ("player", None)          bring the board stream (BoardPlayer) in line with the state (output "board" only)
    ("spk_gain", n)           the board speaker's stream gain
    ("render", None)          turn the last take into the "recorded" source (audio engine, section 5)
    ("weather", None)         refresh the cat screen's weather (network, never on the board thread)
    ("cat_trial", {...})      a product quick trial (collect a note / slow start / stop), done by the web layer

Step lists (section 4.1), derived from what the source really has:
    m2_steps(song, tb)   none -> piano_cello -> nodrums -> orig -> other aligned backings -> unaligned ones (each only
                         if the CURRENT timebase has it). An unaligned backing plays alone, looped, voice muted.
    m3_steps(song)       orig -> voice_a -> voice_b (other vocals of orig after them) -> each cover timebase (its
                         first vocal) -> night with the voice used before the cover step -> back to orig.
                         A recorded take has none (Module 3 then says so).
"""
from __future__ import annotations

import os
import collections
import re
import datetime as _dt
import threading
import time

from . import product_device, proto

MODULES = (1, 2, 3, "cat")
GESTURES = ("single", "double", "triple", "long", "many")
CAUSES = ("board", "page", "server")
OUTPUTS = ("board", "mac")
LOG_MAX = 300
NONE_ACC = "none"
# What a single press does in Module 1 (0.7.1). "livecloud": the board harmonises in real time while the Mac records
# the same singing; the second press ends it and the recording goes to the cloud for the better harmony.
M1_MODES = {"livecloud": "实时和声，唱完再送云端重做", "realtime": "实时和声", "take": "录一段再放", "cloud": "录完送云端配和声"}
M1_GUARD = 35            # live guard: the board ignores what its microphone hears below -35 dB (its own speaker)
PC_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
DUO_ACTIVE = ("rec1", "wait2", "rec2", "processing")
RECORDED = "recorded"
M2_ORDER = ("piano_cello", "nodrums", "orig")
M3_VOICES = ("orig", "voice_a", "voice_b")
TRANSPOSE_RANGE, TEMPO_RANGE = (-12, 12), (50, 200)
GAIN_RANGE = (0, 100)
M1_VOLUME_DEFAULT = 20           # the board's own synth for takes (TK_CMD_SETTINGS volume), the owner's level

# one colour per module, dominant channel at full scale: the firmware caps brightness (proto.rgb_capped: 255 -> 24),
# so these land at 8..24 per channel on the LED. Kept apart from the board's own recording purple and playback cyan
# (and errors keep priority on the board): M1 orange, M2 blue, M3 green, cat warm white (breathing).
RGB = {1: (255, 64, 0, "steady"), 2: (0, 40, 255, "steady"), 3: (24, 255, 32, "steady"),
       "cat": (230, 190, 140, "breathe")}

ACC_WORDS = {NONE_ACC: ("只有人声 / 旋律", "voice or melody alone", "voice alone"),
             "piano_cello": ("钢琴 + 大提琴", "piano and cello", "piano+cello"),
             "nodrums": ("原曲伴奏（去鼓）", "original backing, no drums", "orig no drums"),
             "orig": ("原曲伴奏", "original backing", "orig backing"),
             "ambient_musicgen": ("氛围重编（不对齐，单独循环，人声静音）", "ambient re-imagining (not aligned: "
                                  "plays alone, looped, voice muted)", "ambient (alone)")}
VOICE_WORDS = {"orig": ("原唱", "original singer", "orig voice"), "voice_a": ("声线 A", "voice A", "voice A"),
               "voice_b": ("声线 B", "voice B", "voice B")}


class IntentError(ValueError):
    """A request the machine refuses without changing anything (-> 400: malformed)."""


class Refused(IntentError):
    """A well-formed request that cannot be done now (-> 200 {ok: false, reason_zh, reason_en}); nothing changed."""

    def __init__(self, zh, en):
        super().__init__(en)
        self.zh, self.en = zh, en


WEEKDAY_ZH = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


# ------------------------------------------------------------------------------------------------ bundle helpers
def timebase(song, tb_id):
    for tb in (song or {}).get("timebases", []) or []:
        if tb.get("id") == tb_id:
            return tb
    return None


def _items(tb, key):
    return [it for it in (tb or {}).get(key, []) or [] if isinstance(it, dict) and it.get("id")]


def acc_item(song, tb_id, acc_id):
    for it in _items(timebase(song, tb_id), "accompaniments"):
        if it["id"] == acc_id:
            return it
    return None


def is_aligned(item):
    return bool(item) and item.get("aligned", True) is not False and not item.get("loop")


def has_rain(song, tb_id):
    return any(l.get("id") == "rain" for l in _items(timebase(song, tb_id), "layers"))


def _acc_words(it_id, it=None):
    if it_id in ACC_WORDS:
        return ACC_WORDS[it_id]
    zh = (it or {}).get("label_zh") or it_id
    en = (it or {}).get("label_en") or it_id
    return zh, en, en


def m2_steps(song, tb_id):
    """The backing steps of Module 2 for this song in this timebase (only backings that timebase has)."""
    tb = timebase(song, tb_id)
    accs = _items(tb, "accompaniments")
    ids = [a["id"] for a in accs]
    order = [NONE_ACC] + [a for a in M2_ORDER if a in ids]
    order += [a["id"] for a in accs if is_aligned(a) and a["id"] not in order]
    order += [a["id"] for a in accs if not is_aligned(a) and a["id"] not in order]
    out = []
    for a in order:
        it = next((x for x in accs if x["id"] == a), None)
        zh, en, oled = _acc_words(a, it)
        out.append({"id": a, "label_zh": zh, "label_en": en, "oled": product_device.ascii21(oled),
                    "aligned": True if a == NONE_ACC else is_aligned(it)})
    return out


def voice_words(tb, vid):
    """(zh, en, oled) for a vocal: a synth vocal is a melody timbre, not a voice."""
    it = next((x for x in _items(tb, "vocals") if x["id"] == vid), {})
    if it.get("kind") == "synth":
        lz = it.get("label_zh") or it.get("label_en") or vid
        le = it.get("label_en") or vid
        short = re.sub(r"^\s*melody\s*", "", le, flags=re.I).strip(" ()").split(",")[0] or le   # "Melody (synth, ...)"
        return f"旋律：{lz}", f"melody: {le}", f"melody: {short}"
    if vid in VOICE_WORDS:
        return VOICE_WORDS[vid]
    lz, le = it.get("label_zh") or vid, it.get("label_en") or vid
    return lz, le, le


def m3_steps(song):
    """The voice steps of Module 3: [(timebase, vocal)] as dicts. [] for a recorded take (one voice only)."""
    if not song or song.get("kind") == RECORDED:
        return []
    orig = timebase(song, "orig")
    if orig is None:
        return []
    vids = [v["id"] for v in _items(orig, "vocals")]
    order = [v for v in M3_VOICES if v in vids] + [v for v in vids if v not in M3_VOICES]
    steps = [("orig", v) for v in order]
    before_cover = steps[-1][1] if steps else None
    for tb in song.get("timebases", []) or []:
        if str(tb.get("id", "")).startswith("cover"):
            vs = [v["id"] for v in _items(tb, "vocals")]
            if vs:
                steps.append((tb["id"], vs[0]))
    others = [tb for tb in song.get("timebases", []) or []
              if tb.get("id") not in ("orig",) and not str(tb.get("id", "")).startswith("cover")]
    others.sort(key=lambda tb: tb.get("id") != "night")      # night first, then any other timebase in file order
    for tb in others:
        nv = [v["id"] for v in _items(tb, "vocals")]
        if nv:
            steps.append((tb["id"], before_cover if before_cover in nv else nv[0]))
    out = []
    for tb_id, v in steps:
        tb = timebase(song, tb_id)
        vz, ve, vo = voice_words(tb, v)
        tz, te = (tb.get("label_zh") or tb_id), (tb.get("label_en") or tb_id)
        tag = "night" if tb_id == "night" else tb_id
        if tb_id != "orig" and len(vo) + 1 + len(tag) > 21:
            tag = "N" if tb_id == "night" else tb_id[:4]
        oled = vo if tb_id == "orig" else f"{vo[:21 - len(tag) - 1].rstrip()} {tag}"
        out.append({"id": f"{tb_id}:{v}", "timebase": tb_id, "vocal": v, "label_zh": f"{vz} · {tz}",
                    "label_en": f"{ve} · {te}", "oled": product_device.ascii21(oled)})
    return out


def recipe_problem(song, r):
    """None if the recipe exists for this source, else why not (English). Accompaniment "none" is allowed."""
    if not isinstance(r, dict):
        return "recipe must be an object"
    tb = timebase(song, r.get("timebase"))
    if tb is None:
        return f"timebase {r.get('timebase')!r} does not exist for {song.get('id')}"
    if r.get("vocal") not in [v["id"] for v in _items(tb, "vocals")]:
        return f"vocal {r.get('vocal')!r} does not exist in timebase {tb['id']}"
    acc = r.get("accompaniment")
    if acc != NONE_ACC and acc not in [a["id"] for a in _items(tb, "accompaniments")]:
        return f"accompaniment {acc!r} does not exist in timebase {tb['id']}"
    if r.get("rain") and not has_rain(song, tb["id"]):
        return f"timebase {tb['id']} has no rain layer"
    return None


def fit_recipe(song, want):
    """The closest recipe that exists: (recipe, [notes in English]). Backing fallback: same, piano_cello, first
    aligned, none. Vocal fallback: same, first of the timebase."""
    want = dict(want or {})
    notes = []
    tbs = [tb["id"] for tb in song.get("timebases", []) or []]
    tb_id = want.get("timebase") if want.get("timebase") in tbs else ("orig" if "orig" in tbs else tbs[0])
    if want.get("timebase") not in (None, tb_id):
        notes.append(f"timebase {want.get('timebase')} -> {tb_id}")
    vids = [v["id"] for v in _items(timebase(song, tb_id), "vocals")]
    vocal = want.get("vocal") if want.get("vocal") in vids else (vids[0] if vids else None)
    if want.get("vocal") not in (None, vocal):
        notes.append(f"vocal {want.get('vocal')} -> {vocal}")
    accs = _items(timebase(song, tb_id), "accompaniments")
    aids = [a["id"] for a in accs]
    acc = want.get("accompaniment")
    if acc != NONE_ACC and acc not in aids:
        new = "piano_cello" if "piano_cello" in aids else next((a["id"] for a in accs if is_aligned(a)), NONE_ACC)
        if acc is not None:
            notes.append(f"backing {acc} -> {new} (not in timebase {tb_id})")
        acc = new
    rain = bool(want.get("rain")) and has_rain(song, tb_id)
    return {"timebase": tb_id, "vocal": vocal, "accompaniment": acc, "rain": rain}, notes


def tempo_ratio(song, tb_id):
    try:
        return float((timebase(song, tb_id) or {}).get("tempo_ratio", 1.0)) or 1.0
    except (TypeError, ValueError):
        return 1.0


def tb_duration(song, tb_id):
    tb = timebase(song, tb_id) or {}
    if tb.get("duration_s"):
        return float(tb["duration_s"])
    sr = song.get("_sr") or 44100
    return float(tb.get("frames") or 0) / float(sr)


def recipe_unaligned(song, r):
    it = acc_item(song, r["timebase"], r["accompaniment"])
    return it is not None and not is_aligned(it)


def recipe_duration(song, r):
    if recipe_unaligned(song, r):
        it = acc_item(song, r["timebase"], r["accompaniment"])
        return float(it.get("duration_s") or 0.0) or None
    return tb_duration(song, r["timebase"]) or None


def map_position(pos, song, tb_from, tb_to):
    """Same musical moment in another timebase: position scales by tempo_ratio (night 0.88 -> longer)."""
    return pos * tempo_ratio(song, tb_from) / tempo_ratio(song, tb_to)


def _ascii(s):
    return product_device.ascii21(s)


# ------------------------------------------------------------------------------------------------ the machine
class Machine:
    def __init__(self, sources_fn, clock=time.monotonic, wall=None):
        """sources_fn() -> [{id, title, title_ascii, kind: "bundle" | "recorded", song}] (song: bundle-shaped)."""
        self.sources_fn = sources_fn
        self.clock = clock
        self.wall = wall or (lambda: _dt.datetime.now().astimezone())
        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.rev = 0
        self.last_change = {"rev": 0, "cause": "server", "what_en": "server started"}
        self.log = collections.deque(maxlen=LOG_MAX)
        self.module = 1
        self.source = None
        self.recipe = None
        self.playing = False
        self.pos_s, self.pos_t = 0.0, clock()
        self.aligned_pos = None          # the song position saved while an unaligned backing plays alone
        self.output = "mac"
        self.output_wanted = "mac"       # the owner's choice; kept across reconnects while the board has "spk"
        self.player = None               # BoardPlayer.status() while output is "board" (set by the hub)
        self.mac_report = None           # {position_s, playing, at}: the page's last /api/verify/now
        self.board = {"connected": False, "target": None, "reason": "not connected yet",
                      "reason_zh": "还没连接", "reason_en": "not connected yet", "kind": None,
                      "simulator": False, "port": None, "fw": None, "ver": None, "cap": [], "spk_fs": None,
                      "host_present": None, "last_gesture": None, "spk": None, "readback": None, "busy": None,
                      "session": False}
        self.spk_gain = 0
        self.engine = {"engine": "not_available", "note": "audio engine not loaded yet",
                       "note_zh": "音频引擎还没装上", "note_en": "audio engine not loaded yet"}
        self._refusal = None             # (zh, en) set by a gesture / intent that could not do what was asked
        self.m1 = {"state": "idle", "level": None, "notes": [], "harmony": [], "transpose": 0, "tempo": 100,
                   "volume": M1_VOLUME_DEFAULT, "volume_board": None,
                   "can_send": False, "can_send_why": "no take yet",
                   "can_send_why_zh": "还没有录好的一段", "can_send_why_en": "no take yet", "fake_mic": None, "take_rev": 0,
                   "board_notes": None,
                   # 0.7.1: what a single press does with a Mac present. "realtime": the board harmonises while she
                   # sings (live mode, guard on); "take": record, then play back with harmony (0.7.0)
                   "mode": "livecloud", "tonic": 0, "live": False, "guard": M1_GUARD}
        self.recorded = {"exists": False, "stamp": None, "key": None, "bpm": None, "chords": [], "note": None, "note_zh": None,
                         "note_en": None,
                         "busy": False}
        self.cat = {"on": False, "weather_text": "weather: asking",
                    "weather_text_zh": "天气：正在问", "weather_text_en": "weather: asking", "weather_ok": None, "trial": None}
        # 0.7.1: the two-take live flow (verify_duo.py). state: idle | rec1 | wait2 | rec2 | processing | ready | error
        self.duo = {"state": "idle", "t0": None, "level": None, "stage": None, "s1_s": None, "s2_s": None,
                    "error": None, "result": None, "solo": False}
        self.oled, self.breathe, self.rgb = ["", "", "", ""], False, {"r": 0, "g": 0, "b": 0, "mode": "off"}
        self.display_seq = 0
        self._pick_default_source()
        self._render_display()

    # -------------------------------------------------------------------------------------------- sources
    def sources(self):
        try:
            return list(self.sources_fn() or [])
        except Exception:                          # noqa: BLE001 - a broken bundle must not break the state
            return []

    def source_entry(self, sid=None):
        sid = sid or self.source
        return next((s for s in self.sources() if s["id"] == sid), None)

    def song(self):
        e = self.source_entry()
        return e["song"] if e else None

    def _pick_default_source(self):
        srcs = [s for s in self.sources() if s["kind"] == "bundle"]
        if srcs:
            self.source = srcs[0]["id"]
            self.recipe, _ = fit_recipe(srcs[0]["song"], {"timebase": "orig", "vocal": "orig",
                                                           "accompaniment": "piano_cello"})

    def _ensure_source(self):
        """The bundle may change under us (a new sync): keep source and recipe valid. Caller holds the lock."""
        e = self.source_entry()
        if e is None:
            old = self.source
            self._pick_default_source()
            return old != self.source
        if self.recipe is None or recipe_problem(e["song"], self.recipe):
            self.recipe, _ = fit_recipe(e["song"], self.recipe or {})
            return True
        return False

    # -------------------------------------------------------------------------------------------- position
    def _now_pos(self):
        if self.output == "board" and self.player and self.player.get("position_s") is not None:
            return float(self.player["position_s"])
        p = self.pos_s + ((self.clock() - self.pos_t) if self.playing else 0.0)
        song = self.song()
        dur = recipe_duration(song, self.recipe) if song and self.recipe else None
        if dur and p >= dur:
            p = p % dur                  # both aligned songs and the unaligned loop wrap around
        return max(0.0, p)

    def _set_pos(self, p):
        self.pos_s, self.pos_t = max(0.0, float(p)), self.clock()
        if self.player and self.player.get("position_s") is not None:
            # the board player's last status is older than this decision (seek, recipe change): the server's
            # position rules until the next status, so _player_sync seeks to it
            self.player = dict(self.player, position_s=self.pos_s)

    def _set_playing(self, on):
        p = self._now_pos()
        self.playing = bool(on)
        self._set_pos(p)

    def _change_recipe(self, song, new):
        """Apply a valid recipe, carrying the position over (tempo ratio, unaligned loop). Caller holds the lock."""
        old = self.recipe
        p = self._now_pos()
        was_un = recipe_unaligned(song, old) if old else False
        now_un = recipe_unaligned(song, new)
        if now_un and not was_un:
            self.aligned_pos = (p, old["timebase"])
            p = 0.0
        elif was_un and not now_un:
            sp, stb = self.aligned_pos or (0.0, new["timebase"])
            p = map_position(sp, song, stb, new["timebase"])
            self.aligned_pos = None
        elif not now_un and old and old["timebase"] != new["timebase"]:
            p = map_position(p, song, old["timebase"], new["timebase"])
        self.recipe = dict(new)
        self._set_pos(p)

    # -------------------------------------------------------------------------------------------- changes
    def _bump(self, cause, what_zh=None, what_en=None, log=True, simulated=False, extra=None):
        """One state change: rev + 1, the cause recorded, one log line (unless log=False), display re-rendered,
        long polls woken. Caller holds the lock."""
        assert cause in CAUSES, cause
        self.rev += 1
        self.last_change = {"rev": self.rev, "cause": cause, "what_en": what_en or "", "logged": bool(log)}
        if log:
            e = {"t": self.wall().strftime("%H:%M:%S"), "rev": self.rev, "what_zh": what_zh or what_en or "",
                 "what_en": what_en or what_zh or "", "cause": cause}
            if simulated:
                e["simulated"] = True
            if extra:
                e.update(extra)
            self.log.append(e)
        self._render_display()
        self.cond.notify_all()

    def say(self, cause, zh, en, **kw):
        with self.lock:
            self._bump(cause, zh, en, **kw)

    def wait_newer(self, since, timeout, alive=None, slice_s=0.5):
        """Block until rev > since or timeout. alive() -> False stops early (client gone). Never holds anything
        but this machine's own lock while waiting (Condition.wait releases it)."""
        end = time.monotonic() + max(0.0, timeout)
        with self.cond:
            while self.rev <= since:
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self.cond.wait(min(slice_s, left))
                if alive is not None and not alive():
                    return False
            return True

    def wake_all(self):
        with self.cond:
            self.cond.notify_all()

    # -------------------------------------------------------------------------------------------- gestures
    def gesture(self, g, cause, immediate=False, acted=False, host_present=None, simulated=False, t_ms=None):
        """The board's button (cause "board", from its GESTURE event) or the page's buttons (cause "page",
        simulated True): the same code. Returns the effects."""
        self._refusal = None
        if g not in GESTURES:
            raise IntentError(f"gesture must be one of {', '.join(GESTURES)}")
        if cause not in CAUSES:
            raise IntentError("bad cause")
        with self.lock:
            self._ensure_source()
            self.board["last_gesture"] = {"gesture": g, "cause": cause, "immediate": bool(immediate),
                                          "acted": bool(acted), "simulated": bool(simulated), "t_ms": t_ms,
                                          "at": self.wall().strftime("%H:%M:%S")}
            if host_present is not None:
                self.board["host_present"] = bool(host_present)
            who = {"board": ("板子按钮", "board button"), "page": ("页面按钮（模拟）", "page button (simulated)"),
                   "server": ("服务器", "server")}[cause]
            fx = []
            words = {"single": ("按一下", "single press"), "double": ("按两下", "double press"),
                     "triple": ("按三下", "triple press"), "long": ("长按", "long press"),
                     "many": ("按了四下以上", "four or more presses")}[g]
            head_zh, head_en = f"{who[0]}：{words[0]}", f"{who[1]}: {words[1]}"
            if immediate:
                head_zh += "（立即）"
                head_en += " (immediate)"
            if g == "many" and os.environ.get("DUET_DUO_FIXED_S1") and self.duo["state"] != "processing":
                # 12-07 demo: four or more presses = the one-take flow with the second fixed song (long press = the first)
                was = self.playing
                self._set_playing(False)
                self.cat["on"] = False
                if self.module == "cat":
                    self.module = 2
                fx += [("player", None), ("duo", {"op": "long", "pick": 1})]
                self._bump(cause, head_zh + "：一段流程（第 2 首固定歌）的下一步" + ("，暂停播放" if was else ""),
                           head_en + ": next step of the one-take flow (second fixed song)" + (", playback paused" if was else ""),
                           simulated=simulated)
                return fx
            if g == "many":
                self._bump(cause, head_zh + "，不做任何事", head_en + ", no action", simulated=simulated)
                return fx
            if acted and g != "single":
                # the board acted alone (it did not see the Mac's beats): mirror the module, do not act again
                self.module = {"double": 2, "triple": 3, "long": "cat"}[g]
                self.cat["on"] = g == "long"
                self._bump(cause, head_zh + "：板子没收到 Mac 的心跳，自己处理了（Mac 不再动作）",
                           head_en + ": the board acted alone (no Mac beat seen); the Mac does not act again",
                           simulated=simulated)
                return fx
            if g == "single":
                return self._g_single(cause, acted, head_zh, head_en, simulated)
            if g == "long":
                # 0.7.1: the long press drives the two-take live flow (it was the cat screen until 0.7.0)
                was = self.playing
                self._set_playing(False)
                self.cat["on"] = False
                if self.module == "cat":
                    self.module = 2
                fx += [("player", None), ("duo", {"op": "long", "pick": 0})]
                self._bump(cause, head_zh + "：两段实录的下一步" + ("，暂停播放" if was else ""),
                           head_en + ": next step of the two-take flow" + (", playback paused" if was else ""),
                           simulated=simulated)
                return fx
            if self.duo["state"] in DUO_ACTIVE:
                self._refusal = ("两段实录进行中，现在只认长按（或网页上的 Reset）",
                                 "the two-take flow is running: only a long press (or Reset on the page) acts now")
                self._bump(cause, head_zh + "：" + self._refusal[0], head_en + ": " + self._refusal[1],
                           simulated=simulated)
                return fx
            if self.m1["state"] == "recording":
                self.module = 1
                self._refusal = ("板子正在录，先按一下停", "the board is recording; press once to stop first")
                self._bump(cause, head_zh + "：板子正在录，先按一下停", head_en +
                           ": the board is recording; press once to stop first", simulated=simulated)
                return fx
            if self.m1["state"] == "playing":
                fx.append(("take", {"op": "stop_playback"}))
            if self.m1.get("live"):
                fx.append(("live", {"op": "stop"}))       # the microphone would hear the song and harmonise it
            self.cat["on"] = False
            if g == "double":
                fx += self._step_m2(cause, head_zh, head_en, simulated)
            else:
                fx += self._step_m3(cause, head_zh, head_en, simulated)
            return fx

    def _g_single(self, cause, acted, head_zh, head_en, simulated):
        fx = []
        was = self.playing
        self._set_playing(False)
        self.module, self.cat["on"] = 1, False
        if was:
            fx.append(("player", None))
        st = self.m1["state"]
        if self.m1.get("mode") == "livecloud" and self.board["connected"] and (
                self.m1.get("live") or self.duo["state"] not in DUO_ACTIVE):
            on = bool(self.m1.get("live"))
            fx.append(("live", {"op": "stop_send" if on else "start_rec"}))
            key = PC_NAMES[int(self.m1.get("tonic", 0)) % 12]
            self._bump(cause, f"{head_zh}：模块 1，" + ("实时和声结束，录音送去云端重做和声" if on else
                                                   f"实时和声开始（{key} 大调），同时录音") + ("，暂停播放" if was else ""),
                       f"{head_en}: Module 1, " + ("real-time harmony ends, the recording goes to the cloud" if on else
                                                   f"real-time harmony starts (key of {key} major) and the Mac records")
                       + (", playback paused" if was else ""), simulated=simulated)
            return fx
        if self.m1.get("mode") == "cloud" and self.board["connected"] and (
                self.duo["state"] not in DUO_ACTIVE or (self.duo.get("solo") and self.duo["state"] == "rec1")):
            rec = self.duo["state"] == "rec1"
            fx.append(("duo", {"op": "solo"}))
            self._bump(cause, f"{head_zh}：模块 1 事后和声，" + ("停，送去云端配和声" if rec else "开始录（唱完再按一下）")
                       + ("，暂停播放" if was else ""),
                       f"{head_en}: Module 1 harmony afterwards, " + ("stop, generating" if rec else "recording (press once more when done)")
                       + (", playback paused" if was else ""), simulated=simulated)
            return fx
        if self.duo["state"] in DUO_ACTIVE:
            self._refusal = ("两段实录进行中，现在只认长按（或网页上的 Reset）",
                             "the two-take flow is running: only a long press (or Reset on the page) acts now")
            self._bump(cause, head_zh + "：" + self._refusal[0], head_en + ": " + self._refusal[1], simulated=simulated)
            return fx
        if self.m1.get("mode") == "realtime" and self.board["connected"]:
            on = bool(self.m1.get("live"))
            fx.append(("live", {"op": "stop" if on else "start"}))
            key = PC_NAMES[int(self.m1.get("tonic", 0)) % 12]
            self._bump(cause, f"{head_zh}：模块 1 实时和声，" + ("停" if on else f"开始（{key} 大调，你唱，板子同时唱三度）")
                       + ("，暂停播放" if was else ""),
                       f"{head_en}: Module 1 real-time harmony, " + ("stop" if on else f"start (key of {key} major)")
                       + (", playback paused" if was else ""), simulated=simulated)
            return fx
        if cause == "board" and acted:
            # the board acted by itself; what it did shows in the take state that follows (logged separately)
            zh, en = "板子自己处理（录 / 停 / 放，见下一条）", "the board acts by itself (record / stop / play: see the next line)"
        elif not self.board["connected"]:
            self._refusal = ("模块 1 要连着板子（录音在板子上）", "Module 1 needs the board (the take is recorded on the board)")
            self._bump(cause, head_zh + "：模块 1 要连着板子（录音在板子上）",
                       head_en + ": Module 1 needs the board (the take is recorded on the board)", simulated=simulated)
            return fx
        else:
            fx.append(("take", {"op": "toggle"}))
            zh = {"idle": "让板子开始录", "recording": "让板子停下并放回", "playing": "让板子停止放音"}[st]
            en = {"idle": "asking the board to record", "recording": "asking the board to stop and play back",
                  "playing": "asking the board to stop its playback"}[st]
        self._bump(cause, f"{head_zh}：模块 1，{zh}" + ("，暂停播放" if was else ""),
                   f"{head_en}: Module 1, {en}" + (", playback paused" if was else ""), simulated=simulated)
        return fx

    def _start_if_idle(self):
        if not self.playing:
            self._set_playing(True)
            return True
        return False

    def _step_m2(self, cause, head_zh, head_en, simulated):
        song = self.song()
        self.module = 2
        if song is None:
            self._bump(cause, head_zh + "：没有可用的歌", head_en + ": no source available", simulated=simulated)
            return []
        steps = m2_steps(song, self.recipe["timebase"])
        ids = [s["id"] for s in steps]
        cur = self.recipe["accompaniment"]
        nxt = steps[(ids.index(cur) + 1) % len(steps)] if cur in ids else steps[0]
        new = dict(self.recipe, accompaniment=nxt["id"])
        self._change_recipe(song, new)
        started = self._start_if_idle()
        tail_zh = "，从上次的位置开始放" if started else ""
        tail_en = ", playback starts from the last position" if started else ""
        self._bump(cause, f"{head_zh}：模块 2，伴奏 → {nxt['label_zh']}{tail_zh}",
                   f"{head_en}: Module 2, backing -> {nxt['label_en']}{tail_en}", simulated=simulated)
        return [("player", None)]

    def _step_m3(self, cause, head_zh, head_en, simulated):
        song = self.song()
        self.module = 3
        if song is None:
            self._bump(cause, head_zh + "：没有可用的歌", head_en + ": no source available", simulated=simulated)
            return []
        steps = m3_steps(song)
        if not steps:
            self._refusal = ("模块 3 只对包里的歌有用，录的旋律只有一个声音", "Module 3 works on bundle songs only; the "
                             "recorded melody has one voice")
            self._bump(cause, head_zh + "：模块 3 只对包里的歌有用，录的旋律只有一个声音，什么都没做",
                       head_en + ": Module 3 works on bundle songs only; the recorded melody has one voice, "
                       "nothing changed", simulated=simulated)
            return []
        keys = [(s["timebase"], s["vocal"]) for s in steps]
        cur = (self.recipe["timebase"], self.recipe["vocal"])
        nxt = steps[(keys.index(cur) + 1) % len(steps)] if cur in keys else steps[0]
        want = dict(self.recipe, timebase=nxt["timebase"], vocal=nxt["vocal"])
        pre = []
        if recipe_unaligned(song, self.recipe):
            # an unaligned backing mutes the voice: a voice step would be inaudible, so the backing goes aligned
            want["accompaniment"] = "piano_cello"
            pre.append(f"backing {self.recipe['accompaniment']} -> piano_cello (it muted the voice)")
        new, notes = fit_recipe(song, want)
        notes = pre + notes
        self._change_recipe(song, new)
        started = self._start_if_idle()
        tail_zh = ("，伴奏换成 " + new["accompaniment"] + "（原来的这一版没有）") if notes else ""
        tail_en = ("; " + "; ".join(notes)) if notes else ""
        if started:
            tail_zh += "，从上次的位置开始放"
            tail_en += "; playback starts from the last position"
        self._bump(cause, f"{head_zh}：模块 3，声线 → {nxt['label_zh']}{tail_zh}",
                   f"{head_en}: Module 3, voice -> {nxt['label_en']}{tail_en}", simulated=simulated)
        return [("player", None)]

    def set_module(self, n):
        """The page picks the module directly (0.7.1); the board's presses keep working on top of it."""
        if n not in (1, 2, 3, "cat"):
            raise IntentError("module must be 1, 2, 3 or cat")
        with self.lock:
            if self.duo["state"] in DUO_ACTIVE:
                raise IntentError("the two-take flow is running; Reset it first")
            self.module, self.cat["on"] = n, n == "cat"
            if n == "cat":
                self._set_playing(False)
            self._bump("page", f"页面：直接选了模块 {n}", f"page: module {n} picked directly")

    def m1_set(self, mode=None, tonic=None):
        """The page's Module 1 choices (0.7.1): what a single press does, and the key of the real-time harmony."""
        with self.lock:
            if mode is not None:
                if mode not in M1_MODES:
                    raise IntentError("mode must be one of " + ", ".join(M1_MODES))
                if self.m1.get("live") or self.m1["state"] != "idle":
                    raise IntentError("stop Module 1 first (press once)")
                self.m1["mode"] = mode
            if tonic is not None:
                if isinstance(tonic, bool) or not isinstance(tonic, int) or not 0 <= tonic <= 11:
                    raise IntentError("tonic must be 0..11")
                self.m1["tonic"] = tonic
            self._bump("page", f"页面：模块 1 = {M1_MODES[self.m1['mode']]}，"
                       f"{PC_NAMES[self.m1['tonic']]} 大调", f"page: Module 1 = {self.m1['mode']}, key of {PC_NAMES[self.m1['tonic']]} major")
            return [("live", {"op": "retune"})] if self.m1.get("live") and tonic is not None else []

    def m1_live(self, on, cause, zh, en):
        with self.lock:
            self.m1["live"] = bool(on)
            self._bump(cause, zh, en)

    def duo_set(self, cause, zh, en, extra=None, **kw):
        """The two-take flow changed (verify_duo.py): new fields, one log line, the display follows."""
        with self.lock:
            self.duo.update(kw)
            self._bump(cause, zh, en, extra=extra)

    def duo_elapsed(self):
        t0 = self.duo.get("t0")
        return max(0.0, self.clock() - t0) if t0 is not None else 0.0

    def take_refusal(self):
        """(zh, en) of what the last gesture / intent could not do, or None (then cleared)."""
        r, self._refusal = self._refusal, None
        return r

    # -------------------------------------------------------------------------------------------- intents
    def intent(self, body):
        """The page's direct choices (cause "page"). Returns (answer, effects). Raises IntentError (nothing
        changed) on a bad request. One key per request is the normal case; several are applied in a fixed order."""
        if not isinstance(body, dict) or not body:
            raise IntentError("intent must be a non-empty object")
        known = ("source", "recipe", "output", "seek_s", "play", "m1", "send_to_m2", "cat", "spk_gain")
        unknown = [k for k in body if k not in known]
        if unknown:
            raise IntentError(f"unknown intent {unknown[0]!r}; known: {', '.join(known)}")
        fx, answer = [], {"ok": True}
        with self.lock:
            self._refusal = None
            self._ensure_source()
            self._check_intent(body)            # validate everything first: a bad request changes nothing
            if "source" in body:
                fx += self._i_source(body["source"])
            if "recipe" in body:
                fx += self._i_recipe(body["recipe"])
            if "output" in body:
                fx += self._i_output(body["output"])
            if "seek_s" in body:
                fx += self._i_seek(body["seek_s"])
            if "play" in body:
                fx += self._i_play(body["play"])
            if "m1" in body:
                fx += self._i_m1(body["m1"])
            if "send_to_m2" in body:
                fx += self._i_send()
            if "cat" in body:
                fx += self._i_cat(body["cat"])
            if "spk_gain" in body:
                fx += self._i_gain(body["spk_gain"])
            answer["rev"] = self.rev
            ref = self.take_refusal()
            if ref:
                answer.update(ok=False, reason_zh=ref[0], reason_en=ref[1])
        return answer, fx

    @staticmethod
    def _intnum(v, what, lo, hi):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or int(v) != v:
            raise IntentError(f"{what} must be an integer {lo}..{hi}, got {v!r}")
        if not lo <= int(v) <= hi:
            raise IntentError(f"{what} must be in {lo}..{hi}, got {int(v)}")
        return int(v)

    def _check_intent(self, b):
        if "source" in b and self.source_entry(b["source"]) is None:
            raise IntentError(f"unknown source {b['source']!r}; have: {', '.join(s['id'] for s in self.sources())}")
        if "recipe" in b:
            song = (self.source_entry(b.get("source")) or {}).get("song") if "source" in b else self.song()
            r = b["recipe"]
            if not isinstance(r, dict):
                raise IntentError("recipe must be an object {timebase, vocal, accompaniment, rain}")
            full = dict(self.recipe or {}, **{k: r[k] for k in ("timebase", "vocal", "accompaniment", "rain") if k in r})
            why = recipe_problem(song, full) if song else "no source"
            if why:
                raise IntentError(why)
        if "output" in b:
            if b["output"] not in OUTPUTS:
                raise IntentError("output must be 'board' or 'mac'")
            if b["output"] == "board" and "board" not in self.outputs_available():
                zh, en = self.board_output_why_both()
                raise Refused("板子喇叭现在用不了：" + zh, "output 'board' is not available: " + en)
        if "seek_s" in b:
            v = b["seek_s"]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v < 0 or v > 3600:
                raise IntentError("seek_s must be a number of seconds >= 0")
        if "play" in b and not isinstance(b["play"], bool):
            raise IntentError("play must be true or false")
        if "m1" in b:
            m = b["m1"]
            if not isinstance(m, dict):
                raise IntentError("m1 must be an object {transpose, tempo, replay}")
            if "transpose" in m:
                self._intnum(m["transpose"], "m1.transpose", *TRANSPOSE_RANGE)
            if "tempo" in m:
                self._intnum(m["tempo"], "m1.tempo", *TEMPO_RANGE)
            if "volume" in m:
                self._intnum(m["volume"], "m1.volume", 0, 100)
            if "replay" in m and not isinstance(m["replay"], bool):
                raise IntentError("m1.replay must be true or false")
            if m.get("replay") and not self.board["connected"]:
                raise Refused("板子没连上：再放一遍是在板子上放的", "the board is not connected: the take is replayed on the board")
        if "send_to_m2" in b and b["send_to_m2"] is not True:
            raise IntentError("send_to_m2 must be true")
        if "cat" in b:
            c = b["cat"]
            if not isinstance(c, dict) or len(c) != 1 or next(iter(c)) not in ("note", "slow_start", "stop") \
                    or next(iter(c.values())) is not True:
                raise IntentError("cat must be {note:true} or {slow_start:true} or {stop:true}")
        if "spk_gain" in b:
            self._intnum(b["spk_gain"], "spk_gain", *GAIN_RANGE)
            if not self.board["connected"]:
                raise Refused("板子没连上，调不了板子喇叭的音量", "the board is not connected")
            if "spk" not in self.board["cap"]:
                raise Refused("这个固件还不能从 Mac 往板子喇叭送声音（第一阶段固件），音量没有用",
                              "this firmware has no speaker stream (cap has no 'spk'; stage 1 firmware)")

    def _i_source(self, sid):
        e = self.source_entry(sid)
        song = e["song"]
        old = self.source
        self.source = sid
        self.recipe, notes = fit_recipe(song, self.recipe or {})
        self.aligned_pos = None
        self._set_pos(0.0)
        self._bump("page", f"页面：音源换成《{e['title']}》，从头开始" + ("（" + "；".join(notes) + "）" if notes else ""),
                   f"page: source -> {e['title']}, from the start" + (" (" + "; ".join(notes) + ")" if notes else ""),
                   extra={"from": old})
        return [("player", None)]

    def _i_recipe(self, r):
        song = self.song()
        new = dict(self.recipe, **{k: r[k] for k in ("timebase", "vocal", "accompaniment") if k in r})
        if "rain" in r:
            new["rain"] = bool(r["rain"])
        self._change_recipe(song, new)
        self._bump("page", f"页面：配方 {self._recipe_text()}", f"page: recipe {self._recipe_text()}")
        return [("player", None)]

    def _i_output(self, out):
        if out == self.output:
            self._bump("page", f"页面：输出已经是 {out}", f"page: output is already {out}")
            return []
        p = self._now_pos()
        self.output = out
        self.output_wanted = out
        self.player = None              # an older status belongs to the other output: the server's position rules
        self._set_pos(p)
        self._bump("page", f"页面：输出换成{'板子喇叭' if out == 'board' else ' Mac'}，位置 {p:.1f} 秒不变",
                   f"page: output -> {'board speaker' if out == 'board' else 'Mac'}, position kept at {p:.1f} s")
        return [("player", None)]

    def _i_seek(self, s):
        song = self.song()
        dur = recipe_duration(song, self.recipe) if song else None
        p = min(float(s), dur) if dur else float(s)
        self._set_pos(p)
        self._bump("page", f"页面：跳到 {p:.1f} 秒", f"page: seek to {p:.1f} s")
        return [("player", None)]

    def _i_play(self, on):
        self._set_playing(on)
        self._bump("page", "页面：" + ("播放" if on else "暂停"), "page: " + ("play" if on else "pause"))
        return [("player", None)]

    def _i_m1(self, m):
        if "transpose" in m:
            self.m1["transpose"] = int(m["transpose"])
        if "tempo" in m:
            self.m1["tempo"] = int(m["tempo"])
        fx = []
        if "volume" in m:
            old = self.m1["volume"]
            self.m1["volume"] = int(m["volume"])
            if self.board["connected"]:
                fx.append(("take_settings", {"volume": self.m1["volume"]}))
            if not m.get("replay") and "transpose" not in m and "tempo" not in m:
                tail_zh = "" if self.board["connected"] else "（板子没连上，连上后再发）"
                tail_en = "" if self.board["connected"] else " (the board is not connected: sent on connect)"
                self._bump("page", f"页面：板子自己放录音的音量 {old} → {self.m1['volume']}{tail_zh}",
                           f"page: the board's own take playback volume {old} -> {self.m1['volume']}{tail_en}")
                return fx
        tt = f"移调 {self.m1['transpose']:+d}，速度 {self.m1['tempo']}%"
        tt_en = f"transpose {self.m1['transpose']:+d}, tempo {self.m1['tempo']}%"
        if m.get("replay"):
            self.module = 1
            was = self.playing
            self._set_playing(False)
            self._bump("page", f"页面：模块 1 用板子再放一遍（{tt}）" + ("，暂停播放" if was else ""),
                       f"page: Module 1 replays the take on the board ({tt_en})" + (", playback paused" if was else ""))
            return fx + [("player", None), ("take", {"op": "play", "transpose": self.m1["transpose"],
                                                     "tempo": self.m1["tempo"]})]
        self._bump("page", f"页面：模块 1 的放音设置 {tt}", f"page: Module 1 playback settings {tt_en}")
        return fx

    def _i_send(self):
        if not self.m1["can_send"]:
            self._refusal = (self.m1.get("can_send_why_zh") or self.m1["can_send_why"], self.m1["can_send_why"])
            self._bump("page", "页面：想送到模块 2，但不行：" + (self.m1.get("can_send_why_zh") or self.m1["can_send_why"]),
                       "page: send to Module 2 refused: " + self.m1["can_send_why"])
            return []
        self.recorded["busy"] = True
        self._bump("page", "页面：把录的旋律送到模块 2（配和弦、钢琴和大提琴）",
                   "page: sending the take to Module 2 (chords, piano and cello)")
        return [("render", None)]

    def _i_cat(self, c):
        what = next(iter(c))
        words = {"note": ("收集一个音", "collect a note"), "slow_start": ("慢慢起步", "slow start"),
                 "stop": ("停下快速试用", "stop the quick trial")}[what]
        self.module, self.cat["on"] = "cat", True
        self._bump("page", f"页面：猫模式的快速试用：{words[0]}", f"page: cat quick trial: {words[1]}")
        return [("cat_trial", {"what": what})]

    def _i_gain(self, n):
        n = int(n)
        old = self.spk_gain
        self.spk_gain = n
        self._bump("page", f"页面：板子喇叭音量 {old} → {n}", f"page: board speaker volume {old} -> {n}")
        return [("spk_gain", n)]

    # -------------------------------------------------------------------------------------------- server / board
    def set_engine(self, engine, note):
        with self.lock:
            if (engine, note) != (self.engine["engine"], self.engine["note"]):
                zh = "音频引擎已就绪" if engine == "ready" else "音频引擎用不了（只能用 Mac 放）：" + note
                self.engine = {"engine": engine, "note": note, "note_zh": zh, "note_en": note}
                self._bump("server", f"音频引擎：{engine}（{note}）", f"audio engine: {engine} ({note})")

    def board_connected(self, info, target, kind, port, cause="page", via=None):
        """A verify session started on a link (after the page's connect). The speaker gain is 0 again."""
        cap = info.get("cap") or []
        cap = sorted(cap) if isinstance(cap, (set, frozenset, list, tuple)) else sorted(str(cap))
        with self.lock:
            sim = kind == "sim"
            self.board.update(connected=True, target=target, reason=None, reason_zh=None, reason_en=None,
                              kind="simulator" if sim else "board",
                              simulator=sim, port=port, fw=info.get("fw"), ver=info.get("ver"), cap=cap,
                              spk_fs=info.get("spk_fs"), host_present=None, spk=None, readback=None, busy=None,
                              session=True)
            self.spk_gain = 0                   # safety: the owner raises it by hand after every connect
            p = self._now_pos()
            want = "board" if self.output_wanted == "board" and "board" in self.outputs_available() else "mac"
            self.output, self.player = want, None
            self._set_pos(p)
            what = f"模拟器（{port}）" if sim else f"板子（{port}）"
            what_en = f"the simulator ({port})" if sim else f"the board ({port})"
            capt = ",".join(cap) or "none"
            via_zh = f"（请求来自 {via}）" if via else ""
            via_en = f" (request from {via})" if via else ""
            out_zh = "，输出：板子喇叭（音量先是 0，要手动调大）" if self.output == "board" else "，输出：Mac"
            out_en = (", output: board speaker (volume 0: raise it by hand)" if self.output == "board"
                      else ", output: Mac")
            self._bump(cause, f"连上{what}：固件 {info.get('fw')} {info.get('ver')}，能力 {capt}，板子喇叭音量 0"
                              f"{out_zh}{via_zh}",
                       f"connected to {what_en}: firmware {info.get('fw')} {info.get('ver')}, capabilities {capt}, "
                       f"board speaker volume 0{out_en}{via_en}")

    def board_disconnected(self, reason_zh, reason_en, cause):
        with self.lock:
            if not self.board["connected"] and self.board.get("reason") == reason_en:
                return
            self.board.update(connected=False, reason=reason_en, reason_zh=reason_zh, reason_en=reason_en,
                              session=False, host_present=None, busy=None)
            if self.output == "board":
                p = self._now_pos()
                self.output, self.player = "mac", None
                self.playing = False
                self._set_pos(p)
            if self.m1["state"] != "idle":
                self.m1["state"] = "idle"
            self._bump(cause, "板子断开：" + reason_zh, "board disconnected: " + reason_en)

    def note_board(self, **kw):
        """Readings from the board that do not need a log line (spk level, host presence, read-back, busy).
        Bumps rev (cause board) only when something the page shows changed."""
        with self.lock:
            changed = False
            for k, v in kw.items():
                if self.board.get(k) != v:
                    self.board[k] = v
                    changed = True
            if changed:
                self._bump("board", what_en="board readings: " + ", ".join(kw), log=False)

    def note_take(self, m1, transition=None, cause="board"):
        """The take as the board reports it (worker): m1 fields; transition (zh, en) adds a log line."""
        with self.lock:
            new = dict(self.m1, **m1)
            if new == self.m1 and not transition:
                return
            self.m1 = new
            if transition:
                self._bump(cause, transition[0], transition[1])
            else:
                self._bump(cause, what_en="take data", log=False)

    def note_player(self, status):
        with self.lock:
            self.player = status
            if self.output == "board" and status and status.get("position_s") is not None:
                self._set_pos(float(status["position_s"]))

    def report_now(self, position_s, playing, armed=None):
        """The page's position while output is "mac" (no rev bump: position is data). armed: the page's audio is
        unlocked (a browser plays sound only after a click); None = the page did not say."""
        with self.lock:
            if self.output != "mac":
                raise IntentError("output is not 'mac': the board stream owns the position")
            self.mac_report = {"position_s": round(float(position_s), 3), "playing": bool(playing),
                               "armed": None if armed is None else bool(armed),
                               "at": self.wall().strftime("%H:%M:%S"), "_t": self.clock()}
            self._set_pos(position_s)

    def recorded_ready(self, entry, info):
        """render_recorded finished: select the recorded source with piano_cello and play (cause server)."""
        with self.lock:
            self.recorded.update(exists=True, busy=False, stamp=info.get("stamp"), key=info.get("key"),
                                 bpm=info.get("bpm"), chords=info.get("chords") or [], note=info.get("note"),
                                 note_zh=info.get("note_zh") or info.get("note"), note_en=info.get("note"))
            self.source = RECORDED
            song = entry
            self.recipe, _ = fit_recipe(song, {"timebase": "orig", "vocal": "orig", "accompaniment": "piano_cello"})
            self.aligned_pos = None
            self.module = 2
            self._set_pos(0.0)
            self.playing = True
            self._bump("server", f"录的旋律做好了：{info.get('key') or '?'}，{len(self.recorded['chords'])} 个和弦，"
                                 "钢琴 + 大提琴，开始放",
                       f"the recorded melody is ready: {info.get('key') or '?'}, "
                       f"{len(self.recorded['chords'])} chords, piano and cello, playing")

    def recorded_failed(self, why_zh, why_en):
        with self.lock:
            self.recorded.update(busy=False, note=why_en, note_zh="没做成：" + why_zh, note_en=why_en)
            self._bump("server", "录的旋律没做成：" + why_zh, "the recorded melody failed: " + why_en)

    def set_weather(self, ok, text, text_zh=None):
        with self.lock:
            if (self.cat.get("weather_ok"), self.cat.get("weather_text")) != (ok, text):
                self.cat.update(weather_ok=ok, weather_text=text, weather_text_en=text,
                                weather_text_zh=text_zh or ("天气连不上（离线）" if not ok else text))
                self._bump("server", what_en="cat weather " + text, log=False)

    def cat_trial_done(self, what, result):
        with self.lock:
            self.cat["trial"] = dict(result, what=what)
            self._bump("server", what_en="cat trial result", log=False)

    # -------------------------------------------------------------------------------------------- views
    def board_output_why_both(self):
        """(zh, en) why output "board" is not available now, or ("", "")."""
        if not self.board["connected"]:
            return "板子没连上", "the board is not connected"
        if "spk" not in self.board["cap"]:
            return ("这个固件还不能从 Mac 往板子喇叭送声音（第一阶段固件）",
                    "this firmware has no speaker stream (no 'spk' in cap: stage 1)")
        if self.engine["engine"] != "ready":
            return "音频引擎用不了：" + self.engine["note"], "the audio engine is not available: " + self.engine["note"]
        return "", ""

    def board_output_why(self):
        if not self.board["connected"]:
            return "the board is not connected"
        if "spk" not in self.board["cap"]:
            return "this firmware has no speaker stream (no 'spk' in cap: stage 1)"
        if self.engine["engine"] != "ready":
            return "the audio engine is not available: " + self.engine["note"]
        return ""

    def outputs_available(self):
        out = ["mac"]
        if not self.board_output_why():
            out.insert(0, "board")
        return out

    def _recipe_text(self):
        r = self.recipe or {}
        return f"{r.get('timebase')} / {r.get('vocal')} / {r.get('accompaniment')}" + (" + rain" if r.get("rain") else "")

    def time_text_zh(self):
        t = self.wall()
        return f"{t.strftime('%H:%M')} {WEEKDAY_ZH[t.weekday()]}"

    def time_text(self):
        t = self.wall()
        return t.strftime("%H:%M %a")

    def _render_display(self):
        """The 4 OLED lines, breathe flag and colour for the current state. Caller holds the lock."""
        song = self.song()
        e = self.source_entry()
        title = _ascii((e or {}).get("title_ascii") or (e or {}).get("title") or "-")
        r = self.recipe or {}
        play = "PLAY" if self.playing else "PAUSE"
        out = "board spk" if self.output == "board" else "Mac"
        m = self.module
        breathe = False
        duo = self.duo["state"]
        if duo in DUO_ACTIVE or duo == "error":
            el = int(self.duo_elapsed())
            lv = self.duo.get("level")
            if duo in ("rec1", "rec2"):
                lines = [f"* REC {duo[-1]}   {el // 60}:{el % 60:02d}", "song 1: the tune" if duo == "rec1" else "song 2: the voice",
                         f"mic {lv} dB" if lv is not None else "mic --", "hold: stop"]
                if self.duo.get("solo"):
                    lines = [f"* REC   {el // 60}:{el % 60:02d}", "sing: harmony after", lines[2], "press: stop"]
                if self.duo.get("solo") and self.m1.get("live"):
                    lines = [f"M1 LIVE + REC {el // 60}:{el % 60:02d}", "sing: I add harmony", lines[2], "press: stop, redo"]
                col = (255, 0, 0, "steady")
            elif duo == "wait2":
                lines = [f"S1 OK ({self.duo.get('s1_s') or 0:.0f}s)", "", "HOLD FOR S2", ""]
                col, breathe = (255, 150, 0, "breathe"), True
            elif duo == "processing":
                lines = ["you + harmony" if self.duo.get("solo") else "S1 + S2 -> new", str(self.duo.get("stage") or ""), f"{el} s", ""]
                col, breathe = (160, 0, 255, "breathe"), True
            else:
                lines = ["FAILED", _ascii(self.duo.get("error") or "")[:21], "hold: start over", ""]
                col = (255, 0, 0, "breathe")
            lines = [_ascii(x) for x in lines]
            rgb = {"r": col[0], "g": col[1], "b": col[2], "mode": col[3], "capped": proto.rgb_capped(*col[:3])}
            if (lines, breathe, rgb) != (self.oled, self.breathe, self.rgb):
                self.oled, self.breathe, self.rgb = lines, breathe, rgb
                self.display_seq += 1
            return
        if m == 1:
            st = self.m1["state"]
            n = len(self.m1.get("notes") or [])
            l1 = {"recording": "M1 REC", "playing": "M1 PLAY"}.get(st, "M1 ready")
            l2 = {"recording": f"{n} notes heard", "playing": "take + harmony"}.get(
                st, "press once: live" if self.m1.get("mode") == "realtime" else "press once: record")
            if self.m1.get("mode") == "cloud" and st == "idle":
                l1, l2 = "M1 harmony after", "press once: record"
            if self.m1.get("mode") == "livecloud" and st == "idle":
                l1, l2 = "M1 live, then cloud", "press once: sing"
            l3 = (f"take: {self.m1.get('board_notes') or n} notes" if st == "idle" and self.m1["can_send"]
                  else ("press: stop" if st != "idle" else ""))
            lines = [l1, l2, l3, ""]
            if self.m1.get("live"):
                lines = ["M1 LIVE", "sing: I add harmony", f"key {PC_NAMES[int(self.m1.get('tonic', 0)) % 12]} major", "press: stop"]
        elif m == 2:
            steps = m2_steps(song, r.get("timebase")) if song else []
            cur = next((s for s in steps if s["id"] == r.get("accompaniment")), None)
            lines = ["M2 backing", title, cur["oled"] if cur else "-", f"{play} {out}"]
        elif m == 3:
            steps = m3_steps(song)
            if not steps:
                lines = ["M3 needs a song", "a take has 1 voice", "press 2x: backing", ""]
            else:
                cur = next((s for s in steps if (s["timebase"], s["vocal"]) == (r.get("timebase"), r.get("vocal"))),
                           None)
                lines = ["M3 voice", title, cur["oled"] if cur else f"{r.get('vocal')} {r.get('timebase')}",
                         f"{play} {out}"]
        else:
            breathe = True
            lines = ["CAT", self.time_text(), _ascii(self.cat.get("weather_text") or ""), "quiet"]
        lines = [_ascii(x) for x in lines]
        rr, g, b, mode = RGB.get(m, RGB[1])
        rgb = {"r": rr, "g": g, "b": b, "mode": mode, "capped": proto.rgb_capped(rr, g, b)}   # what the LED shows
        if (lines, breathe, rgb) != (self.oled, self.breathe, self.rgb):
            self.oled, self.breathe, self.rgb = lines, breathe, rgb
            self.display_seq += 1

    def refresh_display(self):
        """Re-render (the cat clock moves by itself); True if the lines changed (no rev bump)."""
        with self.lock:
            seq = self.display_seq
            self._render_display()
            return self.display_seq != seq

    def hint(self):
        """(zh, en, why) when something plays but cannot be heard, else None. Caller holds the lock."""
        if not self.playing:
            return None
        if self.output == "board":
            sp = self.board.get("spk") or {}
            if sp.get("muted") or self.m1["state"] == "recording":
                return ("板子正在录音，喇叭先静音（录完就有声音）",
                        "the board is recording: its speaker is muted until the take ends", "muted_recording")
            if self.spk_gain == 0:
                return ("在放，但板子喇叭的音量是 0：把“板子喇叭音量”调上去才听得见",
                        "playing, but the board speaker volume is 0: raise it to hear anything", "gain_zero")
            return None
        rep = self.mac_report
        age = (self.clock() - rep["_t"]) if rep else None
        if rep is None or age > 10.0 or rep.get("armed") is False:
            return ("在放，但没有页面在用 Mac 出声：在页面上点一下“开声音”，或者把输出换成板子喇叭",
                    "playing, but no page has its Mac audio switched on: click the page's sound button, or switch "
                    "the output to the board speaker", "mac_not_armed")
        return None

    def snapshot(self):
        with self.lock:
            self._ensure_source()
            song = self.song()
            r = self.recipe
            m2 = m2_steps(song, r["timebase"]) if song and r else []
            m3 = m3_steps(song) if song else []
            m2i = next((i for i, s in enumerate(m2) if s["id"] == (r or {}).get("accompaniment")), -1)
            m3i = next((i for i, s in enumerate(m3) if (s["timebase"], s["vocal"]) ==
                        ((r or {}).get("timebase"), (r or {}).get("vocal"))), -1)
            dur = recipe_duration(song, r) if song and r else None
            board = dict(self.board)
            board["spk_gain"] = self.spk_gain
            board["cap"] = list(board.get("cap") or [])
            srcs = [{"id": s["id"], "title": s["title"], "title_zh": s.get("title_zh") or s["title"],
                     "title_en": s.get("title_en") or s["title"], "kind": s["kind"],
                     **({"artist": s.get("artist"), "origin": s.get("origin")} if s["kind"] == "library" else {})}
                    for s in self.sources()]
            un = bool(song and r and recipe_unaligned(song, r))
            return {
                "rev": self.rev, "last_change": dict(self.last_change), "board": board,
                "module": self.module, "source": self.source, "sources": srcs,
                "recipe": dict(r) if r else None,
                "recipe_effect": {"vocal_muted": un or (r or {}).get("vocal") is None, "unaligned_loop": un},
                "steps": {"m2": m2, "m3": m3, "m2_index": m2i, "m3_index": m3i,
                          "m3_note_en": None if m3 or not song else "Module 3 works on bundle songs only",
                          "m3_note_zh": None if m3 or not song else "模块 3 只对包里的歌有用"},
                "playing": self.playing, "position_s": round(self._now_pos(), 3),
                "duration_s": round(dur, 3) if dur else None,
                "output": self.output, "outputs_available": self.outputs_available(),
                "output_board_why": self.board_output_why() or None,
                "output_board_why_zh": self.board_output_why_both()[0] or None,
                "output_board_why_en": self.board_output_why_both()[1] or None,
                "player": dict(self.player) if self.player else None,
                "mac_report": {k: v for k, v in self.mac_report.items() if not k.startswith("_")}
                if self.mac_report else None,
                "output_wanted": self.output_wanted,
                "hint": (lambda h: {"zh": h[0], "en": h[1], "why": h[2]} if h else None)(self.hint()),
                "m1": {k: (list(v) if isinstance(v, list) else v) for k, v in self.m1.items()},
                "recorded": dict(self.recorded),
                "cat": {"on": bool(self.cat["on"]), "time_text": self.time_text(),
                        "time_text_en": self.time_text(), "time_text_zh": self.time_text_zh(),
                        "weather_text": self.cat.get("weather_text"),
                        "weather_text_zh": self.cat.get("weather_text_zh"),
                        "weather_text_en": self.cat.get("weather_text_en"), "weather_ok": self.cat.get("weather_ok"),
                        "trial": self.cat.get("trial")},
                "oled": list(self.oled), "oled_breathe": self.breathe, "rgb": dict(self.rgb),
                "audio": dict(self.engine),
                "duo": dict(self.duo, elapsed_s=round(self.duo_elapsed(), 1)),
                "log": list(reversed(self.log)),
            }
