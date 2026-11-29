"""Mac-side codec of the Duet USB framed protocol, version 2.

Frame:  A5 5A | type u8 | seq u8 | len u16 LE | payload[len] | sum u8
        sum = (type + seq + len_lo + len_hi + sum(payload)) mod 256

This file mirrors firmware/libraries/DuetCore/src/duet_protocol.{h,cpp} and duet_notes.h byte for byte.
host/tests/test_host.py checks that by talking to the C++ core compiled for the Mac (board_sim).

Version 1 (duet_v0/docs/PLAN.md): audio, servo, LED, ping, status. Version 2 keeps those codes and lengths
and adds HELLO/INFO, CONFIG/CONFIG_ACK, NOTE_IN/NOTE_OUT, LOG and AUDIO_CTRL, and (2026-11-21)
AUDIO_QUERY/AUDIO_STATS, the device's audio counters, and (2026-11-22) the live chain of sketch duet_live:
LIVE_CTRL, SYNTH_NOTE (host->dev), LIVE_NOTE, LIVE_STATE, MIC_HOP (dev->host). Layouts: see LIVE_* below.
Take mode (duet_live 0.4.0): TAKE_CTRL, SIM_BUTTON (host->dev), TAKE_STATE (dev->host); extended additively in
firmware 0.5.0 (INFO take=2) with the playback settings transpose / tempo: TAKE_CTRL is 4 or 6 bytes, TAKE_STATE
16 or 18 (layouts at TK_* below). Both lengths are accepted in both directions.
Firmware 0.7.0 (VERIFY_CONTRACT.md, INFO cap=...): HOST_BEAT, OLED_TEXT, RGB, BOARD_QUERY (host->dev), GESTURE,
BOARD_STATE (dev->host). Layouts at OT_* / GESTURE_* / BOARD_STATE_* below, mirroring duet_protocol.h.
"""
from __future__ import annotations

import enum
import struct
import zlib
from dataclasses import dataclass
from typing import List, Optional, Sequence

SYNC = b"\xA5\x5A"
PROTO_VERSION = 2
HEADER_LEN = 6
MAX_TEXT = 240
CONFIG_HEADER_LEN = 8
MAX_POS = 1000
MAX_PAYLOAD = CONFIG_HEADER_LEN + MAX_POS
FRAME_SAMPLES = 240        # 10 ms at 24 kHz
FS = 24000


class T(enum.IntEnum):
    MIC_AUDIO = 0x01    # dev->host 240 x int16
    SPK_AUDIO = 0x02    # host->dev 240 x int16
    SERVO = 0x10        # host->dev angle u8, speed u8 (deg per 10 ms, 0 = immediate)
    LED = 0x11          # host->dev state u8 (0 off, 1 on, 2 blink)
    PING = 0x12         # host->dev u32 host us
    HELLO = 0x13        # host->dev empty; the device answers INFO
    CONFIG = 0x14       # host->dev plugin u8, tonic u8, M u8, flags u8, K u16, n_pos u16, pos[n_pos] u8
    NOTE_IN = 0x15      # host->dev i u16, midi u8, flags u8 (bit0: prev_dur valid), onset f32, prev_dur f32
    AUDIO_CTRL = 0x16   # host->dev flags u8 (bit0: send MIC_AUDIO, bit1: play SPK_AUDIO)
    AUDIO_QUERY = 0x17  # host->dev empty; the audio firmware answers AUDIO_STATS (same seq)
    STATUS = 0x20       # dev->host spk_buffer_frames u8, mic_overruns u16, spk_underruns u16
    DIAG = 0x21         # dev->host 8 x u16 (optional)
    PONG = 0x22         # dev->host u32 echoed host us, u32 device micros()
    INFO = 0x23         # dev->host ASCII "key=value;key=value"
    NOTE_OUT = 0x24     # dev->host i u16, midi i8 (-1 = silent), status u8, compute_us u32
    LOG = 0x25          # dev->host ASCII text
    CONFIG_ACK = 0x26   # dev->host status u8 (0 = ok), plugin u8, n_pos u16
    AUDIO_STATS = 0x27  # dev->host 48 bytes of audio counters (layout: AUDIO_STATS_FIELDS)
    LIVE_CTRL = 0x18    # host->dev flags u8 (LC_*), volume u8 (0..100), bpm u8 (0 = 120), reserved u8
    SYNTH_NOTE = 0x19   # host->dev midi u8, vel u8 (0 = off); no reply
    LIVE_NOTE = 0x28    # dev->host kind u8, midi u8, vel u8, flags u8, t_ms u32
    LIVE_STATE = 0x29   # dev->host 24 bytes (LIVE_STATE_FIELDS)
    MIC_HOP = 0x2A      # dev->host 256 x int16, one hop as the pitch tracker got it
    TAKE_CTRL = 0x1A    # host->dev cmd u8 (TK_CMD_*), flags u8 (TK_*), volume u8, bpm u8 [, transpose i8, tempo u8];
                        # answered by TAKE_STATE
    SIM_BUTTON = 0x1B   # host->sim pressed u8: the simulator's stand-in for the board's button (board ignores it)
    TAKE_STATE = 0x2B   # dev->host 18 bytes (16 before firmware 0.5.0) (TAKE_STATE_FIELDS)
    HOST_BEAT = 0x1C    # host->dev empty: a Mac manages the board (present while one arrives every < 3 s); no reply
    OLED_TEXT = 0x1D    # host->dev 87 bytes: flags u8, ttl_ds u16, 4 x 21 chars; answered by BOARD_STATE (same seq)
    RGB = 0x1E          # host->dev r, g, b, mode u8, ttl_ds u16; answered by BOARD_STATE (same seq)
    BOARD_QUERY = 0x1F  # host->dev empty; answered by BOARD_STATE (same seq)
    GESTURE = 0x2C      # dev->host 8 bytes: gesture, flags, clicks, take_state u8, t_ms u32 (own seq)
    BOARD_STATE = 0x2D  # dev->host 44 bytes + the screen's text (BOARD_STATE_FORMAT)
    SPK_CTRL = 0x30     # host->dev cmd u8 (SPKC_*), gain u8 (0..100, 0xFF = leave); answered by SPK_STATE (same seq)
    SPK_DATA = 0x31     # host->dev 2..512 bytes: mono int16 LE at spk_fs (INFO); seq +1 per frame
    SPK_STATE = 0x2E    # dev->host 52 bytes (SPK_STATE_FORMAT): every 50 ms while the stream is open, and the answer


# (min, max) payload length per type; mirrors duet::len_range().
LEN_RANGE = {
    T.MIC_AUDIO: (480, 480), T.SPK_AUDIO: (480, 480), T.SERVO: (2, 2), T.LED: (1, 1), T.PING: (4, 4),
    T.STATUS: (5, 5), T.DIAG: (16, 16), T.PONG: (8, 8),
    T.HELLO: (0, 0), T.CONFIG: (CONFIG_HEADER_LEN, CONFIG_HEADER_LEN + MAX_POS), T.NOTE_IN: (12, 12),
    T.AUDIO_CTRL: (1, 1), T.INFO: (1, MAX_TEXT), T.NOTE_OUT: (8, 8), T.LOG: (1, MAX_TEXT),
    T.CONFIG_ACK: (4, 4), T.AUDIO_QUERY: (0, 0), T.AUDIO_STATS: (48, 48),
    T.LIVE_CTRL: (4, 4), T.SYNTH_NOTE: (2, 2), T.LIVE_NOTE: (8, 8), T.LIVE_STATE: (24, 24), T.MIC_HOP: (512, 512),
    T.TAKE_CTRL: (4, 6), T.SIM_BUTTON: (1, 1), T.TAKE_STATE: (16, 18),
    T.HOST_BEAT: (0, 0), T.OLED_TEXT: (87, 87), T.RGB: (6, 6), T.BOARD_QUERY: (0, 0), T.GESTURE: (8, 8),
    T.BOARD_STATE: (44, 44 + 132),
    T.SPK_CTRL: (2, 2), T.SPK_DATA: (2, 512), T.SPK_STATE: (52, 52),
}
_RANGE_BY_CODE = {int(k): v for k, v in LEN_RANGE.items()}

ACK_OK, ACK_UNKNOWN_PLUGIN, ACK_BAD_CONFIG = 0, 1, 2
NOTE_OK, NOTE_NOT_CONFIGURED = 0, 1

# AUDIO_STATS (mirrors duet::AudioStats in duet_protocol.h). Counters are u32 since boot and wrap.
AUDIO_STATS_FORMAT = "<BBBBIIIIIIIIIHHI"
AUDIO_STATS_FIELDS = ("mode", "flags", "spk_level", "spk_state", "mic_sent", "mic_dropped", "spk_rx", "spk_played",
                      "spk_silent", "spk_underruns", "spk_dropped", "spk_seq_gaps", "spk_crc", "spk_peak",
                      "reserved", "dev_us")
AUDIO_MODE_NONE, AUDIO_MODE_I2S, AUDIO_MODE_STANDIN = 0, 1, 2
AUDIO_MODE_NAMES = {AUDIO_MODE_NONE: "none", AUDIO_MODE_I2S: "i2s", AUDIO_MODE_STANDIN: "standin"}
AS_MIC_ON, AS_SPK_ON, AS_RUNNING, AS_SPK_SUMS = 0x01, 0x02, 0x04, 0x08

# ---- live chain (mirrors duet_protocol.h, section "live chain")
LIVE_HOP_SAMPLES = 256          # one hop = 256 samples at 16 kHz = 16 ms
LIVE_HOP_MS = 16
LIVE_RATE = 16000
LIVE_STATE_EVERY = 6            # hops between two periodic LIVE_STATE frames (96 ms)
LC_LISTEN, LC_SING, LC_FAKE, LC_MONITOR = 0x01, 0x02, 0x04, 0x08
LN_HEARD_ON, LN_HEARD_OFF, LN_SUNG_ON, LN_SUNG_OFF = 1, 2, 3, 4
LN_KIND_NAMES = {1: "heard_on", 2: "heard_off", 3: "sung_on", 4: "sung_off"}
LN_FAKE, LN_FROM_HOST = 0x01, 0x02
LS_LISTEN, LS_SING, LS_FAKE, LS_MONITOR = 0x01, 0x02, 0x04, 0x08
LS_MIC_UP, LS_SPK_UP, LS_ERROR, LS_REPLY = 0x10, 0x20, 0x40, 0x80
LIVE_NOTE_FORMAT = "<BBBBI"
LIVE_NOTE_FIELDS = ("kind", "midi", "vel", "flags", "t_ms")
LN_TAKE = 0x08                  # LIVE_NOTE flag: the event belongs to a take (recording or playback)
# ---- take mode (mirrors duet_protocol.h, section "take mode")
TK_CMD_QUERY, TK_CMD_START, TK_CMD_STOP_PLAY, TK_CMD_PLAY, TK_CMD_STOP_PLAYBACK, TK_CMD_STOP = 0, 1, 2, 3, 4, 5
TK_CMD_SETTINGS = 6   # 0.7.0: playback volume / transpose / tempo only (the take, recording, playback untouched)
TK_FAKE, TK_MELODY, TK_HARMONY = 0x01, 0x02, 0x04
TF_BUTTON, TF_REPLY = 0x40, 0x80
TS_IDLE, TS_RECORDING, TS_PLAYING = 0, 1, 2
TS_NAMES = {0: "idle", 1: "recording", 2: "playing"}
TR_NONE, TR_OK, TR_NO_NOTES, TR_FULL, TR_REFUSED, TR_SPK_FAILED, TR_MIC_FAILED = 0, 1, 2, 3, 4, 5, 6
TR_KEPT = 7   # 0.7.0: an abortive recording (no note, < 700 ms): the previous take is still the current one
TR_NAMES = {0: "none", 1: "ok", 2: "no_notes", 3: "full", 4: "refused", 5: "speaker_failed", 6: "mic_failed",
            7: "kept"}
TAKE_KEEP_MS = 700
# TAKE_CTRL  host->dev, 4 or 6 bytes: cmd u8, flags u8, volume u8, bpm u8 [, transpose i8, tempo u8]. Bytes 4-5 are
#            new in firmware 0.5.0 (INFO take=2): the playback settings, taken by START and PLAY only (clamped on
#            the board to -12..+12 semitones and 50..200 %). 4 bytes = transpose 0, tempo 100. A firmware before
#            0.5.0 drops a 6-byte TAKE_CTRL (bad header), so take_ctrl() sends 4 bytes whenever the settings are 0/100.
# TAKE_STATE dev->host, 18 bytes = the 16 of 0.4.0 (TAKE_STATE_FORMAT_V1) + transpose i8, tempo u8 (the settings in
#            force). pos_ms and dur_ms are on the PLAYED timeline (recorded ms * 100 / tempo) except while recording.
TAKE_CTRL_LEN, TAKE_CTRL_LEN_V1 = 6, 4
TAKE_STATE_LEN, TAKE_STATE_LEN_V1 = 18, 16
TRANSPOSE_MIN, TRANSPOSE_MAX = -12, 12
TEMPO_MIN, TEMPO_MAX, TEMPO_DEFAULT = 50, 200, 100
TAKE_STATE_FORMAT = "<BBBBHHIIbB"
TAKE_STATE_FORMAT_V1 = "<BBBBHHII"
TAKE_STATE_FIELDS = ("state", "result", "flags", "volume", "notes", "raw_notes", "pos_ms", "dur_ms", "transpose",
                     "tempo")
# ---- the board joins in (firmware 0.7.0; mirrors duet_protocol.h "the board joins in" and duet_gesture.h)
# INFO cap=<letters>: b = GESTURE / HOST_BEAT, o = OLED_TEXT, r = RGB, s = the speaker stream (stage 2).
CAP_LETTERS = {"b": "btn", "o": "oled", "r": "rgb", "s": "spk"}
HOST_PRESENT_S = 3.0
OLED_LINES, OLED_LINE_CHARS = 4, 21
OLED_TEXT_LEN = 3 + OLED_LINES * OLED_LINE_CHARS          # 87
OT_BREATHE = 0x01
RGB_OFF, RGB_STEADY, RGB_BREATHE = 0, 1, 2
RGB_MODES = {"off": RGB_OFF, "steady": RGB_STEADY, "breathe": RGB_BREATHE}
RGB_MODE_NAMES = {v: k for k, v in RGB_MODES.items()}
RGB_CAP = 24                                              # the brightest value the board drives an LED channel with
RGB_SRC_NAMES = {0: "own", 1: "host", 2: "recording", 3: "error"}
OWN_MODE_NAMES = {0: "normal", 1: "cat", 2: "m3_needs_mac"}
G_SINGLE, G_DOUBLE, G_TRIPLE, G_LONG, G_MANY = 1, 2, 3, 4, 5
GESTURE_NAMES = {1: "single", 2: "double", 3: "triple", 4: "long", 5: "many"}
GF_IMMEDIATE, GF_HOST_PRESENT, GF_ACTED, GF_KEPT = 0x01, 0x02, 0x04, 0x08
BF_HOST_PRESENT, BF_SCREEN_HOST, BF_BREATHE, BF_OLED_HW = 0x01, 0x02, 0x04, 0x08
BF_BTN_PRESSED, BF_BTN_RAW, BF_BEAT_SEEN = 0x10, 0x20, 0x40
GESTURE_FORMAT = "<BBBBI"
BOARD_STATE_FIXED = 44
BOARD_STATE_FORMAT = "<BBBBB3s3sBIIIIIIHBBI"              # the 44 fixed bytes; the screen's text follows
TTL_DS_MAX = 0xFFFF
# ---- the speaker stream (firmware 0.7.0 stage 2; mirrors duet_protocol.h "the speaker stream" and duet_stream.h)
SPKC_QUERY, SPKC_START, SPKC_STOP, SPKC_FLUSH, SPKC_GAIN = 0, 1, 2, 3, 4
SPKC_BY_NAME = {"query": SPKC_QUERY, "start": SPKC_START, "stop": SPKC_STOP, "flush": SPKC_FLUSH, "gain": SPKC_GAIN}
SS_OPEN, SS_MUTED, SS_PRIMED, SS_OUT, SS_ORPHANED, SS_REPLY = 0x01, 0x02, 0x04, 0x08, 0x10, 0x80
SPK_FRAME_SAMPLES = 256
SPK_STATE_FORMAT = "<BBHIIIIIIHHIIHHHHI"
SPK_STATE_FIELDS = ("flags", "gain", "level_ms_floor", "level", "rx_samples", "played", "underruns", "overflow", "crc",
                    "peak", "ring_ms", "fs", "rx_frames", "seq_gaps", "refused", "rx_pending", "out_short", "dev_ms")

LIVE_STATE_FORMAT = "<BBbbfBbbBIHHI"
LIVE_STATE_FIELDS = ("flags", "volume", "heard", "sung", "freq", "conf", "level", "cents", "reserved", "hops",
                     "heard_n", "sung_n", "spk_blocks")


def checksum(type_: int, seq: int, payload: bytes) -> int:
    n = len(payload)
    return (type_ + seq + (n & 0xFF) + (n >> 8) + sum(payload)) & 0xFF


def encode(type_: int, seq: int, payload: bytes = b"") -> bytes:
    payload = bytes(payload)
    rng = _RANGE_BY_CODE.get(int(type_) & 0xFF)
    if rng is None or not rng[0] <= len(payload) <= rng[1]:
        raise ValueError(f"type 0x{int(type_):02X}: payload of {len(payload)} bytes is not allowed")
    return (SYNC + struct.pack("<BBH", type_ & 0xFF, seq & 0xFF, len(payload)) + payload
            + bytes([checksum(type_ & 0xFF, seq & 0xFF, payload)]))


@dataclass(frozen=True)
class Frame:
    type: int
    seq: int
    payload: bytes

    @property
    def name(self) -> str:
        try:
            return T(self.type).name
        except ValueError:
            return f"0x{self.type:02X}"


@dataclass
class ParserStats:
    frames_ok: int = 0
    bad_checksum: int = 0
    bad_header: int = 0
    bytes_skipped: int = 0
    stale_drops: int = 0


class Parser:
    """Streaming decoder with resynchronisation, the same policy as the C++ parser: find A5 5A; reject an
    unknown type or a length outside the type's range; verify the checksum; on any failure discard ONE byte
    and rescan. Feed arbitrary chunks."""

    def __init__(self):
        self.buf = bytearray()
        self.stats = ParserStats()

    def reset(self) -> None:
        self.buf.clear()

    @property
    def pending(self) -> int:
        return len(self.buf)

    def drop_stale(self) -> List[Frame]:
        """Give up on the first pending byte (a header that promised bytes which never came) and rescan."""
        if not self.buf:
            return []
        del self.buf[:1]
        self.stats.bytes_skipped += 1
        self.stats.stale_drops += 1
        return self.feed(b"")

    def feed(self, data: bytes) -> List[Frame]:
        self.buf += data
        out: List[Frame] = []
        buf = self.buf
        pos = 0
        n = len(buf)
        st = self.stats
        while True:
            i = buf.find(SYNC, pos)
            if i < 0:
                # keep a trailing A5 (it could be the first half of a sync)
                keep = 1 if n > pos and buf[-1] == 0xA5 else 0
                st.bytes_skipped += (n - pos) - keep
                pos = n - keep
                break
            st.bytes_skipped += i - pos
            pos = i
            if pos + HEADER_LEN > n:
                break
            type_, seq, ln = buf[pos + 2], buf[pos + 3], buf[pos + 4] | (buf[pos + 5] << 8)
            rng = _RANGE_BY_CODE.get(type_)
            if rng is None or not rng[0] <= ln <= rng[1]:
                st.bad_header += 1
                st.bytes_skipped += 1
                pos += 1
                continue
            flen = HEADER_LEN + ln + 1
            if pos + flen > n:
                break
            payload = bytes(buf[pos + HEADER_LEN: pos + HEADER_LEN + ln])
            if checksum(type_, seq, payload) != buf[pos + HEADER_LEN + ln]:
                st.bad_checksum += 1
                st.bytes_skipped += 1
                pos += 1
                continue
            st.frames_ok += 1
            out.append(Frame(type_, seq, payload))
            pos += flen
        del buf[:pos]
        return out


# ------------------------------------------------------------------ builders (host -> device)

def ping(seq: int, host_us: int) -> bytes:
    return encode(T.PING, seq, struct.pack("<I", host_us & 0xFFFFFFFF))


def hello(seq: int) -> bytes:
    return encode(T.HELLO, seq)


def led(seq: int, state: int) -> bytes:
    return encode(T.LED, seq, bytes([int(state) & 0xFF]))


def servo(seq: int, angle_deg: int, speed_deg_per_10ms: int = 0) -> bytes:
    return encode(T.SERVO, seq, bytes([max(0, min(180, int(angle_deg))), max(0, min(255, int(speed_deg_per_10ms)))]))


def audio_ctrl(seq: int, mic: bool, spk: bool) -> bytes:
    return encode(T.AUDIO_CTRL, seq, bytes([(1 if mic else 0) | (2 if spk else 0)]))


def config(seq: int, plugin: int, tonic: int, M: int, K: int = 0, pos: Sequence[int] = ()) -> bytes:
    """pos longer than MAX_POS is cut: the device cannot hold more (and says how many it took in the ACK)."""
    pos = bytes(int(p) & 0xFF for p in pos[:MAX_POS])
    head = struct.pack("<BBBBHH", plugin & 0xFF, int(tonic) % 256, M & 0xFF, 0, K & 0xFFFF, len(pos))
    return encode(T.CONFIG, seq, head + pos)


def note_in(seq: int, i: int, midi: int, onset: float, prev_dur: Optional[float]) -> bytes:
    flags = 0 if prev_dur is None else 1
    return encode(T.NOTE_IN, seq, struct.pack("<HBBff", i & 0xFFFF, midi & 0xFF, flags, float(onset),
                                              0.0 if prev_dur is None else float(prev_dur)))


def spk_audio(seq: int, pcm_bytes: bytes) -> bytes:
    """pcm_bytes: 240 samples, int16 little-endian (480 bytes)."""
    return encode(T.SPK_AUDIO, seq, pcm_bytes)


def audio_query(seq: int) -> bytes:
    return encode(T.AUDIO_QUERY, seq)


def live_ctrl(seq: int, listen: bool, sing: bool, fake: bool, monitor: bool, volume: int = 100,
              bpm: int = 120, guard: int = 0) -> bytes:
    """guard (byte 3, was reserved): 0 = off; N = notes quieter than -N dB are not reported (live guard)."""
    flags = (LC_LISTEN if listen else 0) | (LC_SING if sing else 0) | (LC_FAKE if fake else 0) | \
        (LC_MONITOR if monitor else 0)
    return encode(T.LIVE_CTRL, seq, bytes([flags, max(0, min(255, int(volume))), max(0, min(255, int(bpm))), max(0, min(100, int(guard)))]))


def take_ctrl(seq: int, cmd: int, fake: bool = False, melody: bool = True, harmony: bool = True, volume: int = 30,
              bpm: int = 120, transpose: int = 0, tempo: int = TEMPO_DEFAULT, ext: Optional[bool] = None) -> bytes:
    """ext None: the 6-byte payload only when transpose / tempo are not 0 / 100 (so a firmware before 0.5.0 still
    understands every default call); True / False force the 6- / 4-byte payload. transpose and tempo are clamped to
    -12..+12 and 50..200 here as on the board."""
    flags = (TK_FAKE if fake else 0) | (TK_MELODY if melody else 0) | (TK_HARMONY if harmony else 0)
    tr, tp = clamp_transpose(transpose), clamp_tempo(tempo)
    p = bytes([int(cmd) & 0xFF, flags, max(0, min(255, int(volume))), max(0, min(255, int(bpm)))])
    if ext is None:
        ext = (tr, tp) != (0, TEMPO_DEFAULT)
    if ext:
        p += struct.pack("<bB", tr, tp)
    return encode(T.TAKE_CTRL, seq, p)


def clamp_transpose(t) -> int:
    return max(TRANSPOSE_MIN, min(TRANSPOSE_MAX, int(t)))


def clamp_tempo(t) -> int:
    return max(TEMPO_MIN, min(TEMPO_MAX, int(t)))


def sim_button(seq: int, pressed: bool) -> bytes:
    """The simulator's button (board_sim --live only; a board ignores this frame)."""
    return encode(T.SIM_BUTTON, seq, bytes([1 if pressed else 0]))


def decode_take_state(p: bytes) -> dict:
    """TAKE_STATE payload (18 bytes, or the 16 of a firmware before 0.5.0: transpose 0, tempo 100) -> the
    TAKE_STATE_FIELDS plus state_name, result_name and the flag bits fake, melody, harmony, button, reply."""
    if len(p) == TAKE_STATE_LEN_V1:
        d = dict(zip(TAKE_STATE_FIELDS, struct.unpack(TAKE_STATE_FORMAT_V1, p) + (0, TEMPO_DEFAULT)))
    else:
        d = dict(zip(TAKE_STATE_FIELDS, struct.unpack(TAKE_STATE_FORMAT, p)))
    d["state_name"] = TS_NAMES.get(d["state"], str(d["state"]))
    d["result_name"] = TR_NAMES.get(d["result"], str(d["result"]))
    f = d["flags"]
    for name, bit in (("fake", TK_FAKE), ("melody", TK_MELODY), ("harmony", TK_HARMONY), ("button", TF_BUTTON),
                      ("reply", TF_REPLY)):
        d[name] = bool(f & bit)
    return d


def caps(info: dict) -> set:
    """INFO cap=<letters> -> {"btn", "oled", "rgb", "spk"} (unknown letters are kept as themselves); a firmware
    without cap= (0.6.1 and before, the old simulators) -> an empty set."""
    raw = info.get("cap", "")
    if not isinstance(raw, str):
        return set(raw)
    return {CAP_LETTERS.get(ch, ch) for ch in raw}


def oled_cut(lines) -> List[str]:
    """What the board will show for these lines: exactly 4 lines (missing ones empty, extra ones dropped), every
    character outside printable ASCII (0x20..0x7E, also non-ASCII letters) replaced by '?', each cut to 21."""
    out = []
    for ln in list(lines)[:OLED_LINES]:
        t = "".join(c if 0x20 <= ord(c) <= 0x7E else "?" for c in str(ln))
        out.append(t[:OLED_LINE_CHARS])
    return out + [""] * (OLED_LINES - len(out))


def screen_crc(lines) -> int:
    """CRC-32 (zlib) of the screen text "\n".join(lines), as BOARD_STATE reports it (screen_crc, drawn_crc)."""
    return zlib.crc32("\n".join(lines).encode("ascii", "replace")) & 0xFFFFFFFF


def ttl_ds(ttl_s: float) -> int:
    """Seconds -> the wire's time-to-live in 0.1 s (0 = hand back now; a positive time never rounds to 0)."""
    if ttl_s is None or ttl_s <= 0:
        return 0
    return max(1, min(TTL_DS_MAX, int(round(float(ttl_s) * 10))))


def host_beat(seq: int) -> bytes:
    return encode(T.HOST_BEAT, seq)


def oled_text(seq: int, lines, breathe: bool = False, ttl_s: float = 5.0) -> bytes:
    p = struct.pack("<BH", OT_BREATHE if breathe else 0, ttl_ds(ttl_s))
    for ln in oled_cut(lines):
        p += ln.encode("ascii").ljust(OLED_LINE_CHARS, b"\0")
    return encode(T.OLED_TEXT, seq, p)


def rgb(seq: int, r: int, g: int, b: int, mode="steady", ttl_s: float = 5.0) -> bytes:
    m = RGB_MODES[mode] if isinstance(mode, str) else int(mode)
    c = [max(0, min(255, int(v))) for v in (r, g, b)]
    return encode(T.RGB, seq, struct.pack("<BBBBH", c[0], c[1], c[2], m & 0xFF, ttl_ds(ttl_s)))


def rgb_capped(r: int, g: int, b: int) -> List[int]:
    """The colour the board drives for the Mac's (r, g, b): each channel * RGB_CAP / 255, rounded."""
    return [(max(0, min(255, int(v))) * RGB_CAP + 127) // 255 for v in (r, g, b)]


def board_query(seq: int) -> bytes:
    return encode(T.BOARD_QUERY, seq)


def decode_gesture(p: bytes) -> dict:
    """GESTURE payload -> the button event of VERIFY_CONTRACT.md section 3 (without seq / rx_time)."""
    g, f, clicks, ts, t_ms = struct.unpack(GESTURE_FORMAT, p)
    return {"kind": "button", "event": "button", "gesture": GESTURE_NAMES.get(g, str(g)),
            "immediate": bool(f & GF_IMMEDIATE), "host_present": bool(f & GF_HOST_PRESENT), "acted": bool(f & GF_ACTED),
            "kept": bool(f & GF_KEPT), "t_ms": t_ms, "clicks": clicks, "take_state": ts, "take_state_name": TS_NAMES.get(ts, str(ts))}


def spk_ctrl(seq: int, cmd, gain=None) -> bytes:
    c = SPKC_BY_NAME[cmd] if isinstance(cmd, str) else int(cmd)
    g = 0xFF if gain is None else max(0, min(100, int(gain)))
    return encode(T.SPK_CTRL, seq, bytes([c & 0xFF, g]))


def spk_frames(seq0: int, samples) -> List[bytes]:
    """int16 mono samples (any length) -> SPK_DATA frames of up to 256 samples, seq from seq0 (mod 256)."""
    import numpy as np
    x = np.asarray(samples)
    if x.dtype != np.int16:
        x = np.clip(np.round(x), -32768, 32767).astype(np.int16)
    raw = x.astype("<i2").tobytes()
    out, k, seq = [], 0, seq0
    step = 2 * SPK_FRAME_SAMPLES
    while k < len(raw):
        out.append(encode(T.SPK_DATA, seq & 0xFF, raw[k:k + step]))
        k += step
        seq += 1
    return out


def decode_spk_state(p: bytes) -> dict:
    """SPK_STATE payload -> the spk event of VERIFY_CONTRACT.md section 3 (kind "spk": level_ms float, played,
    underruns, muted, gain, open) plus every counter of the frame (without seq / rx_time)."""
    d = dict(zip(SPK_STATE_FIELDS, struct.unpack(SPK_STATE_FORMAT, p)))
    f, fs = d["flags"], d["fs"] or 22050
    d.update(kind="spk", event="spk", open=bool(f & SS_OPEN), muted=bool(f & SS_MUTED), primed=bool(f & SS_PRIMED),
             out=bool(f & SS_OUT), orphaned=bool(f & SS_ORPHANED), reply=bool(f & SS_REPLY),
             level_ms=d["level"] * 1000.0 / fs, rx_pending_ms=d["rx_pending"] / 2 * 1000.0 / fs)
    return d


def decode_board_state(p: bytes) -> dict:
    """BOARD_STATE payload -> the dict of link.board_state() (without seq / rtt_us)."""
    (flags, own, ts, src, mode, target, shown, last_g, crc, drawn_crc, drawn_n, scr_ttl, rgb_ttl, beat_age, gestures,
     n_lines, _res, uptime) = struct.unpack(BOARD_STATE_FORMAT, p[:BOARD_STATE_FIXED])
    text = p[BOARD_STATE_FIXED:].decode("ascii", "replace")
    oled_hw = bool(flags & BF_OLED_HW)
    return {
        "host_present": bool(flags & BF_HOST_PRESENT),
        "beat_age_ms": None if beat_age == 0xFFFFFFFF else beat_age,
        "screen_source": "host" if flags & BF_SCREEN_HOST else "own",
        "screen_lines": text.split("\n") if n_lines else [],
        "screen_crc": crc,
        "screen_breathe": bool(flags & BF_BREATHE),
        "screen_ttl_ms": scr_ttl,
        "own_mode": OWN_MODE_NAMES.get(own, str(own)),
        "oled_hw": oled_hw,
        "drawn_crc": drawn_crc if oled_hw else None,
        "drawn_count": drawn_n,
        "rgb_source": RGB_SRC_NAMES.get(src, str(src)),
        "rgb_mode": RGB_MODE_NAMES.get(mode, str(mode)),
        "rgb_target": list(target),
        "rgb_shown": list(shown),
        "rgb_ttl_ms": rgb_ttl,
        "take_state": ts,
        "take_state_name": TS_NAMES.get(ts, str(ts)),
        "button_pressed": bool(flags & BF_BTN_PRESSED),
        "button_raw": bool(flags & BF_BTN_RAW),
        "gestures": gestures,
        "last_gesture": GESTURE_NAMES.get(last_g) if last_g else None,
        "uptime_ms": uptime,
        "text_crc_ok": (zlib.crc32(p[BOARD_STATE_FIXED:]) & 0xFFFFFFFF) == crc,
    }


def synth_note(seq: int, midi: int, vel: int) -> bytes:
    return encode(T.SYNTH_NOTE, seq, bytes([int(midi) & 0x7F, max(0, min(127, int(vel)))]))


def decode_live_note(p: bytes) -> dict:
    """LIVE_NOTE payload -> {kind, kind_name, midi, vel, flags, fake, from_host, take, t_ms}."""
    d = dict(zip(LIVE_NOTE_FIELDS, struct.unpack(LIVE_NOTE_FORMAT, p)))
    d["kind_name"] = LN_KIND_NAMES.get(d["kind"], str(d["kind"]))
    d["fake"], d["from_host"] = bool(d["flags"] & LN_FAKE), bool(d["flags"] & LN_FROM_HOST)
    d["take"] = bool(d["flags"] & LN_TAKE)
    return d


def decode_live_state(p: bytes) -> dict:
    """LIVE_STATE payload -> the LIVE_STATE_FIELDS (minus reserved) plus the flag bits as booleans:
    listen, sing, fake, monitor, mic_up, spk_up, error, reply."""
    d = dict(zip(LIVE_STATE_FIELDS, struct.unpack(LIVE_STATE_FORMAT, p)))
    d.pop("reserved")
    f = d["flags"]
    for name, bit in (("listen", LS_LISTEN), ("sing", LS_SING), ("fake", LS_FAKE), ("monitor", LS_MONITOR),
                      ("mic_up", LS_MIC_UP), ("spk_up", LS_SPK_UP), ("error", LS_ERROR), ("reply", LS_REPLY)):
        d[name] = bool(f & bit)
    return d


def decode_mic_hop(p: bytes) -> tuple:
    """MIC_HOP payload -> 256 int16 samples."""
    return struct.unpack(f"<{LIVE_HOP_SAMPLES}h", p)


def decode_audio_stats(p: bytes) -> dict:
    d = dict(zip(AUDIO_STATS_FIELDS, struct.unpack(AUDIO_STATS_FORMAT, p)))
    d.pop("reserved")
    f = d["flags"]
    d["mode_name"] = AUDIO_MODE_NAMES.get(d["mode"], str(d["mode"]))
    d["mic_on"], d["spk_on"] = bool(f & AS_MIC_ON), bool(f & AS_SPK_ON)
    d["running"], d["spk_sums"] = bool(f & AS_RUNNING), bool(f & AS_SPK_SUMS)
    return d


# ------------------------------------------------------------------ decoding (device -> host)

def decode_payload(fr: Frame):
    t = fr.type
    p = fr.payload
    if t == T.PONG:
        h, d = struct.unpack("<II", p)
        return {"host_us": h, "dev_us": d}
    if t == T.INFO:
        text = p.decode("ascii", "replace")
        out = {}
        for part in text.split(";"):
            k, _, v = part.partition("=")
            if k:
                out[k] = v
        return out
    if t == T.LOG:
        return p.decode("ascii", "replace")
    if t == T.NOTE_OUT:
        i, midi, status, us = struct.unpack("<HbBI", p)
        return {"i": i, "midi": midi, "status": status, "compute_us": us}
    if t == T.CONFIG_ACK:
        status, plugin, n_pos = struct.unpack("<BBH", p)
        return {"status": status, "plugin": plugin, "n_pos": n_pos}
    if t == T.STATUS:
        b, mo, su = struct.unpack("<BHH", p)
        return {"spk_buffer_frames": b, "mic_overruns": mo, "spk_underruns": su}
    if t == T.DIAG:
        keys = ("bad_checksum", "bad_header", "spk_overflows", "spk_seq_gaps", "spk_trims",
                "mic_dma_overflows", "mic_queue_usb_drops", "audio_init_err")
        return dict(zip(keys, struct.unpack("<8H", p)))
    if t == T.AUDIO_STATS:
        return decode_audio_stats(p)
    if t == T.LIVE_NOTE:
        return decode_live_note(p)
    if t == T.LIVE_STATE:
        return decode_live_state(p)
    if t == T.TAKE_STATE:
        return decode_take_state(p)
    if t == T.MIC_HOP:
        return decode_mic_hop(p)
    if t == T.GESTURE:
        return decode_gesture(p)
    if t == T.BOARD_STATE:
        return decode_board_state(p)
    if t == T.SPK_STATE:
        return decode_spk_state(p)
    return p


def f32(x: float) -> float:
    """The value the device sees after x has crossed the wire as a 32-bit float."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]
