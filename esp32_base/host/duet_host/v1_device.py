"""Duet 1.0 device preview: a Frame (V1_CONTRACT.md 3.6) -> what the board would get.

    frame_to_packets(frame, seq=0, speed=0) -> [bytes]     protocol v2 frames for the board (SERVO only)
    oled_lines(frame) -> [str] * 4                         the 128 x 64 OLED text, ASCII, <= 21 chars per line
    device_status() -> dict                                what the board can actually do with these (for the page)

What is true tonight (checked by reading the sources, not assumed):
- SERVO exists in the host protocol: `proto.T.SERVO = 0x10`, payload angle u8 + speed u8, `proto.servo(seq, angle,
  speed)` encodes it. So frame_to_packets can build real bytes.
- The firmware the board runs (`firmware/duet_live/duet_live.ino`) IGNORES it: its `on_other_frame` lists
  "MIC_AUDIO, SPK_AUDIO, SERVO, AUDIO_CTRL, AUDIO_QUERY, SIM_BUTTON: not part of this sketch, ignored." No servo is
  driven by that sketch.
- OLED: protocol v2 has NO host -> device text/screen message (no such type in `proto.T`), so there is nothing to
  encode; `oled_lines` is a preview only. The firmware does drive a 128 x 64 SSD1306 (since 0.6.0), but only with its
  own status screen; it cannot show host text.
So the board would not react to any of this. The page shows these as a preview and says so (device_status()).
"""
from __future__ import annotations

from . import proto

OLED_LINES = 4
OLED_CHARS = 21           # 128 px / 6 px per character at text size 1
SERVO_MIN, SERVO_MAX = 70, 110


def _ascii(s):
    s = str(s).replace("°", "o")
    return "".join(ch if 32 <= ord(ch) < 127 else "" for ch in s)


def oled_lines(frame):
    """Exactly 4 ASCII lines, each <= 21 characters (missing lines are empty)."""
    lines = list((frame or {}).get("oled") or [])[:OLED_LINES]
    lines = [_ascii(x)[:OLED_CHARS] for x in lines]
    return lines + [""] * (OLED_LINES - len(lines))


def servo_angle(frame):
    try:
        a = int(round(float((frame or {}).get("servo_deg", 90))))
    except (TypeError, ValueError):
        a = 90
    return max(SERVO_MIN, min(SERVO_MAX, a))


def frame_to_packets(frame, seq=0, speed=0):
    """Protocol v2 bytes for one Frame: one SERVO packet (angle, speed in deg per 10 ms, 0 = immediate).
    No OLED packet: protocol v2 has no message for host text (see module docstring)."""
    return [proto.servo(int(seq) & 0xFFFF, servo_angle(frame), int(speed))]


def device_status():
    return {
        "servo": {"protocol": True, "firmware": False},
        "oled": {"protocol": False, "firmware": False},
        "note_zh": "预览。板子固件还不认这两条指令，要先改固件。",
        "note_en": "Preview. The board firmware does not handle these two messages yet; it needs a firmware change.",
        "detail_en": "SERVO (0x10) exists in protocol v2 but duet_live ignores it; protocol v2 has no OLED text "
                     "message (the firmware's OLED shows only its own status screen).",
    }
