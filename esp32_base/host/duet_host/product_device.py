"""Device frame: what the desk box WOULD show for the product page (PRODUCT_CONTRACT.md section 5).

    frame(song, recipe, now, weather, state) -> {oled:[4 lines], rgb:[r,g,b], rgb_mode, firmware:{...}, state}

OLED: 128x64, 4 ASCII lines of at most 21 characters:
    1  song title_ascii
    2  the recipe in short ASCII, e.g. "duet_lead/nodrums N" (vocal / accompaniment, N = night timebase, +r = rain)
    3  time and weather word, e.g. "17:15 overcast 9C"
    4  state: "idle", "chime", "+1 note 7/12", "start 0.86x", "low 0.94x", "echo 2026-11-28"
RGB: warm and dim, one colour per state; "breathe" while a momentum mode runs, "steady" otherwise.

This module opens no serial port and sends nothing. The board firmware accepts NONE of this today. Firmware
messages still missing (to be added to the v2 protocol in `firmware/` and `host/duet_host/proto.py`):
    1. OLED_TEXT  host -> device: line index 0..3 + up to 21 ASCII bytes (the v2 protocol has no host->device text
       frame; the existing OLED shows the firmware's own status only).
    2. RGB_SET    host -> device: r, g, b (0..255) + mode (steady / breathe / off) + period_ms.
    3. SPK_AUDIO  host -> device: streamed PCM (or a clip id + start) for the board's speaker; today the board's
       speaker plays only its own synthesizer notes, not bundle audio.
    4. BUTTON_EVT device -> host: short / long press of the physical button (today the page's button is simulated).
"""
from __future__ import annotations

FIRMWARE_MISSING = [
    {"id": "OLED_TEXT", "dir": "host->device", "what_en": "4 lines x 21 ASCII characters on the OLED",
     "what_zh": "在 OLED 上显示 4 行、每行 21 个字符的文字"},
    {"id": "RGB_SET", "dir": "host->device", "what_en": "RGB colour + steady/breathe/off",
     "what_zh": "设置 RGB 灯颜色和常亮 / 呼吸 / 关"},
    {"id": "SPK_AUDIO", "dir": "host->device", "what_en": "bundle audio on the board's speaker",
     "what_zh": "让板子的喇叭播放包里的音频"},
    {"id": "BUTTON_EVT", "dir": "device->host", "what_en": "physical button presses reported to the Mac",
     "what_zh": "把实体按钮的按下告诉 Mac"},
]

RGB = {"idle": ([48, 30, 14], "steady"), "chime": ([110, 72, 24], "steady"), "note": ([96, 60, 20], "steady"),
       "start": ([120, 64, 16], "breathe"), "low": ([60, 28, 34], "breathe"), "echo": ([84, 52, 40], "steady"),
       "playing": ([80, 50, 20], "steady"), "settle": ([110, 72, 24], "steady"), "bloom": ([128, 80, 28], "steady")}


def ascii21(s):
    s = "".join(c if 32 <= ord(c) < 127 else "?" for c in str(s or ""))
    return s[:21]


def recipe_short(recipe):
    if not recipe:
        return "-"
    s = f"{recipe.get('vocal') or '-'}/{recipe.get('accompaniment') or '-'}"
    tags = ""
    if recipe.get("timebase") and recipe.get("timebase") != "orig":
        tags += " N" if recipe["timebase"] == "night" else " " + str(recipe["timebase"])[:4]
    if recipe.get("rain"):
        tags += " +r"
    if len(s) + len(tags) > 21:
        s = s[:21 - len(tags)]
    return ascii21(s + tags)


def firmware_block():
    return {"oled_text": False, "rgb": False, "spk_audio": False, "button": False,
            "note_zh": "板子的固件目前不接收这些：OLED 文字、RGB 颜色、喇叭音频都还没有对应的消息。这里只是“板子会显示什么”的预览。",
            "note_en": "The board firmware accepts none of this yet: there is no message for OLED text, RGB colour "
                       "or speaker audio. This is only a preview of what the box would show.",
            "missing_messages": FIRMWARE_MISSING, "serial_port_opened": False}


def frame(song, recipe, now, weather_word, temp_c, state):
    """state: {"kind": idle|playing|chime|note|settle|bloom|start|low|echo, "rate", "count", "threshold", "date",
    "detail"}. "detail" (from the page's report) is appended to the state word, cut to fit 21 ASCII characters."""
    kind = state.get("kind", "idle")
    detail = ascii21(state.get("detail") or "").strip()
    if kind in ("start", "low"):
        l4 = f"{kind} {float(state.get('rate') or 0):.2f}x"
    elif kind == "note":
        l4 = f"+1 note {state.get('count')}/{state.get('threshold')}" if state.get("count") is not None \
            else ("+1 note " + detail).strip()
    elif kind == "echo":
        l4 = f"echo {state.get('date') or detail}".strip()
    elif kind in ("chime", "playing", "settle", "bloom"):
        l4 = (kind + " " + detail).strip()
    else:
        kind, l4 = "idle", "idle"
    l3 = f"{now.strftime('%H:%M')} {weather_word}"
    if temp_c is not None:
        l3 += f" {round(float(temp_c)):d}C"
    rgb, mode = RGB[kind]
    title = (song or {}).get("title_ascii") or (song or {}).get("id") or "no song"
    return {"oled": [ascii21(title), recipe_short(recipe), ascii21(l3), ascii21(l4)], "rgb": list(rgb),
            "rgb_mode": mode, "state": kind, "firmware": firmware_block()}
