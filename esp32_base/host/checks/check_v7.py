"""Check 7, firmware 0.7.0 (VERIFY_CONTRACT.md sections 2 and 3): does the board report its capabilities, notice the
Mac's presence, show the Mac's text and colour and say so when asked, and (simulator) turn button presses into the
gestures of section 2.2? Silent by construction: no part of it turns the speaker on (stage 2's stream part plays
at gain 0 only).

    .venv/bin/python host/checks/check_v7.py --target sim-live     (the Mac simulator; also runs the gestures)
    .venv/bin/python host/checks/check_v7.py --target auto         (the board, found by USB id)

What it checks, in order:
  a. INFO: ver 0.7.0..., cap has btn / oled / rgb; spk_fs is there exactly when cap has spk. A firmware without
     cap= (0.6.1, the old simulators) -> "skipped", exit 0.
  b. The button is quiet (board: nobody touches it): raw level released, the gesture counter does not move in 2 s.
  c. Presence: no HOST_BEAT for 3.2 s -> host_present false; one beat -> true (beat age < 0.5 s); 3.3 s without
     -> false again.
  d. OLED text: 4 lines (one non-ASCII, one too long) for 1.5 s: the answer has the same seq, says source host and
     shows exactly proto.oled_cut(lines), its CRC = proto.screen_crc of them; with a screen (oled_hw) the screen
     task's drawn_crc reaches the same CRC; breathe flag; after the time-to-live the board's own screen is back
     (its own CRC again); ttl 0 hands back at once.
  e. RGB: steady (255, 128, 0) -> target (in the answer at once) and shown (written to the LED on the board's next
     10 ms loop pass, so it is polled) = proto.rgb_capped, source host; breathe -> shown varies inside
     15 %..100 % of the capped colour; off -> dark; the time-to-live ends -> source own. (The LED does change on the
     board: that is visible, not audible.)
  f. Gestures (simulator only, its own board_sim --live --mic-melody): no Mac: single records, the next press
     stops at once and plays the take back with harmony (every playback event = the Python mirror), double replays
     (screen "M2 PLAY"), a press during playback stops it at once, triple -> "M3 needs Mac", long -> CAT, many ->
     nothing. With a Mac (HOST_BEAT): double / triple / long are reported only, single still records. Every gesture
     arrives in link.events() as one button event.
  g. The speaker stream (cap has spk), ALWAYS AT GAIN 0 (the board's own boot value; this check never raises it):
     start -> open, gain 0; 2 s of a known 441 Hz sine sent paced by the board's level (kept under 300 ms): every
     sample arrives (rx_samples), its CRC-32 and peak equal the Mac's, no seq gap / overflow / refusal, no underrun
     while it flowed; the I2S output takes samples at spk_fs (played per board ms = 22.05 +/- 3 %), so the audio
     really reached the output in silence; reports come about every 50 ms; flush empties at once; while a take
     records (built-in fake melody, no microphone I2S) the stream says muted and holds its ring; stop -> closed.
Exit code 0 = all passed (or skipped). One line is appended to runs/checks.jsonl.
"""
import argparse
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duet_host import proto, runlog, take  # noqa: E402
from duet_host.link import Link, LinkError, SimTransport  # noqa: E402

LINES = ["check_v7 line 1", "café = 4 chars?", "", "0123456789abcdefghijKLMNOP"]
MELODY = [60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60]


def wait_for(fn, timeout, step=0.05):
    """Call fn() until it returns something truthy or timeout; returns the last value."""
    t_end = time.monotonic() + timeout
    v = fn()
    while not v and time.monotonic() < t_end:
        time.sleep(step)
        v = fn()
    return v


def own_screen(link):
    st = link.board_state()
    return st if st["screen_source"] == "own" else None


def section_presence(link, need):
    out = {}
    time.sleep(3.2)                     # whatever beat came before this check has expired
    st = link.board_state()
    need(not st["host_present"], f"no HOST_BEAT for 3.2 s: host_present {st['host_present']} "
                                 f"(beat age {st['beat_age_ms']} ms)")
    link.host_beat()
    st = wait_for(lambda: (lambda s: s if s["host_present"] else None)(link.board_state()), 0.5)
    need(bool(st) and st["beat_age_ms"] is not None and st["beat_age_ms"] < 500,
         f"one HOST_BEAT: host_present, beat age {st['beat_age_ms'] if st else '-'} ms")
    time.sleep(3.3)
    st = link.board_state()
    out["age_after_3_3_s"] = st["beat_age_ms"]
    need(not st["host_present"] and st["beat_age_ms"] >= 3000,
         f"3.3 s after the beat: host_present {st['host_present']}, beat age {st['beat_age_ms']} ms")
    return out


def section_oled(link, need):
    out = {}
    own = link.board_state()
    want = proto.oled_cut(LINES)
    st = link.oled_text(LINES, breathe=True, ttl_s=1.5)
    out["crc"] = f"{st['screen_crc']:08x}"
    need(st["screen_source"] == "host" and st["screen_lines"] == want and st["screen_breathe"],
         f"OLED_TEXT answer: source {st['screen_source']}, lines {st['screen_lines']} (want {want}), "
         f"breathe {st['screen_breathe']}")
    need(st["screen_crc"] == proto.screen_crc(want) and st["text_crc_ok"],
         f"screen CRC {st['screen_crc']:08x} = proto.screen_crc of the cut lines {proto.screen_crc(want):08x}")
    need(1300 <= st["screen_ttl_ms"] <= 1500, f"time-to-live {st['screen_ttl_ms']} ms (asked 1500)")
    if st["oled_hw"]:
        d = wait_for(lambda: (lambda s: s if s["drawn_crc"] == proto.screen_crc(want) else None)(link.board_state()),
                     1.0)
        need(bool(d), f"the screen task drew it: drawn_crc {d['drawn_crc'] if d else '-'} "
                      f"(frames drawn {d['drawn_count'] if d else '-'})")
    else:
        print("  NOTE  no screen answered at boot (oled_hw false): the text is the board's, nothing is drawn")
    back = wait_for(lambda: own_screen(link), 2.5)
    need(bool(back) and back["screen_crc"] == own["screen_crc"],
         f"after the time-to-live: the board's own screen again {back['screen_lines'] if back else '-'}")
    st = link.oled_text(["short-lived"], ttl_s=10)
    need(st["screen_source"] == "host", "a 10 s text is up")
    st = link.oled_text(["gone"], ttl_s=0)
    need(st["screen_source"] == "own", f"ttl 0 hands the screen back at once: {st['screen_lines']}")
    return out


def section_rgb(link, need):
    out = {}
    cap = proto.rgb_capped(255, 128, 0)
    st = link.rgb(255, 128, 0, mode="steady", ttl_s=1.5)
    need(st["rgb_target"] == cap and st["rgb_mode"] == "steady" and 1300 <= st["rgb_ttl_ms"] <= 1500,
         f"RGB answer: target {st['rgb_target']} (capped {cap}), mode {st['rgb_mode']}, ttl {st['rgb_ttl_ms']} ms")
    st = wait_for(lambda: (lambda s: s if s["rgb_shown"] == cap else None)(link.board_state()), 0.5)
    need(bool(st) and st["rgb_source"] == "host", f"shown on the LED: {st['rgb_shown'] if st else '-'}, "
                                                  f"source {st['rgb_source'] if st else '-'}")
    link.rgb(0, 0, 255, mode="breathe", ttl_s=4.0)
    time.sleep(0.05)   # the answer carries the target at once; the LED is written on the next 10 ms loop pass
    seen = set()
    t_end = time.monotonic() + 3.2
    while time.monotonic() < t_end:
        s = link.board_state()
        seen.add(tuple(s["rgb_shown"]))
        time.sleep(0.1)
    blues = sorted(b for r, g, b in seen if r == 0 and g == 0)
    out["breathe_levels"] = len(blues)
    need(len(blues) >= 5 and len(blues) == len(seen) and min(blues) >= 3 and max(blues) <= 24,
         f"breathe: {len(blues)} levels of blue between {blues[:1]} and {blues[-1:]} (15 %..100 % of 24)")
    st = link.rgb(200, 200, 200, mode="off", ttl_s=1.0)
    st = wait_for(lambda: (lambda s: s if s["rgb_shown"] == [0, 0, 0] else None)(link.board_state()), 0.5)
    need(bool(st) and st["rgb_source"] == "host", "off: dark while it is in force")
    st = wait_for(lambda: (lambda s: s if s["rgb_source"] == "own" else None)(link.board_state()), 1.8)
    need(bool(st) and st["rgb_ttl_ms"] == 0, f"after the time-to-live: the board's own colour {st['rgb_shown'] if st else '-'}")
    return out


def button_events(link):
    return [e for e in link.events() if e.get("event") == "button"]


def section_gestures(need):
    """On its own simulator with --mic-melody, so the button's take has notes."""
    out = {}
    link = Link(SimTransport(args=["--live", "--mic-melody"]))
    try:
        info = link.hello()
        need(info.get("sim_mic") == "melody", "simulator with --mic-melody (its 'real microphone' sings the melody)")
        link.events()
        # ---- no Mac
        link.sim_gesture("single")
        ev = button_events(link)
        st = link.board_state()
        need(len(ev) == 1 and ev[0]["gesture"] == "single" and ev[0]["acted"] and not ev[0]["immediate"] and
             not ev[0]["host_present"] and st["take_state_name"] == "recording",
             f"no Mac, single: {[(e['gesture'], e['acted']) for e in ev]}, take {st['take_state_name']}, "
             f"screen {st['screen_lines'][:1]}")
        need(st["screen_lines"][:1] == ["M1 REC"], f"screen says M1 REC: {st['screen_lines']}")
        st0 = link.board_state()
        time.sleep(max(0.0, (ev[0]["t_ms"] + 8030 - st0["uptime_ms"]) / 1000) if ev else 7.5)  # 8 s of the melody
        link.sim_button(True)
        time.sleep(0.06)
        st = link.board_state()
        link.sim_button(False)
        ev = button_events(link)
        need(st["take_state_name"] == "playing" and len(ev) == 1 and ev[0]["immediate"] and ev[0]["acted"],
             f"press while recording: stopped at the press (immediate), take {st['take_state_name']}")
        notes = link.live_drain()["notes"]
        end = wait_for(lambda: (lambda s: s if s["state"] == proto.TS_IDLE else None)(link.take_ctrl(proto.TK_CMD_QUERY)),
                       12.0, 0.1)
        notes += link.live_drain()["notes"]
        # her notes while recording come first (HEARD with LN_TAKE, t_ms from the take's start); the playback's
        # events follow (HEARD for her melody, SUNG for Duet's harmony, t_ms on the played timeline)
        # (the playback starts where her first ON is followed at once by Duet's ON at the same time)
        first_on = next((i for i in range(len(notes) - 1) if notes[i]["kind"] == proto.LN_HEARD_ON and
                         notes[i + 1]["kind"] == proto.LN_SUNG_ON and notes[i + 1]["t_ms"] == notes[i]["t_ms"]),
                        len(notes))
        rec_ev = [n for n in notes[:first_on] if n["take"]]
        pb = [(n["kind"], n["midi"], n["t_ms"]) for n in notes[first_on:] if n["take"]]
        raw = take.notes_from_events(rec_ev)
        clean = take.clean(raw)
        harm = take.harmonize(clean, "third_below")
        want = take.playback_events(clean, harm)
        out["raw_notes"], out["notes"] = len(raw), len(clean)
        need([n["midi"] for n in raw] == MELODY[:len(raw)] and len(raw) >= 13,
             f"recorded through the 'real microphone': {len(raw)} raw notes of the melody, {len(clean)} cleaned")
        need(bool(end) and pb == want and any(k == proto.LN_SUNG_ON for k, _m, _t in pb),
             f"the playback = the Python mirror with third_below harmony ({len(pb)} events, want {len(want)})")
        # double: replay (M2)
        link.events()
        link.sim_gesture("double")
        ev = button_events(link)
        st = link.board_state()
        need(len(ev) == 1 and ev[0]["gesture"] == "double" and ev[0]["acted"] and st["take_state_name"] == "playing" and
             st["screen_lines"][:1] == ["M2 PLAY"], f"no Mac, double: replay, screen {st['screen_lines'][:1]}")
        time.sleep(0.5)
        link.sim_button(True)
        time.sleep(0.06)
        st = link.board_state()
        link.sim_button(False)
        ev = button_events(link)
        need(st["take_state_name"] == "idle" and len(ev) == 1 and ev[0]["immediate"],
             f"press during the replay: stopped at once ({st['take_state_name']})")
        time.sleep(0.5)                 # presses within 400 ms of that one are swallowed
        link.sim_gesture("triple")
        ev = button_events(link)
        st = link.board_state()
        need(len(ev) == 1 and ev[0]["gesture"] == "triple" and st["own_mode"] == "m3_needs_mac" and
             st["screen_lines"] == ["M3", "needs Mac"], f"no Mac, triple: {st['screen_lines']}")
        link.sim_gesture("long")
        ev = button_events(link)
        st = link.board_state()
        need(len(ev) == 1 and ev[0]["gesture"] == "long" and st["own_mode"] == "cat" and st["screen_lines"] == ["CAT"],
             f"no Mac, long: {st['own_mode']} {st['screen_lines']}")
        link.sim_gesture("many")
        ev = button_events(link)
        st = link.board_state()
        need(len(ev) == 1 and ev[0]["gesture"] == "many" and not ev[0]["acted"] and st["own_mode"] == "cat" and
             st["take_state_name"] == "idle", f"many: reported only ({ev[0]['clicks'] if ev else '-'} clicks)")
        # ---- a Mac is present
        for g in ("double", "triple", "long"):
            link.host_beat()
            time.sleep(0.05)
            link.sim_gesture(g)
            ev = button_events(link)
            st = link.board_state()
            need(len(ev) == 1 and ev[0]["gesture"] == g and ev[0]["host_present"] and not ev[0]["acted"] and
                 st["take_state_name"] == "idle", f"Mac present, {g}: reported only (take {st['take_state_name']})")
        link.host_beat()
        time.sleep(0.05)
        link.sim_gesture("single")
        ev = button_events(link)
        st = link.board_state()
        need(len(ev) == 1 and ev[0]["acted"] and ev[0]["host_present"] and st["take_state_name"] == "recording",
             "Mac present, single: the board records by itself")
        link.take_ctrl(proto.TK_CMD_STOP)
        out["gestures"] = st["gestures"]
    finally:
        link.close()
    return out


def section_stream(link, need):
    import numpy as np
    out = {}
    fs = link.info["spk_fs"]
    need(fs == 22050, f"spk_fs {fs} (the synth's I2S rate)")
    st = link.spk_ctrl("start", gain=0)
    need(st["open"] and st["gain"] == 0 and st["played"] == 0 and st["rx_samples"] == 0,
         f"start at gain 0: open {st['open']}, gain {st['gain']}, ring {st['ring_ms']} ms")
    need(st["ring_ms"] >= 500, f"ring of {st['ring_ms']} ms (at least 500)")
    n = 2 * fs
    x = (8000 * np.sin(2 * np.pi * 441.0 * np.arange(n) / fs)).astype(np.int16)
    link.events()
    sent, max_level, under_during, frames = 0, 0.0, 0, 0
    t_end = time.monotonic() + 10
    first, moved_at, outs = None, None, []
    short0 = st["out_short"]
    while sent < n and time.monotonic() < t_end:
        q = link.spk_ctrl("query")
        if q["played"] > 0 and moved_at is None:
            moved_at = time.monotonic()
        if first is None and moved_at is not None and time.monotonic() - moved_at >= 0.3:
            first = q                                   # the rate window starts once the I2S output has settled
        if moved_at is not None:
            outs.append(q["out"])
        level = q["level_ms"] + q["rx_pending_ms"]
        max_level = max(max_level, level)
        if level < 200:
            k = min(n - sent, int(fs * 0.1))
            link.spk_write(x[sent:sent + k])
            sent += k
            frames += (k + 255) // 256
        else:
            time.sleep(0.02)
    mid = link.spk_ctrl("query")
    under_during = mid["underruns"]
    time.sleep(0.6)                                     # let the ring drain
    q = link.spk_ctrl("query")
    crc = zlib.crc32(x.astype("<i2").tobytes()) & 0xFFFFFFFF
    out.update(sent=sent, rx=q["rx_samples"], played=q["played"], crc=f"{q['crc']:08x}", max_level_ms=round(max_level))
    need(q["rx_samples"] == n and q["rx_frames"] == frames and q["seq_gaps"] == 0 and q["overflow"] == 0 and
         q["refused"] == 0, f"all {n} samples arrived: rx {q['rx_samples']} in {q['rx_frames']} frames, gaps "
                            f"{q['seq_gaps']}, overflow {q['overflow']}, refused {q['refused']}")
    need(q["crc"] == crc and q["peak"] == int(np.max(np.abs(x.astype(int)))),
         f"CRC-32 {q['crc']:08x} = the Mac's {crc:08x}, peak {q['peak']}")
    need(under_during == 0 and max_level <= 400, f"no underrun while it flowed ({under_during}); level kept "
                                                 f"<= {max_level:.0f} ms")
    need(q["played"] == n and q["level"] == 0, f"played {q['played']} of {n} (the ring drained to {q['level']})")
    if first is None:
        first = mid
    need(bool(outs) and all(outs) and q["out_short"] == short0,
         f"the speaker output ran for the stream (out {all(outs) if outs else '-'}), no short I2S write "
         f"({short0} -> {q['out_short']})")
    rate = (mid["played"] - first["played"]) / max(1, mid["dev_ms"] - first["dev_ms"])
    out["played_per_ms"] = round(rate, 3)
    need(abs(rate - fs / 1000) <= fs / 1000 * 0.03, f"the output took {rate:.2f} samples per board ms "
                                                    f"(want {fs / 1000:.2f} +/- 3 %): the I2S clock paced it")
    need(q["gain"] == 0, f"gain still 0 ({q['gain']}): silent the whole time")
    reps = [e for e in link.events() if e.get("event") == "spk"]
    if len(reps) > 5:
        per = (reps[-1]["dev_ms"] - reps[0]["dev_ms"]) / (len(reps) - 1)
        out["report_ms"] = round(per, 1)
        need(40 <= per <= 70 and all(e["open"] for e in reps), f"{len(reps)} reports, every {per:.1f} ms")
    else:
        need(False, f"only {len(reps)} periodic spk reports")
    link.spk_write(x[: fs // 10])                    # 100 ms (a write never exceeds the board's USB buffer)
    link.spk_write(x[fs // 10: fs // 5])
    time.sleep(0.03)
    f = link.spk_ctrl("flush")
    need(f["level"] == 0 and f["rx_samples"] == n + fs // 5, f"flush: level {f['level']} at once")
    r = link.take_ctrl(proto.TK_CMD_START, fake=True, volume=0)
    link.spk_write(x[:2048])
    time.sleep(0.15)
    m1 = link.spk_ctrl("query")
    time.sleep(0.3)
    m2 = link.spk_ctrl("query")
    link.take_ctrl(proto.TK_CMD_STOP)
    need(r["state"] == proto.TS_RECORDING and m1["muted"] and m2["muted"] and m2["level"] == m1["level"] == 2048 and
         m2["played"] == m1["played"], f"while a take records: muted, the ring held at {m2['level']} samples")
    link.spk_ctrl("flush")
    m3 = link.spk_ctrl("query")
    need(not m3["muted"] and m3["open"], "the recording ended: not muted, flushed by the Mac")
    s = link.spk_ctrl("stop")
    need(not s["open"] and s["level"] == 0 and s["gain"] == 0, f"stop: closed, gain {s['gain']}")
    return out


def restore_take_settings(link, saved, rec):
    """Leave the board as it was found: the take's playback volume, transpose and tempo read at the start
    (firmware 0.7.0 TK_CMD_SETTINGS; nothing is recorded or played, the stored take is not touched)."""
    if not saved:
        return
    want = (saved["volume"], saved["transpose"], saved["tempo"])
    try:
        if "btn" not in (link.info or {}).get("cap", set()):
            print(f"  NOTE  this firmware cannot set the take settings alone: they may differ from {want}")
            return
        d = link.take_settings(volume=want[0], transpose=want[1], tempo=want[2])
        got = (d["volume"], d["transpose"], d["tempo"])
        rec["restored_take_settings"] = list(got)
        print(f"  restored the take's playback settings: volume {got[0]}, transpose {got[1]}, tempo {got[2]} "
              f"({'as found' if got == want else 'NOT as found: ' + str(want)})")
    except LinkError as e:
        print(f"  NOTE  could not restore the take settings {want}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="sim-live", help="sim-live, auto, or a port such as /dev/cu.usbmodem101")
    a = ap.parse_args()
    fails, rec = [], {"check": "v7", "target": a.target}

    def need(ok, what):
        print(("  ok    " if ok else "  FAIL  ") + what)
        if not ok:
            fails.append(what)
        return ok

    def finish(skipped=None):
        rec["passed"], rec["failed"] = not fails, fails
        if skipped:
            rec["skipped"] = skipped
        path = runlog.append("checks", rec)
        print(("PASS" if not fails else f"FAIL ({len(fails)})") + (f" (skipped: {skipped})" if skipped else "")
              + f"  -> {path}")
        return 0 if not fails else 1

    try:
        link = Link.open(a.target)
    except LinkError as e:
        print(f"cannot open: {e}")
        return 2
    sim = link.kind != "board"
    try:
        rec["kind"], rec["port"] = link.kind, link.port
        print(f"connected to {link.kind} at {link.port}")
        # ---------------------------------------------------------------- a. INFO
        info = link.hello()
        rec["info"] = {k: (sorted(v) if isinstance(v, set) else v) for k, v in info.items() if not k.startswith("_")}
        print(f"  INFO  fw={info.get('fw')} ver={info.get('ver')} cap={sorted(info['cap'])} spk_fs={info['spk_fs']}")
        if not info["cap"]:
            print("  skipped: this firmware has no cap= (0.6.1 or older): nothing of 0.7.0 to check")
            return finish("no cap")
        need(str(info.get("ver", "")).startswith("0.7.0"), f"version {info.get('ver')}")
        need({"btn", "oled", "rgb"} <= info["cap"], f"capabilities {sorted(info['cap'])} include btn, oled, rgb")
        saved = link.take_ctrl(proto.TK_CMD_QUERY)       # restored at the end (part g records with volume 0)
        need(("spk" in info["cap"]) == (info["spk_fs"] is not None),
             f"spk_fs {info['spk_fs']} is there exactly when cap has spk")
        # ---------------------------------------------------------------- b. the button is quiet
        s0 = link.board_state()
        time.sleep(2.0)
        s1 = link.board_state()
        rec["b"] = {"gestures": s1["gestures"], "button_raw": s1["button_raw"]}
        need(not s1["button_raw"] and not s1["button_pressed"] and s1["gestures"] == s0["gestures"],
             f"button quiet for 2 s: raw {s1['button_raw']}, debounced {s1['button_pressed']}, gestures "
             f"{s0['gestures']} -> {s1['gestures']}" + ("" if sim else " (nobody should touch it now)"))
        print(f"  board: take {s1['take_state_name']}, screen {s1['screen_lines']}, oled_hw {s1['oled_hw']}, "
              f"LED {s1['rgb_shown']} ({s1['rgb_source']}), uptime {s1['uptime_ms']} ms")
        # ---------------------------------------------------------------- c-e
        rec["c"] = section_presence(link, need)
        rec["d"] = section_oled(link, need)
        rec["e"] = section_rgb(link, need)
        # ---------------------------------------------------------------- f. gestures
        if sim:
            rec["f"] = section_gestures(need)
        else:
            print("  skipped f: gestures need a finger on the board's button (the simulator runs them)")
        # ---------------------------------------------------------------- g. the stream
        if "spk" in info["cap"]:
            rec["g"] = section_stream(link, need)
        else:
            print("  skipped g: no speaker stream in this firmware (stage 1)")
        s = link.stats()
        rec["stats"] = s
        need(s["bad_checksum"] == 0 and s["bad_header"] == 0, f"no bad frame from the device "
                                                              f"({s['bad_checksum']} checksum, {s['bad_header']} header)")
    except LinkError as e:
        need(False, f"link error: {e}")
    finally:
        try:
            if link.error is None and "spk" in (link.info or {}).get("cap", set()):
                link.spk_ctrl("stop", gain=0)          # never leave the stream open or the gain raised
            if link.error is None:
                restore_take_settings(link, locals().get("saved"), rec)
        except LinkError:
            pass
        link.close()
    return finish()


if __name__ == "__main__":
    sys.exit(main())
