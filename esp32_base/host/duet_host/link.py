"""One connection to the board, or to its Mac stand-in.

    from duet_host.link import Link
    link = Link.open("auto")          # the board if it is plugged in, else an error
    link = Link.open("sim")           # firmware/host_tests/build/board_sim (the same C++ core as the board)
    link = Link.open("sim-live")      # the simulator as sketch duet_live (board_sim --live): the live chain
    link = Link.open("/dev/cu.usbmodem101")
    link.hello()                      # {'fw': 'duet_base', 'psram': '8388608', ...}
    link.ping()                       # {'rtt_us': ..., 'dev_us': ...}
    link.configure("third_below", tonic=0, M=4)
    link.note(0, midi=64, onset=0.0, prev_dur=None)   # {'midi': 60, 'compute_us': ..., 'rtt_us': ...}
    link.close()

The live chain (sketch duet_live, INFO live=1): the board listens, finds her notes, runs the plug-in and sings.
    st = link.live_ctrl(listen=True, sing=False, fake=True)   # the fake melody, speaker off: LIVE_STATE dict
    link.live_notes / link.live_states / link.mic_hops        # collected as they arrive (see live_ctrl)
    link.live_drain()                                         # take everything collected so far
    link.synth_note(69, 100)                                  # play a note on the board's synth (SING must be on)

The board joins in (firmware 0.7.0, VERIFY_CONTRACT.md section 3; INFO cap=...):
    info = link.hello()                # info["cap"]: set of "btn", "oled", "rgb", "spk"; info["spk_fs"]: int or None
    link.host_beat()                   # about once a second while the Mac manages the board
    link.oled_text(["M2", "piano_cello"], breathe=False, ttl_s=5.0)   # -> board_state() dict (the board's answer)
    link.rgb(40, 80, 200, mode="breathe", ttl_s=5.0)                  # -> board_state() dict
    link.board_state()                 # what is on the screen and the LED now, presence, the button, the take
    link.events()                      # button gestures (and live notes, take states) in arrival order

Rules that come from the hardware:
  * The port is opened once and DTR/RTS are never driven: on the ESP32-S3 USB-Serial/JTAG port those lines
    can reset the chip (that is how flashing tools enter download mode).
  * The board is found by USB id (303A:1001), never by port name: the name changes between plugs.
A background thread reads all the time, so the board's transmit buffer never fills.
"""
from __future__ import annotations

import collections
import os
import select
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

from . import harmonizers, proto
from .proto import T

ROOT = Path(__file__).resolve().parents[2]                     # esp32_base/
SIM_EXE = ROOT / "firmware" / "host_tests" / "build" / "board_sim"
USB_VID, USB_PID = 0x303A, 0x1001                              # Espressif USB-Serial/JTAG


class LinkError(RuntimeError):
    pass


def find_board_ports():
    """Serial ports whose USB id is the ESP32-S3 USB-Serial/JTAG controller."""
    from serial.tools import list_ports
    return [p.device for p in list_ports.comports() if p.vid == USB_VID and p.pid == USB_PID]


def list_usb_serial():
    """Every USB serial port with its id, for error messages and for the web panel."""
    from serial.tools import list_ports
    return [{"device": p.device, "vid": p.vid, "pid": p.pid, "product": p.product, "serial": p.serial_number}
            for p in list_ports.comports() if p.vid is not None]


class SerialTransport:
    kind = "board"

    def __init__(self, port: str):
        import serial
        s = serial.Serial()
        s.port = port
        s.baudrate = 115200                  # ignored by USB CDC
        s.timeout = 0.02
        s.write_timeout = 0.5
        s.dsrdtr = False
        s.rtscts = False
        if os.name == "nt":
            # Windows (added 2026-12-08, NOT yet tried on a Windows machine): there is no termios, and pyserial
            # writes DTR / RTS into the port settings when it opens. Both off = both lines stay released, which is
            # the state that does not reset an ESP32-S3 on its native USB port.
            s.dtr = False
            s.rts = False
            s.open()
        else:
            import termios
            s._update_dtr_state = lambda: None   # instance attributes shadow the class methods open() calls,
            s._update_rts_state = lambda: None   # so pyserial neither raises nor lowers DTR/RTS
            s.open()
            try:
                attrs = termios.tcgetattr(s.fd)
                attrs[2] &= ~termios.HUPCL       # do not drop the lines on close either
                termios.tcsetattr(s.fd, termios.TCSANOW, attrs)
            except termios.error:
                pass
        self.s = s
        self.name = port

    def read(self, timeout: float) -> bytes:
        self.s.timeout = timeout
        data = self.s.read(1)
        if data:
            n = self.s.in_waiting
            if n:
                data += self.s.read(n)
        return data

    def write(self, data: bytes) -> None:
        self.s.write(data)
        self.s.flush()

    def close(self) -> None:
        try:
            self.s.close()
        except Exception:
            pass


class SimTransport:
    kind = "sim"

    def __init__(self, exe: Path = SIM_EXE, args: Sequence[str] = ()):
        """args: simulator options, e.g. ["--no-audio"] to behave like sketch 1 (no audio at all)."""
        if not Path(exe).exists():
            raise LinkError(f"the simulator is not built: run  sh firmware/host_tests/build_and_test.sh  ({exe})")
        self.p = subprocess.Popen([str(exe), *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.name = "sim-live" if "--live" in args else "sim"

    def read(self, timeout: float) -> bytes:
        fd = self.p.stdout.fileno()
        r, _, _ = select.select([fd], [], [], timeout)
        if not r:
            return b""
        data = os.read(fd, 65536)
        if not data:
            raise LinkError("the simulator exited")
        return data

    def write(self, data: bytes) -> None:
        self.p.stdin.write(data)
        self.p.stdin.flush()

    def close(self) -> None:
        try:
            self.p.stdin.close()
            self.p.wait(timeout=2)
        except Exception:
            self.p.kill()
        finally:
            try:
                self.p.stdout.close()    # the reader thread has stopped by now (Link.close joins it first)
            except Exception:
                pass


class Link:
    STALE_S = 0.1          # give up on a partial frame after this much silence (as the device does)

    def __init__(self, transport):
        self.t = transport
        self.kind = transport.kind          # "board" or "sim"
        self.port = transport.name
        self.parser = proto.Parser()
        self.logs = collections.deque(maxlen=200)       # (time, text) of LOG frames
        self.last_status: Optional[dict] = None
        # Live chain (sketch duet_live). Filled by the reader thread; each item is a dict (see live_ctrl).
        self.live_notes = collections.deque(maxlen=4096)    # LIVE_NOTE frames
        self.live_states = collections.deque(maxlen=2048)   # periodic LIVE_STATE frames (not the LIVE_CTRL replies)
        self.mic_hops = collections.deque(maxlen=4096)      # MIC_HOP frames (about 65 s at 62.5 per second)
        self.last_live_state: Optional[dict] = None         # the newest LIVE_STATE, periodic or reply
        # Take mode (duet_live 0.4.0): TAKE_STATE frames not answering a request (state changes, the button,
        # periodic while recording / playing), and the newest TAKE_STATE of any kind.
        self.take_states = collections.deque(maxlen=2048)
        self.last_take_state: Optional[dict] = None
        # 0.7.0: one queue of events for link.events() (button gestures, and copies of live notes and take states),
        # separate from the deques above so live_drain() and take_states are not affected.
        self._events = collections.deque(maxlen=8192)
        self.last_gesture: Optional[dict] = None
        self.last_spk: Optional[dict] = None                 # the newest SPK_STATE (periodic or answer)
        self.info: Optional[dict] = None                     # the last hello()
        self.on_frame: Optional[Callable[[proto.Frame], None]] = None   # every frame, for audio and monitors
        self.rx_frames = 0
        self.tx_frames = 0
        self.error: Optional[str] = None
        self._seq: Dict[int, int] = collections.defaultdict(int)
        self._waiting: Dict[Tuple[int, int], list] = {}
        self._lock = threading.Lock()
        self._wlock = threading.Lock()
        self._stop = False
        self._plugin = None
        self._th = threading.Thread(target=self._reader, name="duet-link-reader", daemon=True)
        self._th.start()

    # ------------------------------------------------------------ opening
    @classmethod
    def open(cls, target: str = "auto") -> "Link":
        if target == "sim":
            return cls(SimTransport())
        if target == "sim-live":
            return cls(SimTransport(args=["--live"]))
        if target == "auto":
            ports = find_board_ports()
            if not ports:
                seen = ", ".join(f"{p['device']} ({p['vid']:04X}:{p['pid']:04X} {p['product']})"
                                 for p in list_usb_serial()) or "none"
                raise LinkError(f"no board found (looking for USB id {USB_VID:04X}:{USB_PID:04X}). "
                                f"USB serial ports now: {seen}")
            if len(ports) > 1:
                raise LinkError(f"more than one board found: {ports}. Name the port.")
            target = ports[0]
        return cls(SerialTransport(target))

    def close(self) -> None:
        self._stop = True
        self._th.join(timeout=1.0)
        self.t.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------ reader thread
    def _reader(self) -> None:
        last_rx = time.monotonic()
        while not self._stop:
            try:
                data = self.t.read(0.02)
            except Exception as e:            # unplugged, simulator gone
                self.error = f"{type(e).__name__}: {e}"
                break
            if data:
                last_rx = time.monotonic()
                frames = self.parser.feed(data)
            elif self.parser.pending and time.monotonic() - last_rx > self.STALE_S:
                last_rx = time.monotonic()
                frames = self.parser.drop_stale()
            else:
                continue
            for fr in frames:
                self._dispatch(fr)
        with self._lock:                      # wake everyone who is still waiting
            for slot in self._waiting.values():
                slot[0].set()

    def _dispatch(self, fr: proto.Frame) -> None:
        self.rx_frames += 1
        if fr.type == T.LOG:
            self.logs.append((time.time(), proto.decode_payload(fr)))
        elif fr.type == T.STATUS:
            self.last_status = proto.decode_payload(fr)
        elif fr.type == T.TAKE_STATE:
            d = proto.decode_take_state(fr.payload)
            d["seq"], d["rx_time"] = fr.seq, time.monotonic()
            self.last_take_state = d
            if not d["reply"]:
                self.take_states.append(d)
                e = dict(d)
                e["kind"], e["event"] = "take", "take"
                self._events.append(e)
                return self._call_on_frame(fr)   # a periodic / button TAKE_STATE never answers a TAKE_CTRL
        elif fr.type == T.SPK_STATE:
            d = proto.decode_spk_state(fr.payload)
            d["seq"], d["rx_time"] = fr.seq, time.monotonic()
            self.last_spk = d
            if not d["reply"]:
                self._events.append(d)
                return self._call_on_frame(fr)   # a periodic report never answers a SPK_CTRL
        elif fr.type == T.GESTURE:
            d = proto.decode_gesture(fr.payload)
            d["seq"], d["rx_time"] = fr.seq, time.monotonic()
            self.last_gesture = d
            self._events.append(d)
            return self._call_on_frame(fr)
        elif fr.type in (T.LIVE_NOTE, T.LIVE_STATE, T.MIC_HOP):
            if not self._collect_live(fr):
                return self._call_on_frame(fr)   # a periodic LIVE_STATE never answers a LIVE_CTRL (its seq is its own)
        with self._lock:
            slot = self._waiting.pop((fr.type, fr.seq), None)
        if slot is not None:
            slot[1] = (fr, time.perf_counter())
            slot[0].set()
        self._call_on_frame(fr)

    def _call_on_frame(self, fr: proto.Frame) -> None:
        cb = self.on_frame
        if cb is not None:
            try:
                cb(fr)
            except Exception:
                pass

    # ------------------------------------------------------------ sending
    def _next_seq(self, type_) -> int:
        s = self._seq[type_]
        self._seq[type_] = (s + 1) & 0xFF
        return s

    def send(self, data: bytes) -> None:
        if self.error:
            raise LinkError(f"link is down: {self.error}")
        with self._wlock:
            self.t.write(data)
            self.tx_frames += 1

    def _request(self, type_: int, build: Callable[[int], bytes], reply: int, timeout: float, seq_key=None):
        """Send one frame and wait for the reply that carries the same seq.
        Returns (reply frame, seconds from just before the write to the reply's arrival).
        seq_key: requests that share a reply type share one seq counter (BOARD_STATE answers three)."""
        seq = self._next_seq(type_ if seq_key is None else seq_key)
        slot = [threading.Event(), None]
        with self._lock:
            self._waiting[(reply, seq)] = slot
        data = build(seq)
        t0 = time.perf_counter()
        self.send(data)
        if not slot[0].wait(timeout) or slot[1] is None:
            with self._lock:
                self._waiting.pop((reply, seq), None)
            why = self.error or f"no {T(reply).name} within {timeout:.1f} s"
            raise LinkError(f"{T(type_).name} seq {seq}: {why}")
        fr, t1 = slot[1]
        return fr, t1 - t0

    # ------------------------------------------------------------ the calls
    def ping(self, timeout: float = 1.0) -> dict:
        host_us = int(time.perf_counter() * 1e6) & 0xFFFFFFFF
        fr, dt = self._request(T.PING, lambda s: proto.ping(s, host_us), T.PONG, timeout)
        d = proto.decode_payload(fr)
        if d["host_us"] != host_us:
            raise LinkError("PONG does not echo the PING")
        return {"rtt_us": dt * 1e6, "dev_us": d["dev_us"]}

    def hello(self, timeout: float = 1.0) -> dict:
        """INFO as a dict of strings, plus (0.7.0) "cap": a set of str ("btn", "oled", "rgb", "spk"; empty on a
        firmware without cap=) and "spk_fs": the speaker stream's rate in Hz as an int, or None without a stream."""
        fr, dt = self._request(T.HELLO, proto.hello, T.INFO, timeout)
        d = proto.decode_payload(fr)
        d["cap"] = proto.caps(d)
        try:
            d["spk_fs"] = int(d["spk_fs"]) if d.get("spk_fs") not in (None, "") else None
        except (TypeError, ValueError):
            d["spk_fs"] = None
        d["_rtt_us"] = dt * 1e6
        self.info = d
        return d

    def configure(self, plugin, tonic: int, M: int, K: int = 0, pos: Sequence[int] = (),
                  timeout: float = 1.0) -> dict:
        """Select a plug-in (name or id) and tell it about the song. Raises if the device refuses."""
        pid = harmonizers.ID_BY_NAME[plugin] if isinstance(plugin, str) else int(plugin)
        fr, dt = self._request(T.CONFIG, lambda s: proto.config(s, pid, tonic, M, K, pos), T.CONFIG_ACK, timeout)
        d = proto.decode_payload(fr)
        if d["status"] != proto.ACK_OK:
            raise LinkError(f"CONFIG refused: status {d['status']} for plug-in {plugin!r}")
        self._plugin = pid
        d["rtt_us"] = dt * 1e6
        return d

    def note(self, i: int, midi: int, onset: float, prev_dur: Optional[float], timeout: float = 1.0) -> dict:
        """One of her notes in, Duet's note out (midi = -1 means silent)."""
        fr, dt = self._request(T.NOTE_IN, lambda s: proto.note_in(s, i, midi, onset, prev_dur), T.NOTE_OUT, timeout)
        d = proto.decode_payload(fr)
        if d["i"] != (i & 0xFFFF):
            raise LinkError(f"NOTE_OUT answers note {d['i']}, expected {i}")
        d["rtt_us"] = dt * 1e6
        return d

    def led(self, state: int) -> None:
        self.send(proto.led(self._next_seq(T.LED), state))

    def audio_ctrl(self, mic: bool, spk: bool) -> None:
        """Open or close the mic gate (MIC_AUDIO frames come) and the speaker gate (SPK_AUDIO frames are played)."""
        self.send(proto.audio_ctrl(self._next_seq(T.AUDIO_CTRL), mic, spk))

    def audio_stats(self, timeout: float = 1.0) -> dict:
        """The device's audio counters (AUDIO_QUERY -> AUDIO_STATS). A firmware without audio never answers:
        then this raises LinkError after timeout."""
        fr, dt = self._request(T.AUDIO_QUERY, proto.audio_query, T.AUDIO_STATS, timeout)
        d = proto.decode_audio_stats(fr.payload)
        d["rtt_us"] = dt * 1e6
        return d

    # ------------------------------------------------------------ the live chain (sketch duet_live)
    def _collect_live(self, fr: proto.Frame) -> bool:
        """Store a live frame. Returns True if it may answer a waiting request (a LIVE_STATE with LS_REPLY)."""
        t = time.monotonic()
        if fr.type == T.LIVE_NOTE:
            d = proto.decode_live_note(fr.payload)
            d["seq"], d["rx_time"] = fr.seq, t
            self.live_notes.append(d)
            e = dict(d)
            e["event"] = "live_note"
            self._events.append(e)
            return False
        if fr.type == T.MIC_HOP:
            self.mic_hops.append({"seq": fr.seq, "pcm": fr.payload, "rx_time": t})
            return False
        d = proto.decode_live_state(fr.payload)
        d["seq"], d["rx_time"] = fr.seq, t
        self.last_live_state = d
        if d["reply"]:
            return True
        self.live_states.append(d)
        return False

    def live_ctrl(self, listen: bool = False, sing: bool = False, fake: bool = True, monitor: bool = False,
                  volume: int = 100, bpm: int = 120, wait_hw: bool = True, hw_timeout: float = 1.0,
                  timeout: float = 1.0, guard: int = 0) -> dict:
        """Set the live chain's gates (LIVE_CTRL) and return the device's LIVE_STATE answer as a dict.

        listen   run the microphone source through the pitch tracker and the plug-in (LIVE_NOTE events come)
        sing     speaker on: the board's synth plays Duet's notes (starts the speaker I2S on a board)
        fake     source = the built-in fake melody (no microphone I2S); False = the real microphone
        monitor  also send every hop the tracker hears (MIC_HOP frames, collected in link.mic_hops)
        volume   0..100 % of the synth's cap 0.35;  bpm  tempo for the plug-in's beats (0 = 120)
        A rising edge of listen, or a change of fake while listening, restarts the source, the tracker, t_ms and
        the LIVE_NOTE / MIC_HOP seq counters at 0. listen off ends the sounding notes first (OFF events).

        The device answers at once with the gates in force; the I2S drivers start in their own tasks a moment
        later. With wait_hw, the identical LIVE_CTRL is sent again (no edge, so nothing restarts) every 50 ms until
        mic_up / spk_up match what was asked or error is set, for at most hw_timeout seconds.

        Returned dict (proto.decode_live_state): flags, volume, heard (-1 = none), sung (-1 = none), freq (Hz),
        conf (0..100), level (dB, -100..0), cents (-50..50), hops, heard_n, sung_n, spk_blocks, the flag bits
        listen, sing, fake, monitor, mic_up, spk_up, error, reply, and seq, rx_time, rtt_us.

        Collected while the chain runs (each a collections.deque, newest last; link.live_drain() empties them):
          link.live_notes   {seq, kind (1 heard_on, 2 heard_off, 3 sung_on, 4 sung_off), kind_name, midi, vel,
                             flags, fake, from_host, t_ms, rx_time}
          link.live_states  periodic LIVE_STATE dicts as above (every 6 hops = 96 ms while listening)
          link.mic_hops     {seq, pcm (512 bytes, 256 int16 little-endian), rx_time}
        """
        def once():
            fr, dt = self._request(T.LIVE_CTRL, lambda s: proto.live_ctrl(s, listen, sing, fake, monitor, volume, bpm,
                                                                              guard),
                                   T.LIVE_STATE, timeout)
            d = proto.decode_live_state(fr.payload)
            d["seq"], d["rtt_us"] = fr.seq, dt * 1e6
            return d

        d = once()
        if wait_hw:
            want_mic, want_spk = bool(listen and not fake), bool(sing)
            t_end = time.monotonic() + hw_timeout
            while (d["mic_up"] != want_mic or d["spk_up"] != want_spk) and not d["error"] \
                    and time.monotonic() < t_end:
                time.sleep(0.05)
                d = once()
        return d

    def synth_note(self, midi: int, vel: int) -> None:
        """Play (vel 1..127) or stop (vel 0) a note on the board's synth directly. Ignored unless SING is on.
        No reply: the device reports it as a LIVE_NOTE sung_on / sung_off with from_host = True."""
        self.send(proto.synth_note(self._next_seq(T.SYNTH_NOTE), midi, vel))

    def take_ctrl(self, cmd: int, fake: bool = False, melody: bool = True, harmony: bool = True, volume: int = 30,
                  bpm: int = 120, timeout: float = 1.0, transpose: int = 0, tempo: int = 100) -> dict:
        """Take mode (sketch duet_live 0.4.0, INFO take=1 or more): send TAKE_CTRL and return the TAKE_STATE answer.

        cmd      proto.TK_CMD_*: 0 query, 1 start recording, 2 stop recording and play, 3 play the last take again,
                 4 stop playback, 5 stop recording without playing
        fake     (start) record the board's built-in fake melody instead of the real microphone
        melody, harmony   what the playback plays (start: the playback after the stop; play)
        volume   0..100 % of the synth's cap (start, play);  bpm  tempo for the plug-in's beats (start; 0 = 120)
        transpose, tempo  the playback settings (firmware 0.5.0, INFO take=2; start: the playback after the stop;
                 play): semitones -12..+12 and percent 50..200 (100 = as recorded), clamped. Applied only to what
                 is played, melody and harmony alike; the stored take does not change. At 0 / 100 the old 4-byte
                 TAKE_CTRL is sent, which every take firmware understands and which means 0 / 100 on 0.5.0;
                 other values need 0.5.0 (an older firmware drops the frame and this call times out).
                 Commands other than start / play ignore them (the board keeps its settings).

        Returned dict (proto.decode_take_state): state (0 idle, 1 recording, 2 playing), state_name, result
        (proto.TR_*), result_name, flags, fake, melody, harmony, button, reply, volume, notes, raw_notes, pos_ms,
        dur_ms (both on the played timeline), transpose, tempo (0 / 100 from a firmware before 0.5.0), seq, rtt_us. Other TAKE_STATE frames (state changes, the button, periodic) are collected in
        link.take_states; link.last_take_state is the newest of either kind."""
        fr, dt = self._request(T.TAKE_CTRL, lambda s: proto.take_ctrl(s, cmd, fake, melody, harmony, volume, bpm,
                                                                      transpose, tempo), T.TAKE_STATE, timeout)
        d = proto.decode_take_state(fr.payload)
        d["seq"], d["rtt_us"] = fr.seq, dt * 1e6
        return d

    def take_settings(self, volume: Optional[int] = None, transpose: Optional[int] = None,
                      tempo: Optional[int] = None, timeout: float = 1.0) -> dict:
        """The board's own playback settings for takes (firmware 0.7.0, TK_CMD_SETTINGS): volume 0..100, transpose
        -12..+12, tempo 50..200; None = leave as it is (read first with a QUERY). Nothing is recorded or played and
        the stored take is not touched; the volume acts at once on a running playback, transpose / tempo on the next.
        Returns the TAKE_STATE answer. Raises LinkError if the firmware did not apply them (before 0.7.0)."""
        q = self.take_ctrl(proto.TK_CMD_QUERY, timeout=timeout)
        vol = q["volume"] if volume is None else max(0, min(100, int(volume)))
        tr = q["transpose"] if transpose is None else proto.clamp_transpose(transpose)
        tp = q["tempo"] if tempo is None else proto.clamp_tempo(tempo)
        fr, dt = self._request(T.TAKE_CTRL, lambda s: proto.take_ctrl(s, proto.TK_CMD_SETTINGS, volume=vol,
                                                                      transpose=tr, tempo=tp, ext=True),
                               T.TAKE_STATE, timeout)
        d = proto.decode_take_state(fr.payload)
        d["seq"], d["rtt_us"] = fr.seq, dt * 1e6
        if d["state"] != proto.TS_PLAYING and (d["volume"], d["transpose"], d["tempo"]) != (vol, tr, tp):
            raise LinkError(f"the board did not take the settings (it answered volume {d['volume']}, transpose "
                            f"{d['transpose']}, tempo {d['tempo']}): firmware {(self.info or {}).get('ver')} has no "
                            f"TK_CMD_SETTINGS (0.7.0)")
        if d["state"] == proto.TS_PLAYING and d["volume"] != vol:
            raise LinkError(f"the board did not take the volume {vol} (it answered {d['volume']})")
        return d

    def sim_button(self, pressed: bool) -> None:
        """The simulator's button (board_sim --live): its level, 1 = pressed. A board ignores it. Tests only."""
        self.send(proto.sim_button(self._next_seq(T.SIM_BUTTON), pressed))

    # ------------------------------------------------------------ the board joins in (firmware 0.7.0)
    def _need_cap(self, cap: str) -> None:
        """Fail at once (no 1 s timeout under the server's lock) when hello() showed the firmware lacks cap."""
        if self.info is not None and cap not in self.info.get("cap", set()):
            raise LinkError(f"this firmware has no {cap!r} capability (INFO cap={sorted(self.info.get('cap', ()))}, "
                            f"ver {self.info.get('ver')})")

    def host_beat(self) -> bool:
        """Tell the board a Mac manages it (call about once a second; the board counts the Mac present while one
        arrived within 3 s). No reply. Returns False (and sends nothing) when hello() showed no "btn" capability."""
        if self.info is not None and "btn" not in self.info.get("cap", set()):
            return False
        self.send(proto.host_beat(self._next_seq(T.HOST_BEAT)))
        return True

    def _board_request(self, type_: int, build: Callable[[int], bytes], timeout: float) -> dict:
        fr, dt = self._request(type_, build, T.BOARD_STATE, timeout, seq_key=T.BOARD_STATE)
        d = proto.decode_board_state(fr.payload)
        d["seq"], d["rtt_us"] = fr.seq, dt * 1e6
        return d

    def oled_text(self, lines, breathe: bool = False, ttl_s: float = 5.0, timeout: float = 1.0) -> dict:
        """Put up to 4 lines on the board's screen for ttl_s seconds (then the board's own screen is back; ttl_s <= 0
        hands it back now). Each line is cut as proto.oled_cut does: non-ASCII / control characters become '?', at
        most 21 characters. breathe: the board animates a slow breathing dot under the text by itself.
        Returns the board's answer, the dict of board_state() (its screen_lines are what the board shows now)."""
        self._need_cap("oled")
        return self._board_request(T.OLED_TEXT, lambda s: proto.oled_text(s, lines, breathe, ttl_s), timeout)

    def rgb(self, r: int, g: int, b: int, mode: str = "steady", ttl_s: float = 5.0, timeout: float = 1.0) -> dict:
        """The board's RGB LED: r, g, b 0..255 (the board scales them to its brightness cap: proto.rgb_capped),
        mode "off" | "steady" | "breathe", for ttl_s seconds (ttl_s <= 0 hands the light back now). A recording
        and an I2S error keep their own colours over this one. Returns the board's answer (board_state() dict)."""
        self._need_cap("rgb")
        if isinstance(mode, str) and mode not in proto.RGB_MODES:
            raise ValueError(f"mode must be one of {sorted(proto.RGB_MODES)}, not {mode!r}")
        return self._board_request(T.RGB, lambda s: proto.rgb(s, r, g, b, mode, ttl_s), timeout)

    def board_state(self, timeout: float = 1.0) -> dict:
        """What the board shows and knows now (BOARD_QUERY -> BOARD_STATE):
        host_present, beat_age_ms (None = never), screen_source "host" | "own", screen_lines, screen_crc
        (proto.screen_crc of screen_lines), screen_breathe, screen_ttl_ms, own_mode "normal" | "cat" | "m3_needs_mac",
        oled_hw, drawn_crc / drawn_count (the text CRC of the last frame the screen task sent over I2C; None / 0
        without a screen), rgb_source "host" | "own" | "recording" | "error", rgb_mode, rgb_target [r, g, b] (after
        the cap), rgb_shown [r, g, b] (last written to the LED), rgb_ttl_ms, take_state, take_state_name,
        button_pressed (debounced), button_raw, gestures (since boot), last_gesture, uptime_ms, text_crc_ok,
        seq, rtt_us."""
        if self.info is not None and not ({"btn", "oled", "rgb"} & self.info.get("cap", set())):
            raise LinkError(f"this firmware has no board state (INFO has no cap=; ver {self.info.get('ver')})")
        return self._board_request(T.BOARD_QUERY, proto.board_query, timeout)

    def spk_ctrl(self, cmd: str, gain: Optional[int] = None, timeout: float = 1.0) -> dict:
        """The board's speaker stream (firmware 0.7.0 stage 2, cap "spk"): cmd "start" | "stop" | "flush" | "gain"
        (also "query"); gain 0..100 (with any cmd; "gain" needs it). The board boots at gain 0 and keeps the gain
        across start / stop. start: open, counters reset, ring empty; stop: closed, empty, a 3 ms fade; flush: empty
        now. Returns the board's SPK_STATE answer: the spk event dict (see events()) with reply = True."""
        self._need_cap("spk")
        if cmd not in proto.SPKC_BY_NAME:
            raise ValueError(f"cmd must be one of {sorted(proto.SPKC_BY_NAME)}, not {cmd!r}")
        if cmd == "gain" and gain is None:
            raise ValueError("spk_ctrl('gain') needs gain=0..100")
        fr, dt = self._request(T.SPK_CTRL, lambda s: proto.spk_ctrl(s, cmd, gain), T.SPK_STATE, timeout)
        d = proto.decode_spk_state(fr.payload)
        d["seq"], d["rtt_us"] = fr.seq, dt * 1e6
        return d

    def spk_write(self, samples) -> int:
        """Send int16 mono samples at info["spk_fs"] (a numpy array or any sequence; floats are rounded and
        clipped) to the open stream, in SPK_DATA frames of 256 samples, in one write. Returns the samples sent.
        The board counts and CRCs them as received, before its gain."""
        self._need_cap("spk")
        seq = self._seq[T.SPK_DATA]
        frames = proto.spk_frames(seq, samples)
        self._seq[T.SPK_DATA] = (seq + len(frames)) & 0xFF
        if frames:
            self.send(b"".join(frames))
            self.tx_frames += len(frames) - 1
        import numpy as np
        return int(np.asarray(samples).size)

    def events(self) -> list:
        """Take (and remove) the events collected since the last call, oldest first. Every item has "event" in
        {"button", "spk", "live_note", "take"} and a "kind":
          button     {kind: "button", event, gesture: "single"|"double"|"triple"|"long"|"many", immediate,
                      host_present, acted, t_ms, clicks, take_state, take_state_name, seq, rx_time}
          live_note  today's LIVE_NOTE dict (kind = the integer 1..4, kind_name, midi, vel, flags, take, t_ms, ...)
          take       today's TAKE_STATE dict (link.take_states) with kind = "take"
          spk        {kind: "spk", event, level_ms (float: samples in the ring now, in ms at spk_fs), played (samples
                      the I2S output took from the ring since start; monotonic, not reset by flush, underrun silence
                      not counted), underruns (dry spells while open, primed and not muted, each counted once),
                      muted (a take records: the ring is held), gain, open, and level, rx_samples, rx_frames, crc
                      (CRC-32 of the int16 LE bytes received since start), peak, overflow, seq_gaps, refused,
                      rx_pending / rx_pending_ms (bytes still in the board's USB buffer: add to the level), out_short,
                      ring_ms, fs, primed, out, orphaned, reply, dev_ms, seq, rx_time} every 50 ms while open
        This queue is separate: live_drain() and link.take_states still see every frame."""
        out = []
        while True:
            try:
                out.append(self._events.popleft())
            except IndexError:
                return out

    def sim_gesture(self, gesture: str, settle: bool = True) -> None:
        """Simulator only (board_sim --live): press the simulated button as a person would for one gesture
        ("single", "double", "triple", "long", "many" = 5 clicks): 80 ms presses 150 ms apart, a 1 s hold for long.
        settle: then wait the 400 ms the board waits after the last release (plus a margin), so the gesture has fired."""
        n = {"single": 1, "double": 2, "triple": 3, "many": 5}.get(gesture)
        if gesture == "long":
            self.sim_button(True)
            time.sleep(1.0)
            self.sim_button(False)
        elif n:
            for k in range(n):
                self.sim_button(True)
                time.sleep(0.08)
                self.sim_button(False)
                if k + 1 < n:
                    time.sleep(0.15)
        else:
            raise ValueError(f"unknown gesture {gesture!r}")
        if settle:
            time.sleep(0.55)

    def live_clear(self) -> None:
        """Forget the collected live frames."""
        self.live_notes.clear()
        self.live_states.clear()
        self.mic_hops.clear()

    def live_drain(self) -> dict:
        """Take (and remove) everything collected so far: {'notes': [...], 'states': [...], 'hops': [...]}."""
        out = {"notes": [], "states": [], "hops": []}
        for key, dq in (("notes", self.live_notes), ("states", self.live_states), ("hops", self.mic_hops)):
            while True:
                try:
                    out[key].append(dq.popleft())
                except IndexError:
                    break
        return out

    def stats(self) -> dict:
        s = self.parser.stats
        return {"kind": self.kind, "port": self.port, "rx_frames": self.rx_frames, "tx_frames": self.tx_frames,
                "bad_checksum": s.bad_checksum, "bad_header": s.bad_header, "bytes_skipped": s.bytes_skipped,
                "stale_drops": s.stale_drops, "error": self.error}
