// Duet USB framed protocol, version 2. Portable C++: no Arduino/ESP dependencies, so the same file runs on
// the board, in the Mac simulator (host_tests/board_sim.cpp) and in the host unit tests.
//
// Frame: A5 5A | type u8 | seq u8 | len u16 LE | payload[len] | sum u8
// sum = (type + seq + len_lo + len_hi + sum(payload)) mod 256
//
// Version 1 is the table in duet_v0/docs/PLAN.md (audio, servo, LED, ping, status). Version 2 keeps every
// version-1 type code and length, and adds the note path (HELLO/INFO, CONFIG/CONFIG_ACK, NOTE_IN/NOTE_OUT),
// text logs and AUDIO_CTRL. Types with a variable length are new in version 2.
// Added within version 2 (2026-11-21): AUDIO_QUERY / AUDIO_STATS, the audio counters. A firmware without audio
// (sketch 1) parses AUDIO_QUERY and ignores it, so the host sees no reply.
// Added within version 2 (2026-11-22): the live chain of sketch duet_live (LIVE_CTRL, SYNTH_NOTE, LIVE_NOTE,
// LIVE_STATE, MIC_HOP). Purely additive; a firmware without the live chain parses them and ignores them.
// Added within version 2 (2026-11-22, firmware 0.4.0): the take mode of sketch duet_live (TAKE_CTRL, TAKE_STATE)
// and SIM_BUTTON (the simulator's stand-in for the board's button). Purely additive.
// Extended within version 2 (firmware 0.5.0, INFO take=2): TAKE_CTRL may carry 2 more bytes (transpose, tempo of
// the playback) and TAKE_STATE carries 2 more bytes (the same settings). Both old lengths still parse.
// Added within version 2 (2026-11-28, firmware 0.7.0, INFO cap=...): HOST_BEAT, OLED_TEXT, RGB, BOARD_QUERY
// (host->dev), GESTURE, BOARD_STATE (dev->host). Purely additive; an older firmware drops them as bad headers.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace duet {

enum : uint8_t {
  SYNC0 = 0xA5,
  SYNC1 = 0x5A,
  // ---- version 1 (unchanged)
  T_MIC_AUDIO = 0x01,   // dev->host 240 x int16
  T_SPK_AUDIO = 0x02,   // host->dev 240 x int16
  T_SERVO = 0x10,       // host->dev angle u8, speed u8
  T_LED = 0x11,         // host->dev state u8 (0 off, 1 on, 2 blink)
  T_PING = 0x12,        // host->dev u32 host us
  T_STATUS = 0x20,      // dev->host spk_frames u8, mic_overruns u16, spk_underruns u16
  T_DIAG = 0x21,        // dev->host 8 x u16 (optional)
  T_PONG = 0x22,        // dev->host u32 echoed, u32 device micros
  // ---- version 2 (new)
  T_HELLO = 0x13,       // host->dev empty. The device answers INFO.
  T_CONFIG = 0x14,      // host->dev plugin u8, tonic u8, M u8, flags u8, K u16, n_pos u16, pos[n_pos] u8
  T_NOTE_IN = 0x15,     // host->dev i u16, midi u8, flags u8 (bit0: prev_dur valid), onset f32, prev_dur f32
  T_AUDIO_CTRL = 0x16,  // host->dev flags u8 (bit0: send MIC_AUDIO, bit1: play SPK_AUDIO). Audio sketch only.
  T_AUDIO_QUERY = 0x17, // host->dev empty. The audio sketch (and the simulator) answer AUDIO_STATS, same seq.
  T_INFO = 0x23,        // dev->host ASCII "key=value;key=value", 1..240 bytes
  T_NOTE_OUT = 0x24,    // dev->host i u16, midi i8 (-1 = silent), status u8, compute_us u32
  T_LOG = 0x25,         // dev->host ASCII text, 1..240 bytes
  T_CONFIG_ACK = 0x26,  // dev->host status u8 (0 = ok), plugin u8, n_pos u16 (accepted)
  T_AUDIO_STATS = 0x27, // dev->host AUDIO_STATS_LEN bytes, layout below. Answers AUDIO_QUERY (same seq).
  // ---- version 2, live chain (2026-11-22, sketch duet_live; layouts below)
  T_LIVE_CTRL = 0x18,   // host->dev flags u8, volume u8, bpm u8, reserved u8. Answered by LIVE_STATE (same seq, LS_REPLY)
  T_SYNTH_NOTE = 0x19,  // host->dev midi u8, vel u8 (0 = note off). No reply.
  T_LIVE_NOTE = 0x28,   // dev->host LIVE_NOTE_LEN bytes: one heard / sung note event
  T_LIVE_STATE = 0x29,  // dev->host LIVE_STATE_LEN bytes: state of the live chain
  T_MIC_HOP = 0x2A,     // dev->host 256 x int16: one hop of what the pitch tracker got (LC_MONITOR only)
  // ---- version 2, take mode (2026-11-22, sketch duet_live 0.4.0; layouts below)
  T_TAKE_CTRL = 0x1A,   // host->dev cmd u8, flags u8, volume u8, bpm u8 [, transpose i8, tempo u8 (0.5.0)].
                        // Answered by TAKE_STATE (same seq, TF_REPLY)
  T_SIM_BUTTON = 0x1B,  // host->sim pressed u8 (1 = held down, 0 = released). Only board_sim --live acts on it;
                        // the board has a real button and ignores this frame.
  T_TAKE_STATE = 0x2B,  // dev->host TAKE_STATE_LEN bytes: state of the take
  // ---- version 2, the board joins in (firmware 0.7.0, VERIFY_CONTRACT.md; INFO cap=..., layouts below)
  T_HOST_BEAT = 0x1C,   // host->dev empty: "a Mac manages this board". No reply. Present = one within HOST_PRESENT_MS
  T_OLED_TEXT = 0x1D,   // host->dev OLED_TEXT_LEN bytes: 4 lines of text for the screen, breathe flag, time-to-live.
                        // Answered by BOARD_STATE (same seq)
  T_RGB = 0x1E,         // host->dev RGB_LEN bytes: colour, mode, time-to-live. Answered by BOARD_STATE (same seq)
  T_BOARD_QUERY = 0x1F, // host->dev empty. Answered by BOARD_STATE (same seq)
  T_GESTURE = 0x2C,     // dev->host GESTURE_LEN bytes: one button gesture (own seq)
  T_BOARD_STATE = 0x2D, // dev->host BOARD_STATE_FIXED..BOARD_STATE_MAX bytes: screen, light, presence, button
  // ---- version 2, the speaker stream (firmware 0.7.0 stage 2, INFO cap with s, spk_fs; layouts below)
  T_SPK_CTRL = 0x30,    // host->dev cmd u8 (SC_*), gain u8 (0..100, 0xFF = leave). Answered by SPK_STATE (same seq)
  T_SPK_DATA = 0x31,    // host->dev 2..512 bytes: mono int16 LE at spk_fs (up to 256 samples). seq +1 per frame
  T_SPK_STATE = 0x2E,   // dev->host SPK_STATE_LEN bytes: the stream's counters (every SPK_REPORT_MS while open)
};

static const uint8_t PROTO_VERSION = 2;
static const size_t HEADER_LEN = 6;       // sync(2) type seq len(2)
static const size_t MAX_TEXT = 240;       // INFO and LOG payload cap
static const size_t CONFIG_HEADER_LEN = 8;
static const size_t MAX_POS = 1000;       // beats of bar-position table a CONFIG may carry
static const size_t MAX_PAYLOAD = CONFIG_HEADER_LEN + MAX_POS;  // 1008, the largest legal payload
static const size_t MAX_FRAME = HEADER_LEN + MAX_PAYLOAD + 1;

static const uint16_t NOTE_IN_LEN = 12;
static const uint16_t NOTE_OUT_LEN = 8;
static const uint16_t CONFIG_ACK_LEN = 4;
static const uint16_t AUDIO_STATS_LEN = 48;

// AUDIO_STATS payload (little-endian). Counters are u32 since boot and wrap.
//   0  mode u8          AUDIO_MODE_*: 1 = real I2S hardware, 2 = stand-in (no audio hardware driven)
//   1  flags u8         AS_MIC_ON | AS_SPK_ON (the AUDIO_CTRL gates) | AS_RUNNING (audio started) |
//                       AS_SPK_SUMS (spk_silent, spk_crc, spk_peak are kept; the stand-in speaker keeps them)
//   2  spk_level u8     frames waiting in the speaker jitter buffer
//   3  spk_state u8     jitter buffer: 0 = priming, 1 = playing
//   4  mic_sent u32     MIC_AUDIO frames written to the host
//   8  mic_dropped u32  mic frames lost on the device (queue full, USB buffer full, read errors, DMA overflows)
//  12  spk_rx u32       SPK_AUDIO frames put into the jitter buffer
//  16  spk_played u32   audio frames taken out of the jitter buffer and played
//  20  spk_silent u32   silent frames played (jitter buffer priming or empty)
//  24  spk_underruns u32  jitter buffer underruns
//  28  spk_dropped u32  SPK_AUDIO frames not played: ring full, latency trim, or arrived with the gate off
//  32  spk_seq_gaps u32 SPK_AUDIO seq discontinuities
//  36  spk_crc u32      CRC-32 (zlib) of the int16 LE bytes of every sample of every played audio frame
//  40  spk_peak u16     max |sample| of the played audio frames
//  42  reserved u16     0
//  44  dev_us u32       device clock when the reply was made
enum : uint8_t { AUDIO_MODE_NONE = 0, AUDIO_MODE_I2S = 1, AUDIO_MODE_STANDIN = 2 };
enum : uint8_t { AS_MIC_ON = 0x01, AS_SPK_ON = 0x02, AS_RUNNING = 0x04, AS_SPK_SUMS = 0x08 };

struct AudioStats {
  uint8_t mode, flags, spk_level, spk_state;
  uint32_t mic_sent, mic_dropped, spk_rx, spk_played, spk_silent, spk_underruns, spk_dropped, spk_seq_gaps;
  uint32_t spk_crc;
  uint16_t spk_peak;
  uint32_t dev_us;
};
void pack_audio_stats(const AudioStats& s, uint8_t* out);  // out has AUDIO_STATS_LEN bytes
bool parse_audio_stats(const uint8_t* p, uint16_t len, AudioStats* s);

// ------------------------------------------------------------------ live chain (sketch duet_live)
// LIVE_CTRL  host->dev, 4 bytes: flags u8 (LC_*), volume u8 (0..100 % of the synth's 0.35 cap; > 100 = 100),
//            bpm u8 (only to turn seconds into beats for the plug-in; 0 = 120), reserved u8 (0).
//            The device answers LIVE_STATE with the same seq and LS_REPLY set.
// SYNTH_NOTE host->dev, 2 bytes: midi u8, vel u8 (0 = off). Ignored unless SING is on. Reported as a SUNG event
//            with LN_FROM_HOST.
// LIVE_NOTE  dev->host, 8 bytes: kind u8 (LN_*), midi u8, vel u8, flags u8 (LN_FAKE | LN_FROM_HOST),
//            t_ms u32 (hops since LISTEN went on x 16; 0 when LISTEN is off). seq: own counter, 0 at each
//            rising edge of LISTEN.
// LIVE_STATE dev->host, 24 bytes:
//    0 flags u8 (LS_*)   1 volume u8   2 heard i8 (-1 none)   3 sung i8 (-1 none)   4 freq f32 (Hz, 0 unvoiced)
//    8 conf u8 (0..100)  9 level i8 (dB, -100..0)  10 cents i8 (-50..50)  11 reserved u8
//   12 hops u32  16 heard_n u16  18 sung_n u16  20 spk_blocks u32
//   Sent every LIVE_STATE_EVERY hops while LISTEN is on (own seq, LS_REPLY clear) and as the LIVE_CTRL answer.
// MIC_HOP    dev->host, 512 bytes: 256 int16 LE, the hop as the tracker got it before its DC filter.
//            seq +1 per hop, 0 at each rising edge of LISTEN. LC_MONITOR only.
static const uint16_t LIVE_CTRL_LEN = 4;
static const uint16_t SYNTH_NOTE_LEN = 2;
static const uint16_t LIVE_NOTE_LEN = 8;
static const uint16_t LIVE_STATE_LEN = 24;
static const uint16_t MIC_HOP_SAMPLES = 256;
static const uint16_t MIC_HOP_LEN = 2 * MIC_HOP_SAMPLES;  // 512
static const uint32_t LIVE_STATE_EVERY = 6;                // hops (96 ms)
static const uint32_t LIVE_HOP_MS = 16;                    // 256 samples at 16 kHz
// The largest payload a device sends (MIC_HOP). Engine's transmit buffer is sized for it.
static const uint16_t MAX_DEVICE_PAYLOAD = MIC_HOP_LEN;

enum : uint8_t { LC_LISTEN = 0x01, LC_SING = 0x02, LC_FAKE = 0x04, LC_MONITOR = 0x08, LC_KNOWN = 0x0F };
enum : uint8_t { LN_HEARD_ON = 1, LN_HEARD_OFF = 2, LN_SUNG_ON = 3, LN_SUNG_OFF = 4 };
enum : uint8_t { LN_FAKE = 0x01, LN_FROM_HOST = 0x02 };
enum : uint8_t {
  LS_LISTEN = 0x01, LS_SING = 0x02, LS_FAKE = 0x04, LS_MONITOR = 0x08,
  LS_MIC_UP = 0x10, LS_SPK_UP = 0x20, LS_ERROR = 0x40, LS_REPLY = 0x80,
};

struct LiveCtrl {
  uint8_t flags, volume, bpm;
  // byte 3 (was reserved, 0): the live guard. 0 = off (0.7.0 behaviour). N = while listening to the real microphone
  // outside a take, a note whose frame is quieter than -N dB full scale is not reported and not answered: the
  // board's own speaker (measured -39..-45 dB in the microphone at volume 15..25) stays below it, a close voice above.
  uint8_t guard = 0;
};
struct LiveNote {
  uint8_t kind, midi, vel, flags;
  uint32_t t_ms;
};
struct LiveState {
  uint8_t flags, volume;
  int8_t heard, sung;
  float freq;
  uint8_t conf;
  int8_t level, cents;
  uint32_t hops;
  uint16_t heard_n, sung_n;
  uint32_t spk_blocks;
};
// ------------------------------------------------------------------ take mode (sketch duet_live 0.4.0; 0.5.0)
// Record her notes with the microphone (speaker off), clean them (the team's cleanRecording), run the plug-in over
// them, then play melody and harmony on the speaker (microphone off). The board's button does the same.
// TAKE_CTRL  host->dev, 4 or 6 bytes:
//              0 cmd u8 (TK_CMD_*)   1 flags u8 (TK_*)   2 volume u8 (0..100 as in LIVE_CTRL)   3 bpm u8 (0 = 120)
//              4 transpose i8 (semitones, clamped to -12..+12)   5 tempo u8 (percent, clamped to 50..200)
//            Bytes 4-5 are new in firmware 0.5.0 (INFO take=2); a 4-byte payload means transpose 0, tempo 100.
//            A firmware before 0.5.0 accepts only the 4-byte payload (it drops a 6-byte one as a bad header).
//            The device answers TAKE_STATE with the same seq and TF_REPLY.
//            flags of cmd START: TK_FAKE (record the built-in fake melody), and the TK_MELODY / TK_HARMONY of the
//            playback that follows; of cmd PLAY: TK_MELODY / TK_HARMONY. volume, bpm, transpose and tempo are taken
//            by START and PLAY only (QUERY / STOP / STOP_PLAY / STOP_PLAYBACK leave them as they are); they stay
//            in force for later playbacks, including the button's (boot: transpose 0, tempo 100). transpose and
//            tempo act on the playback only (duet_take.h, "the playback settings").
// TAKE_STATE dev->host, 18 bytes (16 before firmware 0.5.0; a host accepts both, 16 = transpose 0, tempo 100):
//              0 state u8 (TS_*)   1 result u8 (TR_*)   2 flags u8 (TK_* in force | TF_BUTTON | TF_REPLY)
//              3 volume u8   4 notes u16 (after cleaning; while recording: raw notes so far)   6 raw_notes u16
//              8 pos_ms u32 (recording: time since the start; playing: playback position on the PLAYED timeline,
//                (recorded ms * 100 / tempo); idle: 0)
//             12 dur_ms u32 (recording: = pos_ms; otherwise the take's length on the played timeline: time of its
//                last note off * 100 / tempo, with the tempo in force)
//             16 transpose i8   17 tempo u8 (the settings in force: of the running playback, else the next one's)
//            Sent as the answer, at every state change (TF_BUTTON when the button caused it), every 6 hops while
//            recording and every 9 speaker blocks (~104 ms) while playing.
// While recording, her notes go out as LIVE_NOTE HEARD_ON / HEARD_OFF with LN_TAKE (and LN_FAKE for TK_FAKE).
// During playback every played note goes out as LIVE_NOTE with LN_TAKE: HEARD_ON / OFF for her melody,
// SUNG_ON / OFF for Duet's harmony, midi = the played (transposed) note, t_ms = the played time of the note.
// SIM_BUTTON host->sim, 1 byte: the level of the simulated button (1 = pressed). Simulator only.
static const uint16_t TAKE_CTRL_LEN = 6;      // firmware 0.5.0
static const uint16_t TAKE_CTRL_LEN_V1 = 4;   // before 0.5.0 (still accepted: transpose 0, tempo 100)
static const uint16_t TAKE_STATE_LEN = 18;     // firmware 0.5.0
static const uint16_t TAKE_STATE_LEN_V1 = 16;  // before 0.5.0 (still parsed: transpose 0, tempo 100)
static const uint16_t SIM_BUTTON_LEN = 1;
enum : uint8_t {
  TK_CMD_QUERY = 0, TK_CMD_START = 1, TK_CMD_STOP_PLAY = 2, TK_CMD_PLAY = 3, TK_CMD_STOP_PLAYBACK = 4,
  TK_CMD_STOP = 5,  // stop recording without playing
  TK_CMD_SETTINGS = 6,  // 0.7.0: set the playback volume, transpose and tempo only (any state; the take, the
                        // recording and a running playback are not touched; the volume acts at once on a playback)
};
enum : uint8_t { TK_FAKE = 0x01, TK_MELODY = 0x02, TK_HARMONY = 0x04, TK_KNOWN = 0x07 };
enum : uint8_t { TF_BUTTON = 0x40, TF_REPLY = 0x80 };
enum : uint8_t { TS_IDLE = 0, TS_RECORDING = 1, TS_PLAYING = 2 };
enum : uint8_t {
  TR_NONE = 0, TR_OK = 1, TR_NO_NOTES = 2, TR_FULL = 3, TR_REFUSED = 4, TR_SPK_FAILED = 5, TR_MIC_FAILED = 6,
  TR_KEPT = 7,  // 0.7.0: the recording was abortive (no note, shorter than TK_KEEP_MS): the previous take is current
};
static const uint8_t LN_TAKE = 0x08;  // LIVE_NOTE flag: the event belongs to a take (recording or playback)

struct TakeCtrl {
  uint8_t cmd, flags, volume, bpm;
  int8_t transpose;  // raw from the wire (the chain clamps)
  uint8_t tempo;
};
struct TakeState {
  uint8_t state, result, flags, volume;
  uint16_t notes, raw_notes;
  uint32_t pos_ms, dur_ms;
  int8_t transpose;
  uint8_t tempo;
};
void pack_take_ctrl(const TakeCtrl& c, uint8_t* out);  // TAKE_CTRL_LEN bytes
// len TAKE_CTRL_LEN_V1 (transpose 0, tempo 100) or TAKE_CTRL_LEN; any other length -> false.
bool parse_take_ctrl(const uint8_t* p, uint16_t len, TakeCtrl* c);
void pack_take_state(const TakeState& s, uint8_t* out);  // TAKE_STATE_LEN bytes
// len TAKE_STATE_LEN_V1 (transpose 0, tempo 100) or TAKE_STATE_LEN; any other length -> false.
bool parse_take_state(const uint8_t* p, uint16_t len, TakeState* s);

// ------------------------------------------------------------------ the board joins in (firmware 0.7.0)
// INFO cap=<letters>: b = GESTURE events and HOST_BEAT, o = OLED_TEXT, r = RGB (BOARD_QUERY comes with any of them),
// s = the speaker stream (stage 2). A firmware without cap= has none of these; it drops the frames as bad headers.
// HOST_BEAT  host->dev, empty. The Mac is "present" while one arrived within HOST_PRESENT_MS.
// OLED_TEXT  host->dev, 87 bytes: 0 flags u8 (OT_BREATHE)  1 ttl_ds u16 (time-to-live in 0.1 s; 0 = hand the screen
//            back to the board now)  3 four lines of OLED_LINE_CHARS bytes each, ASCII, NUL-padded (a NUL ends a line;
//            any byte outside 0x20..0x7E is shown as '?'). The board answers BOARD_STATE with the same seq.
// RGB        host->dev, 6 bytes: r u8, g u8, b u8 (0..255; the board scales them to its brightness cap RGB_CAP),
//            mode u8 (RGB_OFF / RGB_STEADY / RGB_BREATHE), ttl_ds u16 (0.1 s; 0 = hand the light back now).
//            Recording and I2S errors keep their colours over the Mac's. Answered by BOARD_STATE (same seq).
// GESTURE    dev->host, 8 bytes: 0 gesture u8 (G_* of duet_gesture.h: 1 single, 2 double, 3 triple, 4 long, 5 many)
//            1 flags u8 (GF_*)  2 clicks u8  3 take_state u8 (TS_*, after the board acted)  4 t_ms u32 (board clock).
//            seq: own counter +1 per gesture. Sent for every gesture, whoever acts on it.
// BOARD_STATE dev->host, 44 + text bytes (the answer to BOARD_QUERY, OLED_TEXT and RGB; same seq):
//    0 flags u8 (BF_*)   1 own_mode u8 (OWN_*)   2 take_state u8   3 rgb_src u8 (RGBS_*)   4 rgb_mode u8 (RGB_*)
//    5 target r, g, b u8 (the Mac's colour after the cap while it is in force, else the board's own colour)
//    8 shown r, g, b u8 (the value last written to the LED)   11 last_gesture u8 (G_*, 0 = none yet)
//   12 screen_crc u32 (CRC-32 of the text below)   16 drawn_crc u32 (the text CRC of the frame the screen task last
//      sent over I2C; 0 without a screen)   20 drawn_count u32 (frames drawn since boot)
//   24 screen_ttl_ms u32 (0 = the board's own screen)   28 rgb_ttl_ms u32 (0 = own colour)
//   32 beat_age_ms u32 (since the last HOST_BEAT; 0xFFFFFFFF = never)   36 gestures u16 (since boot)
//   38 n_lines u8   39 reserved u8   40 uptime_ms u32
//   44 text: the lines on the screen now (the board's own or the Mac's), joined by '\n', ASCII, no NUL
enum : uint8_t { OT_BREATHE = 0x01 };
enum : uint8_t { RGB_OFF = 0, RGB_STEADY = 1, RGB_BREATHE = 2 };
enum : uint8_t { GF_IMMEDIATE = 0x01, GF_HOST_PRESENT = 0x02, GF_ACTED = 0x04, GF_KEPT = 0x08 };
// GF_KEPT: this gesture stopped an abortive recording and the previous take is still the current one (TR_KEPT).
enum : uint8_t {
  BF_HOST_PRESENT = 0x01, BF_SCREEN_HOST = 0x02, BF_BREATHE = 0x04, BF_OLED_HW = 0x08, BF_BTN_PRESSED = 0x10,
  BF_BTN_RAW = 0x20, BF_BEAT_SEEN = 0x40,
};
enum : uint8_t { OWN_NORMAL = 0, OWN_CAT = 1, OWN_M3 = 2 };
enum : uint8_t { RGBS_OWN = 0, RGBS_HOST = 1, RGBS_RECORDING = 2, RGBS_ERROR = 3 };
static const uint16_t OLED_LINES = 4;
static const uint16_t OLED_LINE_CHARS = 21;
static const uint16_t OLED_TEXT_LEN = 3 + OLED_LINES * OLED_LINE_CHARS;  // 87
static const uint16_t RGB_LEN = 6;
static const uint16_t GESTURE_LEN = 8;
static const uint16_t BOARD_STATE_FIXED = 44;
static const uint16_t BOARD_STATE_TEXT_MAX = 6 * 22;  // up to 6 screen lines of 21 characters and their '\n'
static const uint16_t BOARD_STATE_MAX = BOARD_STATE_FIXED + BOARD_STATE_TEXT_MAX;
static const uint32_t HOST_PRESENT_MS = 3000;
static const uint8_t RGB_CAP = 24;  // the brightest value any LED channel is driven with (as 0.6.1's colours)

struct OledText {
  uint8_t flags;
  uint16_t ttl_ds;
  char line[OLED_LINES][OLED_LINE_CHARS + 1];  // sanitised, NUL-terminated
};
struct RgbCmd {
  uint8_t r, g, b, mode;
  uint16_t ttl_ds;
};
struct GestureMsg {
  uint8_t gesture, flags, clicks, take_state;
  uint32_t t_ms;
};
struct BoardState {
  uint8_t flags, own_mode, take_state, rgb_src, rgb_mode;
  uint8_t target[3], shown[3];
  uint8_t last_gesture;
  uint32_t screen_crc, drawn_crc, drawn_count, screen_ttl_ms, rgb_ttl_ms, beat_age_ms;
  uint16_t gestures;
  uint8_t n_lines;
  uint32_t uptime_ms;
  uint16_t text_len;
  char text[BOARD_STATE_TEXT_MAX + 1];
};
// ------------------------------------------------------------------ the speaker stream (firmware 0.7.0 stage 2)
// SPK_CTRL   host->dev, 2 bytes: cmd u8 (SPKC_QUERY 0, SPKC_START 1, SPKC_STOP 2, SPKC_FLUSH 3, SPKC_GAIN 4),
//            gain u8 (0..100, applied with any cmd; 0xFF = leave as it is). The board boots at gain 0.
//            start: open, counters reset, ring empty. stop: close, ring empty, the output ramps out (2.9 ms).
//            flush: ring empty now. The answer is SPK_STATE with the same seq and SS_REPLY.
// SPK_DATA   host->dev, 2..512 bytes, even: int16 LE mono samples at spk_fs (INFO). Refused (counted) while closed.
// SPK_STATE  dev->host, 52 bytes (every SPK_REPORT_MS = 50 ms while open, own seq; and the SPK_CTRL answer):
//    0 flags u8 (SS_*)   1 gain u8   2 level_ms u16 (ring level, ms, rounded down)   4 level u32 (samples in the ring)
//    8 rx_samples u32 (received since start)   12 played u32 (taken out of the ring by the I2S output since start,
//      monotonic; underrun silence not counted)   16 underruns u32 (since start)   20 overflow u32 (samples that did
//      not fit in the ring)   24 crc u32 (CRC-32 of the int16 LE bytes of every sample received since start)
//   28 peak u16 (max |sample| received since start)   30 ring_ms u16 (ring capacity)   32 fs u32 (spk_fs)
//   36 rx_frames u32   40 seq_gaps u16   42 refused u16 (frames while closed, odd lengths)
//   44 rx_pending u16 (bytes still in the board's USB receive buffer, not yet in the ring: add them to the level)
//   46 out_short u16 (speaker I2S writes that came back short, since boot)   48 dev_ms u32 (board clock)
// Muted (SS_MUTED) while a take records: the ring is held, nothing is played; the Mac flushes when it ends.
// The stream closes by itself (SS_ORPHANED in the report) when neither HOST_BEAT nor SPK_* came for 3 s.
enum : uint8_t { SPKC_QUERY = 0, SPKC_START = 1, SPKC_STOP = 2, SPKC_FLUSH = 3, SPKC_GAIN = 4 };
enum : uint8_t {
  SS_OPEN = 0x01, SS_MUTED = 0x02, SS_PRIMED = 0x04, SS_OUT = 0x08, SS_ORPHANED = 0x10, SS_REPLY = 0x80,
};
static const uint16_t SPK_CTRL_LEN = 2;
static const uint16_t SPK_DATA_MAX = 512;
static const uint16_t SPK_STATE_LEN = 52;
struct SpkState {
  uint8_t flags, gain;
  uint16_t level_ms;
  uint32_t level, rx_samples, played, underruns, overflow, crc;
  uint16_t peak, ring_ms;
  uint32_t fs, rx_frames;
  uint16_t seq_gaps, refused, rx_pending, out_short;
  uint32_t dev_ms;
};
void pack_spk_state(const SpkState& s, uint8_t* out);  // SPK_STATE_LEN bytes
bool parse_spk_state(const uint8_t* p, uint16_t len, SpkState* s);

void pack_oled_text(const OledText& t, uint8_t* out);         // OLED_TEXT_LEN bytes (lines NUL-padded)
bool parse_oled_text(const uint8_t* p, uint16_t len, OledText* t);  // sanitises: outside 0x20..0x7E -> '?'
void pack_rgb(const RgbCmd& c, uint8_t* out);                 // RGB_LEN bytes
bool parse_rgb(const uint8_t* p, uint16_t len, RgbCmd* c);
void pack_gesture(const GestureMsg& g, uint8_t* out);         // GESTURE_LEN bytes
bool parse_gesture(const uint8_t* p, uint16_t len, GestureMsg* g);
size_t pack_board_state(const BoardState& s, uint8_t* out);   // returns BOARD_STATE_FIXED + text_len
bool parse_board_state(const uint8_t* p, uint16_t len, BoardState* s);

void pack_live_ctrl(const LiveCtrl& c, uint8_t* out);  // LIVE_CTRL_LEN bytes
bool parse_live_ctrl(const uint8_t* p, uint16_t len, LiveCtrl* c);
void pack_live_note(const LiveNote& n, uint8_t* out);  // LIVE_NOTE_LEN bytes
bool parse_live_note(const uint8_t* p, uint16_t len, LiveNote* n);
void pack_live_state(const LiveState& s, uint8_t* out);  // LIVE_STATE_LEN bytes
bool parse_live_state(const uint8_t* p, uint16_t len, LiveState* s);

// Allowed payload length range of a type. Returns false if the type is unknown.
bool len_range(uint8_t type, uint16_t* min_len, uint16_t* max_len);

uint8_t checksum(uint8_t type, uint8_t seq, uint16_t len, const uint8_t* payload);

// Encode one frame into out (capacity >= HEADER_LEN + len + 1). Returns bytes written.
size_t encode(uint8_t type, uint8_t seq, const uint8_t* payload, uint16_t len, uint8_t* out);

struct Frame {
  uint8_t type;
  uint8_t seq;
  uint16_t len;
  const uint8_t* payload;  // valid only during the callback
};

struct ParserStats {
  uint32_t frames_ok;
  uint32_t bad_checksum;
  uint32_t bad_header;     // sync found but unknown type / length outside the type's range
  uint32_t bytes_skipped;  // bytes discarded while hunting for sync
  uint32_t stale_drops;    // partial frames given up after a quiet link (drop_stale)
};

typedef void (*FrameCallback)(const Frame& f, void* ctx);

// Streaming parser with resynchronisation. On any error (bad header, bad checksum) it discards exactly ONE
// byte (the first sync byte) and rescans, so a valid frame that starts inside the bytes of a broken one is
// still found. Unknown types are rejected.
class Parser {
 public:
  Parser();
  void reset();
  // Feed n bytes; cb is called for each complete valid frame.
  void feed(const uint8_t* data, size_t n, FrameCallback cb, void* ctx);
  // Bytes waiting for the rest of a frame.
  size_t pending() const { return n_; }
  // A corrupted header of a variable-length type can announce more bytes than will ever come. When the link
  // has been quiet, call this: it gives up on the first pending byte and rescans what is left.
  void drop_stale(FrameCallback cb, void* ctx);
  const ParserStats& stats() const { return st_; }

 private:
  void process(FrameCallback cb, void* ctx);
  uint8_t buf_[2 * MAX_FRAME];
  size_t n_;
  ParserStats st_;
};

// Little-endian helpers.
static inline void put_u16(uint8_t* p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static inline void put_u32(uint8_t* p, uint32_t v) {
  p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static inline uint16_t get_u16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static inline uint32_t get_u32(const uint8_t* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

}  // namespace duet
