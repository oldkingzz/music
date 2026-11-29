// The status screen of sketch duet_live (firmware 0.6.0): a 128 x 64 SSD1306 OLED, if one answers on I2C at boot.
// Portable C++ (no Arduino, no Adafruit): this file only decides WHAT to draw. The sketch copies a ScreenState
// from the LiveChain under its lock (screen_snapshot), lets go of the lock, turns it into a ScreenDraw
// (screen_describe) and draws that with the Adafruit library only when it differs from the last one drawn.
//
// The drawing is a few text lines in the library's default 5x7 font (one character = 6 x 8 pixels at size 1,
// 6s x 8s at size s), each with its top-left corner, plus one filled dot (the recording light). ASCII only.
//
// 0.7.0 (VERIFY_CONTRACT.md 2.2 / 2.3): the board's own screen names the module in the contract's short words, and
// the Mac may put 4 lines of its own text on the screen (OLED_TEXT) with a time-to-live:
//   Mac's text      4 lines at size 1 (y 0, 12, 24, 36), and with the breathe flag a slow breathing dot at the
//                   bottom (the board animates it; the Mac sends no frames for it)
//   idle, no take   "Duet" (big), "1x = record"
//   recording       dot, "M1 REC", elapsed m:ss, the note heard now ("A4", or "--")
//   playing         "M1 PLAY" (after a recording) or "M2 PLAY" (the double click's replay without a Mac),
//                   "m:ss/m:ss" (position / length on the played timeline) with the settings when they are not
//                   0 / 100 % ("-2 st 75%") on the right of the same row, "you A4", "duet F4"
//   idle, take kept "READY", "12 notes", "2x = replay" (no Mac) or "1x = record" (a Mac is present); the title is
//                   "M1 kept" when the last recording was abortive and this take survived it (TR_KEPT)
//   live (LIVE_CTRL listen or sing)   "LIVE", the note heard now
//   cat (long press, no Mac)          "CAT" and a slow breathing dot (no clock: the board has none)
//   triple click, no Mac              "M3", "needs Mac" for SCREEN_M3_MS
// // Note names are the Mac's (host/duet_host/audio_notes.py PC_NAMES): C C# D Eb E F F# G Ab A Bb B, octave
// = midi / 12 - 1 (60 = C4).
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "duet_protocol.h"

namespace duet {

class LiveChain;

static const int SCREEN_W = 128, SCREEN_H = 64;
static const int SCREEN_CHAR_W = 6, SCREEN_CHAR_H = 8;  // default font at size 1, spacing included
static const int SCREEN_MAX_LINES = 6;
static const int SCREEN_LINE_CHARS = 21;  // 128 / 6
static const uint32_t SCREEN_M3_MS = 3000;   // how long "M3 needs Mac" stays
static_assert(SCREEN_LINE_CHARS == OLED_LINE_CHARS && SCREEN_MAX_LINES >= OLED_LINES, "the Mac's lines fit the screen");

enum : uint8_t {
  SCR_IDLE = 0,       // no take kept
  SCR_READY = 1,      // idle, a take is kept
  SCR_RECORDING = 2,
  SCR_PLAYING = 3,
  SCR_LIVE = 4,       // LIVE_CTRL listening or singing
};

// What the screen shows, copied from the chain under its lock. Plain fields only.
struct ScreenState {
  uint8_t mode;       // SCR_*
  uint32_t pos_ms;    // recording: elapsed; playing: position on the played timeline
  uint32_t dur_ms;    // playing: length on the played timeline
  int heard;          // recording / live: the note heard now, -1 = none
  int melody;         // playing: her melody note sounding now (transposed), -1 = none
  int harmony;        // playing: Duet's note sounding now (transposed), -1 = none
  int transpose;      // playing: semitones in force
  int tempo;          // playing: percent in force
  int notes;          // ready: notes in the kept take
  // 0.7.0
  bool host;          // the Mac's text is in force (OLED_TEXT within its time-to-live)
  char host_line[OLED_LINES][OLED_LINE_CHARS + 1];
  bool breathe;       // the Mac's text: draw the breathing dot
  uint8_t own_mode;   // OWN_* (protocol): the board's own quiet screen (cat) or the "M3 needs Mac" note
  uint8_t play_module;  // playing: 1 = after a recording (or the Mac's TAKE_CTRL), 2 = the double click's replay
  bool host_present;  // a Mac sends HOST_BEAT (changes the hint on the READY screen)
  uint32_t now_ms;    // the chain's clock: the breathing phase
  bool kept;          // ready: the last recording was abortive and the previous take was kept (title "M1 kept")
};

struct ScreenLine {
  uint8_t x, y, size;                 // top-left corner in pixels, text size (1 = 6 x 8 per character)
  char text[SCREEN_LINE_CHARS + 1];   // ASCII, NUL-terminated
};

struct ScreenDraw {
  int n;                              // lines used
  ScreenLine line[SCREEN_MAX_LINES];
  bool dot;                           // a filled circle at (dot_x, dot_y), radius dot_r
  uint8_t dot_x, dot_y, dot_r;
};

// A plain idle state (SCR_IDLE, nothing heard, settings 0 / 100).
ScreenState screen_state_idle();
// The chain's state now. Field copies only; call it under the same lock as the rest of the chain.
void screen_snapshot(const LiveChain& chain, ScreenState* s);
// What to draw for s. Pure: the same state gives an equal description.
void screen_describe(const ScreenState& s, ScreenDraw* d);
bool screen_equal(const ScreenDraw& a, const ScreenDraw& b);
// The text of d: its lines joined by '\n' (no NUL), at most cap - 1 characters plus a NUL. Returns the length.
size_t screen_text(const ScreenDraw& d, char* out, size_t cap);
// CRC-32 (zlib) of screen_text(d): what BOARD_STATE reports as screen_crc / drawn_crc.
uint32_t screen_text_crc(const ScreenDraw& d);
// A triangle between r_min and r_max over period_ms (whole pixels): the breathing dot's radius at now_ms.
int screen_breathe_r(uint32_t now_ms, uint32_t period_ms, int r_min, int r_max);

// "A4", "C#4", "Bb-1"; "--" for a note outside 0..127. Returns out.
const char* screen_note_name(int midi, char* out, size_t cap);
// m:ss of a time in ms, rounded down to the second ("0:00", "1:05", "12:00"). Returns out.
const char* screen_mmss(uint32_t ms, char* out, size_t cap);
// The playback settings that are not the default, e.g. "-2 st 75%", "+12 st", "150%"; "" for 0 / 100. Returns out.
const char* screen_settings(int transpose, int tempo, char* out, size_t cap);

}  // namespace duet
