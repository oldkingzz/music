// "Take" mode of sketch duet_live: record her melody, then play it back with Duet's harmony. Not real time: the
// microphone is off while the speaker plays, which is how the team's sketch keeps the speaker out of the
// microphone. Portable C++ (no Arduino): the board, the Mac simulator and the tests run the same code.
//
// Lifted from the team's sketch quantization_code_4 (Xinrui Gao, branch SIgrid of github.com/oldkingzz/music,
// commit ff33e2d):
//   * take_clean() is their cleanRecording() (lines 351-383), line for line on the same event layout;
//   * TakeButton::step() is the top of their uiTask() (lines 1063-1080): the press / long-press / short-press
//     edges from a level sampled about every 10 ms, no debounce, a button held at boot is ignored;
//   * the constants keep their values and their names with a TK_ prefix.
// The state machine that uses those edges (LiveChain::button, duet_live.cpp) follows their switch (recState,
// playState) with these differences: no 3 s countdown and no SD card (the take stays in RAM), the single click
// does nothing (their MIDI-output toggle has no meaning here), and stopping a recording plays it back at once.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace duet {

// ---- their constants (quantization_code_4 lines 88-100), unchanged
constexpr uint32_t TK_MIN_NOTE_MS = 100;    // notes shorter than this are treated as blips and dropped
constexpr uint32_t TK_MERGE_GAP_MS = 120;   // same pitch re-triggered within this gap -> one note
constexpr uint32_t TK_LONG_PRESS_MS = 800;
constexpr int TK_MAX_EVENTS = 4000;         // ~2000 notes; recording auto-stops when full
constexpr uint32_t TK_DOUBLE_CLICK_MS = 450;  // max gap between the two clicks
static_assert(TK_MIN_NOTE_MS == 100 && TK_MERGE_GAP_MS == 120 && TK_LONG_PRESS_MS == 800 &&
                  TK_MAX_EVENTS == 4000 && TK_DOUBLE_CLICK_MS == 450,
              "the team's MIN_NOTE_MS, MERGE_GAP_MS, LONG_PRESS_MS, MAX_EVENTS, DOUBLE_CLICK_MS");
// Ours: a recording stops by itself after this long (theirs ran until the event table was full).
constexpr uint32_t TK_MAX_MS = 120000;
constexpr int TK_MAX_NOTES = TK_MAX_EVENTS / 2;
// Ours (0.7.0): a recording that ends with no note (after cleaning) and lasted less than this is abortive (a fumbled
// double click: two singles, record then stop): the take kept before it stays the current one (TR_KEPT). A longer
// silent recording, or any recording with a note, replaces it as before.
constexpr uint32_t TK_KEEP_MS = 700;

// ---- ours (firmware 0.5.0): the playback settings. Applied only when a take is PLAYED, to her melody and to
// Duet's harmony alike, after harmonising (the plug-in sees the notes as recorded, so the key is the recorded key).
// The stored take (events and harmony) is never changed, so it can be played again with other settings.
//   transpose: semitones added to every played note, -12..+12; a played note is clamped to 0..127, and the on and
//              the off of one note always get the same value (both come from the same stored note), so no voice
//              is left sounding.
//   tempo:     percent, 50..200, 100 = as recorded. Played time = recorded ms * 100 / tempo (rounded down), so 50
//              plays twice as long. 120 s recorded at tempo 50 = 240000 ms (fits u32 easily); its last event's
//              sample at 22050 Hz = 240000 * 22050 / 1000 = 5292000, but the product 240000 * 22050 = 5.29e9 does
//              not fit u32: LiveChain::play_block computes it in 64 bits.
constexpr int TK_TRANSPOSE_MIN = -12, TK_TRANSPOSE_MAX = 12;
constexpr int TK_TEMPO_MIN = 50, TK_TEMPO_MAX = 200, TK_TEMPO_DEFAULT = 100;
inline int8_t take_clamp_transpose(int t) {
  return (int8_t)(t < TK_TRANSPOSE_MIN ? TK_TRANSPOSE_MIN : t > TK_TRANSPOSE_MAX ? TK_TRANSPOSE_MAX : t);
}
inline uint8_t take_clamp_tempo(int t) {
  return (uint8_t)(t < TK_TEMPO_MIN ? TK_TEMPO_MIN : t > TK_TEMPO_MAX ? TK_TEMPO_MAX : t);
}
// The played note: note + transpose, clamped to 0..127.
inline uint8_t take_play_note(uint8_t note, int8_t transpose) {
  const int n = (int)note + transpose;
  return (uint8_t)(n < 0 ? 0 : n > 127 ? 127 : n);
}
// The played time of a recorded time: ms * 100 / tempo, rounded down, in 64 bits (saturates at the u32 maximum;
// a real take is at most TK_MAX_MS long). tempo 0 is treated as 100 (never stored: take_clamp_tempo).
inline uint32_t take_play_ms(uint32_t ms, uint8_t tempo) {
  const uint64_t t = (uint64_t)ms * 100u / (tempo ? tempo : TK_TEMPO_DEFAULT);
  return t > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)t;
}

// their: struct MidiEvt { uint32_t ms; uint8_t note, vel, on, pad; };
struct TakeEvt {
  uint32_t ms;
  uint8_t note, vel, on, pad;
};

// Their cleanRecording() on evts[0..evt_count): drop notes shorter than TK_MIN_NOTE_MS, then merge same-pitch
// notes separated by at most TK_MERGE_GAP_MS. Events are strictly on/off pairs (pair i = events 2i, 2i+1).
// Returns the new event count (their evtCount = 2 * w).
int take_clean(TakeEvt* evts, int evt_count);

// The button edges of their uiTask. level_high: the pin reads HIGH (released; pressed = LOW, INPUT_PULLUP).
class TakeButton {
 public:
  TakeButton() { begin(true); }
  // their: bool lastBtn = digitalRead(PIN_BUTTON); bool longHandled = lastBtn == LOW;
  void begin(bool level_high) {
    last_ = level_high;
    press_start_ = 0;
    long_handled_ = !level_high;  // ignore a button already held at boot
  }
  void step(uint32_t now, bool level_high, bool* short_press, bool* long_press);

 private:
  bool last_;
  uint32_t press_start_;
  bool long_handled_;
};

}  // namespace duet
