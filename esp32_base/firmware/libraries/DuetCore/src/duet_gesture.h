// The board's one button (GPIO21 to GND, INPUT_PULLUP), firmware 0.7.0 (VERIFY_CONTRACT.md section 2.1).
// Portable C++ (no Arduino): the sketch samples the pin every 10 ms and calls step(); the Mac simulator and the host
// tests call it with simulated time. It only turns levels into gestures; what a gesture does is LiveChain's
// (duet_live.cpp, LiveChain::button).
//
//   debounce   a level must hold BTN_DEBOUNCE_MS (25 ms) to count, both edges. The edge time is the first sample of
//              the new level (with 10 ms sampling the edge is accepted 30 ms later).
//   long       held BTN_LONG_MS (800 ms from the press edge): fires once, while still held. Clicks made just before
//              in the same gesture are dropped (reading of the contract: click-then-hold = long).
//   clicks     a press released before 800 ms is a click; clicks closer than BTN_GAP_MS (400 ms, release edge to
//              next press edge) add up; BTN_GAP_MS after the last release the gesture fires: 1 single, 2 double,
//              3 triple, 4 or more many.
//   busy       (the caller says: a take records, or the board plays a take) the first press fires `single` with
//              `immediate` at once (no waiting); then every press until the button has been up for BTN_GAP_MS is
//              swallowed (no gesture, no long).
//   boot       a button already held at boot does nothing until it has been released.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace duet {

constexpr uint32_t BTN_DEBOUNCE_MS = 25;
constexpr uint32_t BTN_LONG_MS = 800;
constexpr uint32_t BTN_GAP_MS = 400;
constexpr uint32_t BTN_SAMPLE_MS = 10;  // the sketch's sampling period (loop())

enum : uint8_t { G_NONE = 0, G_SINGLE = 1, G_DOUBLE = 2, G_TRIPLE = 3, G_LONG = 4, G_MANY = 5 };
// "single", "double", "triple", "long", "many"; "none" for anything else.
const char* gesture_name(uint8_t g);

struct Gesture {
  uint8_t kind;      // G_*
  bool immediate;    // fired at the press because the board was busy (recording / playing)
  uint8_t clicks;    // clicks counted (1 for long and for immediate), capped at 255
  uint32_t t_ms;     // the caller's clock when it fired
};

class GestureButton {
 public:
  GestureButton() { begin(false); }
  // pressed_at_boot: the pin reads LOW at boot -> ignored until released.
  void begin(bool pressed_at_boot);
  // One sample: raw = the pin reads pressed now; busy = a press must act at once. Returns true and fills *g when a
  // gesture fires (at most one per call).
  bool step(uint32_t now_ms, bool raw, bool busy, Gesture* g);

  bool raw() const { return raw_; }         // the last sample as given
  bool pressed() const { return stable_; }  // the debounced level
  bool idle() const { return st_ == S_IDLE; }

 private:
  enum : uint8_t { S_IDLE, S_DOWN, S_LONGED, S_UP, S_SWALLOW_DOWN, S_SWALLOW_UP, S_BOOT_HELD };
  bool raw_, cand_, stable_;
  uint32_t cand_since_;
  uint8_t st_;
  uint8_t clicks_;
  uint32_t t_edge_;  // press edge (S_DOWN) or release edge (S_UP, S_SWALLOW_UP)
};

}  // namespace duet
