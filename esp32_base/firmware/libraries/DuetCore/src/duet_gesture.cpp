#include "duet_gesture.h"

namespace duet {

const char* gesture_name(uint8_t g) {
  switch (g) {
    case G_SINGLE: return "single";
    case G_DOUBLE: return "double";
    case G_TRIPLE: return "triple";
    case G_LONG: return "long";
    case G_MANY: return "many";
    default: return "none";
  }
}

void GestureButton::begin(bool pressed_at_boot) {
  raw_ = cand_ = stable_ = pressed_at_boot;
  cand_since_ = 0;
  st_ = pressed_at_boot ? S_BOOT_HELD : S_IDLE;
  clicks_ = 0;
  t_edge_ = 0;
}

bool GestureButton::step(uint32_t now, bool raw, bool busy, Gesture* g) {
  raw_ = raw;
  // debounce: the candidate level must hold BTN_DEBOUNCE_MS
  if (raw != cand_) {
    cand_ = raw;
    cand_since_ = now;
  }
  bool press = false, release = false;
  uint32_t t_edge = now;
  if (cand_ != stable_ && now - cand_since_ >= BTN_DEBOUNCE_MS) {
    stable_ = cand_;
    t_edge = cand_since_;
    press = stable_;
    release = !stable_;
  }
  Gesture out{G_NONE, false, 0, now};
  // A press that began inside the gap but is still being debounced keeps the gap open (the gap is measured between
  // the raw edges, not between the moments the debounce accepted them).
  const bool press_pending = cand_ && !stable_ && cand_since_ - t_edge_ < BTN_GAP_MS;
  // Likewise a release that began before the 800 ms mark makes the press a click, not a long press.
  const bool release_pending = !cand_ && stable_ && cand_since_ - t_edge_ < BTN_LONG_MS;
  switch (st_) {
    case S_BOOT_HELD:
      if (release) st_ = S_IDLE;
      break;
    case S_IDLE:
    case S_UP:
      if (press) {
        if (busy) {  // no waiting: act at the press, swallow what follows
          out.kind = G_SINGLE;
          out.immediate = true;
          out.clicks = 1;
          clicks_ = 0;
          st_ = S_SWALLOW_DOWN;
        } else {
          clicks_ = (uint8_t)(st_ == S_UP ? (clicks_ < 255 ? clicks_ + 1 : 255) : 1);
          t_edge_ = t_edge;
          st_ = S_DOWN;
        }
      } else if (st_ == S_UP && now - t_edge_ >= BTN_GAP_MS && !press_pending) {
        out.kind = clicks_ == 1 ? G_SINGLE : clicks_ == 2 ? G_DOUBLE : clicks_ == 3 ? G_TRIPLE : G_MANY;
        out.clicks = clicks_;
        clicks_ = 0;
        st_ = S_IDLE;
      }
      break;
    case S_DOWN:
      if (release) {
        t_edge_ = t_edge;
        st_ = S_UP;
      } else if (now - t_edge_ >= BTN_LONG_MS && !release_pending) {
        out.kind = G_LONG;
        out.clicks = 1;
        clicks_ = 0;
        st_ = S_LONGED;
      }
      break;
    case S_LONGED:
      if (release) st_ = S_IDLE;
      break;
    case S_SWALLOW_DOWN:
      if (release) {
        t_edge_ = t_edge;
        st_ = S_SWALLOW_UP;
      }
      break;
    case S_SWALLOW_UP:
      if (press) st_ = S_SWALLOW_DOWN;
      else if (now - t_edge_ >= BTN_GAP_MS && !press_pending) st_ = S_IDLE;
      break;
    default: st_ = S_IDLE; break;
  }
  if (out.kind == G_NONE) return false;
  if (g) *g = out;
  return true;
}

}  // namespace duet
