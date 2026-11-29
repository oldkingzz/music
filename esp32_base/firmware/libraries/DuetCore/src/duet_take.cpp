// cleanRecording and the button edges, lifted from the team's sketch (Xinrui Gao, quantization_code_4; see
// duet_take.h for the credit). The bodies follow their code line for line; "their:" comments quote what changed.
#include "duet_take.h"

namespace duet {

// ---------------- their cleanRecording ----------------
// Tidy the recorded notes: drop blips, then merge re-triggered repeats of the same pitch.
// Events are strictly on/off pairs (the voice is monophonic), so pair i = events 2i, 2i+1.
int take_clean(TakeEvt* evts, int evt_count) {  // their: void cleanRecording() on the globals evts, evtCount
  int n = evt_count / 2;

  // pass 1: drop notes shorter than MIN_NOTE_MS
  int w = 0;
  for (int i = 0; i < n; i++) {
    TakeEvt on = evts[2 * i];
    TakeEvt off = evts[2 * i + 1];
    if (off.ms - on.ms < TK_MIN_NOTE_MS) continue;
    evts[2 * w] = on;
    evts[2 * w + 1] = off;
    w++;
  }
  n = w;

  // pass 1b (ours, 0.6.1): undo octave errors of the pitch tracker. A note more than 7 semitones from the take's
  // median note is moved by whole octaves towards it, but only if that makes it equal to the note before or after.
  if (n >= 2) {
    int hist[128] = {0};
    for (int i = 0; i < n; i++) hist[evts[2 * i].note & 127]++;
    int med = 0, acc = 0;
    for (int m = 0; m < 128; m++) {
      acc += hist[m];
      if (acc * 2 >= n) {
        med = m;
        break;
      }
    }
    for (int i = 0; i < n; i++) {
      int note = evts[2 * i].note;
      int f = note;
      while (f - med > 7) f -= 12;
      while (med - f > 7) f += 12;
      if (f == note || f < 0 || f > 127) continue;
      int nx = -1;
      if (i + 1 < n) {
        nx = evts[2 * (i + 1)].note;
        while (nx - med > 7) nx -= 12;
        while (med - nx > 7) nx += 12;
      }
      const bool prev_same = i > 0 && evts[2 * (i - 1)].note == f;
      if (prev_same || nx == f) {
        evts[2 * i].note = (uint8_t)f;
        evts[2 * i + 1].note = (uint8_t)f;
      }
    }
  }

  // pass 2: merge same-pitch notes separated by a tiny gap
  w = 0;
  for (int i = 0; i < n; i++) {
    TakeEvt on = evts[2 * i];
    TakeEvt off = evts[2 * i + 1];
    if (w > 0 && evts[2 * (w - 1)].note == on.note && on.ms - evts[2 * (w - 1) + 1].ms <= TK_MERGE_GAP_MS) {
      evts[2 * (w - 1) + 1].ms = off.ms;  // extend the previous note
    } else {
      evts[2 * w] = on;
      evts[2 * w + 1] = off;
      w++;
    }
  }
  return 2 * w;  // their: evtCount = 2 * w;
}

// ---------------- the top of their uiTask ----------------
void TakeButton::step(uint32_t now, bool b, bool* short_press, bool* long_press) {
  bool shortPress = false, longPress = false;
  // their: bool b = digitalRead(PIN_BUTTON);  (the caller samples it)
  if (last_ == true && b == false) {  // their: lastBtn == HIGH && b == LOW
    press_start_ = now;
    long_handled_ = false;
  }
  if (b == false && !long_handled_ && now - press_start_ >= TK_LONG_PRESS_MS) {
    long_handled_ = true;
    longPress = true;
  }
  if (last_ == false && b == true && !long_handled_) shortPress = true;
  last_ = b;
  *short_press = shortPress;
  *long_press = longPress;
}

}  // namespace duet
