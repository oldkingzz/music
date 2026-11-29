#include "duet_screen.h"

#include <stdio.h>
#include <string.h>

#include "duet_live.h"
#include "duet_standin.h"

namespace duet {

namespace {

// out = a + b + c, cut to cap - 1 characters (never more than a line holds in practice: see the host test).
void join(char* out, size_t cap, const char* a, const char* b = "", const char* c = "") {
  size_t n = 0;
  const char* const parts[3] = {a, b, c};
  for (const char* p : parts)
    for (; *p && n + 1 < cap; ++p) out[n++] = *p;
  out[n] = 0;
}

ScreenLine* add(ScreenDraw* d, int size, int x, int y) {
  ScreenLine* l = &d->line[d->n++];
  l->size = (uint8_t)size;
  l->x = (uint8_t)(x < 0 ? 0 : x);
  l->y = (uint8_t)y;
  return l;
}

int text_w(const char* t, int size) { return (int)strlen(t) * SCREEN_CHAR_W * size; }

void centered(ScreenDraw* d, int size, int y, const char* a, const char* b = "") {
  ScreenLine* l = add(d, size, 0, y);
  join(l->text, sizeof(l->text), a, b);
  l->x = (uint8_t)((SCREEN_W - text_w(l->text, size)) / 2 > 0 ? (SCREEN_W - text_w(l->text, size)) / 2 : 0);
}

void right(ScreenDraw* d, int size, int y, const char* a, const char* b = "", const char* c = "") {
  ScreenLine* l = add(d, size, 0, y);
  join(l->text, sizeof(l->text), a, b, c);
  const int x = SCREEN_W - text_w(l->text, size);
  l->x = (uint8_t)(x > 0 ? x : 0);
}

void left(ScreenDraw* d, int size, int x, int y, const char* a, const char* b = "", const char* c = "") {
  ScreenLine* l = add(d, size, x, y);
  join(l->text, sizeof(l->text), a, b, c);
}

}  // namespace

const char* screen_note_name(int midi, char* out, size_t cap) {
  static const char* const PC[12] = {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"};
  if (cap == 0) return out;
  if (midi < 0 || midi > 127) {
    join(out, cap, "--");
    return out;
  }
  char oct[4];
  const int o = midi / 12 - 1;  // -1 .. 9
  if (o < 0) {
    oct[0] = '-';
    oct[1] = '1';
    oct[2] = 0;
  } else {
    oct[0] = (char)('0' + o);
    oct[1] = 0;
  }
  join(out, cap, PC[midi % 12], oct);
  return out;
}

const char* screen_mmss(uint32_t ms, char* out, size_t cap) {
  const uint32_t s = ms / 1000u;
  snprintf(out, cap, "%lu:%02u", (unsigned long)(s / 60u), (unsigned)(s % 60u));
  return out;
}

const char* screen_settings(int transpose, int tempo, char* out, size_t cap) {
  char t[8] = "", p[8] = "";
  if (transpose != 0 && transpose >= -99 && transpose <= 99) snprintf(t, sizeof(t), "%+d st", transpose);
  if (tempo != TK_TEMPO_DEFAULT && tempo > 0 && tempo <= 999) snprintf(p, sizeof(p), "%d%%", tempo);
  join(out, cap, t, (t[0] && p[0]) ? " " : "", p);
  return out;
}

ScreenState screen_state_idle() {
  ScreenState s;
  memset(&s, 0, sizeof(s));
  s.mode = SCR_IDLE;
  s.pos_ms = s.dur_ms = 0;
  s.heard = s.melody = s.harmony = -1;
  s.transpose = 0;
  s.tempo = TK_TEMPO_DEFAULT;
  s.notes = 0;
  s.host = false;
  s.breathe = false;
  s.own_mode = OWN_NORMAL;
  s.play_module = 1;
  s.host_present = false;
  s.now_ms = 0;
  s.kept = false;
  return s;
}

void screen_snapshot(const LiveChain& c, ScreenState* s) {
  *s = screen_state_idle();
  s->now_ms = c.clock_ms();
  s->host_present = c.host_present();
  s->own_mode = c.own_mode();
  s->play_module = c.play_module();
  if (c.host_text_active()) {
    s->host = true;
    s->breathe = c.host_breathe();
    for (int i = 0; i < OLED_LINES; ++i) memcpy(s->host_line[i], c.host_line(i), OLED_LINE_CHARS + 1);
  }
  const uint8_t ts = c.take_state();
  if (ts == TS_RECORDING) {
    s->mode = SCR_RECORDING;
    s->pos_ms = c.hops() * LIVE_HOP_MS;
    s->heard = c.tracker().active();
  } else if (ts == TS_PLAYING) {
    s->mode = SCR_PLAYING;
    s->pos_ms = c.play_pos_ms();
    s->dur_ms = c.play_dur_ms();
    s->melody = c.play_melody();
    s->harmony = c.play_harmony();
    s->transpose = c.play_transpose();
    s->tempo = c.play_tempo();
  } else if (c.listening() || c.singing()) {
    s->mode = SCR_LIVE;
    s->heard = c.listening() ? c.tracker().active() : -1;
  } else if (c.take_notes() > 0) {
    s->mode = SCR_READY;
    s->notes = c.take_notes();
    s->kept = c.take_kept();
  }
}

int screen_breathe_r(uint32_t now_ms, uint32_t period_ms, int r_min, int r_max) {
  if (period_ms < 2) return r_min;
  const uint32_t half = period_ms / 2, ph = now_ms % period_ms;
  const uint32_t tri = ph < half ? ph : period_ms - ph;  // 0 .. half
  return r_min + (int)((uint32_t)(r_max - r_min) * tri / half);
}

void screen_describe(const ScreenState& s, ScreenDraw* d) {
  memset(d, 0, sizeof(*d));  // every byte, so unused text is all zeros
  char a[16], b[16];
  if (s.host) {  // the Mac's 4 lines, as sent (already sanitised and cut to 21 characters)
    for (int i = 0; i < OLED_LINES; ++i) left(d, 1, 0, 12 * i, s.host_line[i]);
    if (s.breathe) {
      d->dot = true;
      d->dot_x = 64;
      d->dot_y = 55;
      d->dot_r = (uint8_t)screen_breathe_r(s.now_ms, 4000, 1, 6);
    }
    return;
  }
  uint8_t mode = s.mode;
  if ((mode == SCR_IDLE || mode == SCR_READY) && s.own_mode == OWN_CAT) mode = 100;
  if ((mode == SCR_IDLE || mode == SCR_READY) && s.own_mode == OWN_M3) mode = 101;
  switch (mode) {
    case SCR_RECORDING: {
      d->dot = true;
      d->dot_x = 7;
      d->dot_y = 8;
      d->dot_r = 6;
      left(d, 2, 18, 1, "M1 REC");
      screen_mmss(s.pos_ms, a, sizeof(a));
      right(d, 1, 18, a);  // the row below the title (a long time never runs into it)
      centered(d, 3, 30, screen_note_name(s.heard, a, sizeof(a)));
      break;
    }
    case SCR_PLAYING: {
      left(d, 2, 0, 0, s.play_module == 2 ? "M2 PLAY" : "M1 PLAY");
      const uint32_t pos = s.pos_ms < s.dur_ms ? s.pos_ms : s.dur_ms;  // the release tail after the last note
      screen_mmss(pos, a, sizeof(a));
      screen_mmss(s.dur_ms, b, sizeof(b));
      left(d, 1, 0, 18, a, "/", b);
      char set[SCREEN_LINE_CHARS + 1];
      screen_settings(s.transpose, s.tempo, set, sizeof(set));
      if (set[0]) right(d, 1, 18, set);
      left(d, 2, 0, 28, "you ", screen_note_name(s.melody, a, sizeof(a)));
      left(d, 2, 0, 46, "duet ", screen_note_name(s.harmony, a, sizeof(a)));
      break;
    }
    case SCR_READY: {
      centered(d, 2, 2, s.kept ? "M1 kept" : "READY");
      snprintf(a, sizeof(a), "%d", s.notes);
      centered(d, 2, 24, a, s.notes == 1 ? " note" : " notes");
      centered(d, 1, 52, s.host_present ? "1x = record" : "2x = replay");
      break;
    }
    case SCR_LIVE: {
      left(d, 2, 0, 0, "LIVE");
      centered(d, 3, 30, screen_note_name(s.heard, a, sizeof(a)));
      break;
    }
    case 100: {  // cat: quiet, a slow breathing dot
      centered(d, 2, 2, "CAT");
      d->dot = true;
      d->dot_x = 64;
      d->dot_y = 42;
      d->dot_r = (uint8_t)screen_breathe_r(s.now_ms, 6000, 2, 12);
      break;
    }
    case 101: {
      centered(d, 3, 6, "M3");
      centered(d, 2, 40, "needs Mac");
      break;
    }
    default: {
      centered(d, 3, 10, "Duet");
      centered(d, 1, 46, "1x = record");
      break;
    }
  }
}

size_t screen_text(const ScreenDraw& d, char* out, size_t cap) {
  if (cap == 0) return 0;
  size_t n = 0;
  for (int i = 0; i < d.n; ++i) {
    if (i && n + 1 < cap) out[n++] = '\n';
    for (const char* p = d.line[i].text; *p && n + 1 < cap; ++p) out[n++] = *p;
  }
  out[n] = 0;
  return n;
}

uint32_t screen_text_crc(const ScreenDraw& d) {
  char t[SCREEN_MAX_LINES * (SCREEN_LINE_CHARS + 1) + 1];
  const size_t n = screen_text(d, t, sizeof(t));
  return crc32_bytes(0, (const uint8_t*)t, n);
}

bool screen_equal(const ScreenDraw& a, const ScreenDraw& b) {
  if (a.n != b.n || a.dot != b.dot) return false;
  if (a.dot && (a.dot_x != b.dot_x || a.dot_y != b.dot_y || a.dot_r != b.dot_r)) return false;
  for (int i = 0; i < a.n; ++i) {
    const ScreenLine &x = a.line[i], &y = b.line[i];
    if (x.x != y.x || x.y != y.y || x.size != y.size || strcmp(x.text, y.text) != 0) return false;
  }
  return true;
}

}  // namespace duet
