// Host unit tests of the status screen of sketch duet_live 0.6.0 (and 0.7.0: section 6) (DuetCore duet_screen.h): note names, m:ss, the
// settings line, what each state shows, that every line fits on 128 x 64 and no two overlap, change detection
// (same state -> equal description), and screen_snapshot on a real LiveChain (recording, playing with the notes
// sounding now, ready, live). The drawing itself (Adafruit, I2C) is in the sketch and is not tested here.
// Built with sanitizers by build_and_test.sh.
//   test_screen          the tests
//   test_screen --dump   also print each description
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "DuetCore.h"

using namespace duet;

static int g_checks = 0, g_fail = 0;
static bool g_dump = false;
#define CHECK(cond)                                                              \
  do {                                                                           \
    ++g_checks;                                                                  \
    if (!(cond)) {                                                               \
      ++g_fail;                                                                  \
      printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);                     \
    }                                                                            \
  } while (0)

static std::string note(int m) {
  char b[8];
  return screen_note_name(m, b, sizeof(b));
}
static std::string mmss(uint32_t ms) {
  char b[16];
  return screen_mmss(ms, b, sizeof(b));
}
static std::string settings(int t, int p) {
  char b[SCREEN_LINE_CHARS + 1];
  return screen_settings(t, p, b, sizeof(b));
}
static ScreenDraw describe(const ScreenState& s) {
  ScreenDraw d;
  screen_describe(s, &d);
  return d;
}
static bool has_line(const ScreenDraw& d, const char* text, int size = 0) {
  for (int i = 0; i < d.n; ++i)
    if (strcmp(d.line[i].text, text) == 0 && (size == 0 || d.line[i].size == size)) return true;
  return false;
}
static void dump(const char* name, const ScreenDraw& d) {
  if (!g_dump) return;
  printf("%s:%s\n", name, d.dot ? " dot" : "");
  for (int i = 0; i < d.n; ++i)
    printf("  x=%3u y=%2u size %u  \"%s\"\n", d.line[i].x, d.line[i].y, d.line[i].size, d.line[i].text);
}
// Every line inside 128 x 64, ASCII only, no two lines (or a line and the dot) overlap.
static bool fits(const ScreenDraw& d) {
  if (d.n < 1 || d.n > SCREEN_MAX_LINES) return false;
  struct Box { int x0, y0, x1, y1; };
  std::vector<Box> boxes;
  for (int i = 0; i < d.n; ++i) {
    const ScreenLine& l = d.line[i];
    const int len = (int)strlen(l.text);
    if (len == 0 || l.size < 1 || l.size > 4) return false;
    for (int k = 0; k < len; ++k)
      if (l.text[k] < 0x20 || l.text[k] > 0x7E) return false;
    // the last column of a character is spacing, so the text ends 1 * size pixels before x + 6 * size * len
    const Box b{l.x, l.y, l.x + SCREEN_CHAR_W * l.size * len - l.size, l.y + SCREEN_CHAR_H * l.size - l.size};
    if (b.x0 < 0 || b.y0 < 0 || b.x1 > SCREEN_W || b.y1 > SCREEN_H) return false;
    boxes.push_back(b);
  }
  if (d.dot) {
    const Box b{d.dot_x - d.dot_r, d.dot_y - d.dot_r, d.dot_x + d.dot_r + 1, d.dot_y + d.dot_r + 1};
    if (b.x0 < 0 || b.y0 < 0 || b.x1 > SCREEN_W || b.y1 > SCREEN_H) return false;
    boxes.push_back(b);
  }
  for (size_t i = 0; i < boxes.size(); ++i)
    for (size_t j = i + 1; j < boxes.size(); ++j) {
      const Box &a = boxes[i], &b = boxes[j];
      if (a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1) return false;
    }
  return true;
}

static ScreenState st(uint8_t mode) {
  ScreenState s = screen_state_idle();
  s.mode = mode;
  return s;
}

// ------------------------------------------------------------------ 1. the text helpers
static void test_helpers() {
  CHECK(note(60) == "C4" && note(69) == "A4" && note(61) == "C#4" && note(63) == "Eb4" && note(66) == "F#4");
  CHECK(note(68) == "Ab4" && note(70) == "Bb4" && note(71) == "B4" && note(72) == "C5" && note(57) == "A3");
  CHECK(note(0) == "C-1" && note(10) == "Bb-1" && note(11) == "B-1" && note(12) == "C0" && note(127) == "G9");
  CHECK(note(-1) == "--" && note(128) == "--" && note(-100) == "--");
  char tiny[3];
  CHECK(std::string(screen_note_name(61, tiny, sizeof(tiny))) == "C#");  // cut, never past the buffer
  CHECK(mmss(0) == "0:00" && mmss(999) == "0:00" && mmss(1000) == "0:01" && mmss(59999) == "0:59");
  CHECK(mmss(60000) == "1:00" && mmss(65000) == "1:05" && mmss(119999) == "1:59" && mmss(120000) == "2:00");
  CHECK(mmss(240000) == "4:00" && mmss(600000) == "10:00" && mmss(4294967295u) == "71582:47");
  // 0.7.0: one space between the two (the settings share the time's row now; 0.6.x had two)
  CHECK(settings(0, 100) == "" && settings(-2, 75) == "-2 st 75%" && settings(12, 100) == "+12 st");
  CHECK(settings(0, 150) == "150%" && settings(-12, 200) == "-12 st 200%" && settings(0, 50) == "50%");
  CHECK(settings(1, 100) == "+1 st" && settings(-12, 50) == "-12 st 50%");
}

// ------------------------------------------------------------------ 2. what each state shows
static void test_states() {
  ScreenDraw d = describe(st(SCR_IDLE));
  dump("idle", d);
  CHECK(d.n == 2 && has_line(d, "Duet") && has_line(d, "1x = record") && !d.dot && fits(d));  // 0.6.x: "hold = record"

  ScreenState s = st(SCR_RECORDING);
  s.pos_ms = 65400;
  s.heard = 69;
  d = describe(s);
  dump("recording", d);
  CHECK(d.dot && has_line(d, "M1 REC", 2) && has_line(d, "1:05", 1) && has_line(d, "A4", 3) && fits(d));  // 0.6.x: "REC"
  s.heard = -1;
  d = describe(s);
  CHECK(d.dot && has_line(d, "--", 3) && !has_line(d, "A4") && fits(d));

  s = st(SCR_PLAYING);
  s.pos_ms = 12345;
  s.dur_ms = 30500;
  s.melody = 69;
  s.harmony = 65;
  d = describe(s);
  dump("playing", d);
  // 0.6.x: "PLAY", "0:12 / 0:30"
  CHECK(!d.dot && has_line(d, "M1 PLAY", 2) && has_line(d, "0:12/0:30", 1) && has_line(d, "you A4") && has_line(d, "duet F4"));
  CHECK(d.n == 4 && fits(d));  // default settings: no settings line
  s.melody = s.harmony = -1;
  d = describe(s);
  CHECK(has_line(d, "you --") && has_line(d, "duet --") && fits(d));
  s.transpose = -2;
  s.tempo = 75;
  d = describe(s);
  dump("playing, -2 st 75%", d);
  CHECK(d.n == 5 && has_line(d, "-2 st 75%", 1) && fits(d));
  s.transpose = 0;
  d = describe(s);
  CHECK(d.n == 5 && has_line(d, "75%") && fits(d));
  // the release tail after the last note: the position stops at the length
  s = st(SCR_PLAYING);
  s.pos_ms = 8300;
  s.dur_ms = 7968;
  d = describe(s);
  CHECK(has_line(d, "0:07/0:07"));

  s = st(SCR_READY);
  s.notes = 12;
  d = describe(s);
  dump("ready", d);
  // 0.6.x: "2x click = play"; 0.7.0: the double click replays only without a Mac, so the hint follows presence
  CHECK(!d.dot && has_line(d, "READY") && has_line(d, "12 notes") && has_line(d, "2x = replay") && fits(d));
  s.host_present = true;
  CHECK(has_line(describe(s), "1x = record") && !has_line(describe(s), "2x = replay"));
  s.host_present = false;
  s.notes = 1;
  CHECK(has_line(describe(s), "1 note"));

  s = st(SCR_LIVE);
  s.heard = 70;
  d = describe(s);
  dump("live", d);
  CHECK(!d.dot && d.n == 2 && has_line(d, "LIVE") && has_line(d, "Bb4", 3) && fits(d));
  s.heard = -1;
  CHECK(has_line(describe(s), "--", 3));

  // an unknown mode draws the idle screen
  CHECK(screen_equal(describe(st(99)), describe(st(SCR_IDLE))));
}

// ------------------------------------------------------------------ 3. the extremes still fit
static void test_extremes() {
  const int notes[] = {-1, 0, 10, 61, 127};
  bool all = true;
  for (int m : notes)
    for (uint32_t ms : {0u, 59999u, 120000u, 240000u, 599999u}) {
      ScreenState s = st(SCR_RECORDING);
      s.pos_ms = ms;
      s.heard = m;
      all &= fits(describe(s));
      s = st(SCR_LIVE);
      s.heard = m;
      all &= fits(describe(s));
      s = st(SCR_PLAYING);
      s.pos_ms = ms;
      s.dur_ms = 240000;  // 120 s recorded at tempo 50
      s.melody = m;
      s.harmony = m;
      s.transpose = -12;
      s.tempo = 200;
      all &= fits(describe(s));
    }
  for (int n : {1, 9, 10, 999, TK_MAX_NOTES}) {
    ScreenState s = st(SCR_READY);
    s.notes = n;
    all &= fits(describe(s));
  }
  CHECK(all);
  // even absurd values stay on the screen (smaller text), never past the buffer
  ScreenState s = st(SCR_RECORDING);
  s.pos_ms = 4294967295u;
  ScreenDraw d = describe(s);
  dump("recording, 71582:47", d);
  CHECK(has_line(d, "71582:47", 1) && fits(d));
}

// ------------------------------------------------------------------ 4. change detection
static void test_equal() {
  ScreenState s = st(SCR_RECORDING);
  s.pos_ms = 3000;
  s.heard = 64;
  const ScreenDraw a = describe(s), b = describe(s);
  CHECK(screen_equal(a, b) && memcmp(&a, &b, sizeof(a)) == 0);  // zero-filled: even the padding is the same
  s.pos_ms = 3999;  // the same second: nothing to redraw
  CHECK(screen_equal(a, describe(s)));
  s.pos_ms = 4000;
  CHECK(!screen_equal(a, describe(s)));
  s.pos_ms = 3000;
  s.heard = 65;
  CHECK(!screen_equal(a, describe(s)));
  s.heard = 64;
  s.mode = SCR_LIVE;
  CHECK(!screen_equal(a, describe(s)));
  // a field the mode does not show does not cause a redraw
  ScreenState i = st(SCR_IDLE), j = st(SCR_IDLE);
  j.pos_ms = 777;
  j.heard = 60;
  CHECK(screen_equal(describe(i), describe(j)));
  ScreenState p = st(SCR_PLAYING), q = st(SCR_PLAYING);
  p.dur_ms = q.dur_ms = 10000;
  q.tempo = 90;
  CHECK(!screen_equal(describe(p), describe(q)));
  q.tempo = 100;
  q.melody = 60;
  CHECK(!screen_equal(describe(p), describe(q)));
  q.melody = -1;
  q.harmony = 57;
  CHECK(!screen_equal(describe(p), describe(q)));
  q.harmony = -1;
  CHECK(screen_equal(describe(p), describe(q)));
}

// ------------------------------------------------------------------ 5. the snapshot of a real chain
struct Rig {
  Engine e;
  LiveVoice v;
  LiveChain ch;
  std::vector<LiveNote> notes;
  std::vector<uint8_t> out;
  Parser host;
  static uint32_t s_clock;
  static uint32_t micros() { return s_clock += 3; }
  static void on_frame(const Frame& f, void* ctx) {
    LiveNote n;
    if (f.type == T_LIVE_NOTE && parse_live_note(f.payload, f.len, &n)) ((Rig*)ctx)->notes.push_back(n);
  }
  static void sink(const uint8_t* d, size_t n, void* ctx) { ((Rig*)ctx)->host.feed(d, n, on_frame, ctx); }
  static void pass(const Frame& f, void* ctx) { ((Rig*)ctx)->ch.on_frame(f); }
  Rig() {
    e.begin(sink, micros, nullptr, this, "duet_live", "0.6.0");
    e.set_passthrough(pass, this);
    ch.begin(&e, &v, nullptr, nullptr);
  }
  void send(uint8_t type, const std::vector<uint8_t>& p) {
    std::vector<uint8_t> f(HEADER_LEN + p.size() + 1);
    f.resize(encode(type, 1, p.data(), (uint16_t)p.size(), f.data()));
    e.feed(f.data(), f.size());
  }
  ScreenState snap() const {
    ScreenState s;
    screen_snapshot(ch, &s);
    return s;
  }
};
uint32_t Rig::s_clock = 0;

static void test_snapshot() {
  std::unique_ptr<Rig> rp(new Rig);
  Rig& r = *rp;
  ScreenState s = r.snap();
  CHECK(s.mode == SCR_IDLE && s.heard == -1 && s.notes == 0);
  r.send(T_CONFIG, {H_THIRD_BELOW, 0, 4, 0, 0, 0, 0, 0});
  // a fake take: while recording, the note heard now is the open note of the take
  r.send(T_TAKE_CTRL, {TK_CMD_START, (uint8_t)(TK_FAKE | TK_MELODY | TK_HARMONY), 30, 0});
  CHECK(r.ch.take_state() == TS_RECORDING);
  bool rec_ok = true;
  int heard_seen = 0, open = -1;
  for (int k = 0; k < 500; ++k) {
    r.ch.hop_fake();
    for (const LiveNote& n : r.notes) open = n.kind == LN_HEARD_ON ? n.midi : n.kind == LN_HEARD_OFF ? -1 : open;
    r.notes.clear();
    s = r.snap();
    rec_ok &= s.mode == SCR_RECORDING && s.pos_ms == (uint32_t)(k + 1) * LIVE_HOP_MS && s.heard == open;
    heard_seen += s.heard >= 0;
  }
  CHECK(rec_ok && heard_seen > 100);
  CHECK(has_line(describe(s), "0:08"));
  // stop and play (with settings): the notes sounding now are those of the last LIVE_NOTE events
  r.send(T_TAKE_CTRL, {TK_CMD_STOP, 0, 30, 0});
  s = r.snap();
  CHECK(s.mode == SCR_READY && s.notes == 11);
  CHECK(has_line(describe(s), "11 notes"));
  r.send(T_TAKE_CTRL, {TK_CMD_PLAY, TK_MELODY | TK_HARMONY, 30, 0, (uint8_t)(int8_t)-2, 75});
  CHECK(r.ch.take_state() == TS_PLAYING);
  s = r.snap();
  CHECK(s.mode == SCR_PLAYING && s.pos_ms == 0 && s.dur_ms == 7968u * 100 / 75 && s.transpose == -2 && s.tempo == 75);
  CHECK(has_line(describe(s), "-2 st 75%"));
  r.notes.clear();
  r.v.start();
  int16_t lr[2 * SY_PLAY_BLOCK];
  int mel = -1, harm = -1, both = 0, blocks = 0;
  bool play_ok = true;
  while (r.ch.play_block(lr)) {
    ++blocks;
    for (const LiveNote& n : r.notes) {
      if (n.kind == LN_HEARD_ON) mel = n.midi;
      if (n.kind == LN_HEARD_OFF) mel = -1;
      if (n.kind == LN_SUNG_ON) harm = n.midi;
      if (n.kind == LN_SUNG_OFF) harm = -1;
    }
    r.notes.clear();
    if (r.ch.take_state() != TS_PLAYING) break;
    s = r.snap();
    play_ok &= s.mode == SCR_PLAYING && s.melody == mel && s.harmony == harm &&
               s.pos_ms == (uint32_t)((uint64_t)blocks * SY_PLAY_BLOCK * 1000 / SY_PLAY_RATE);
    both += mel >= 0 && harm >= 0;
  }
  CHECK(play_ok && both > 100 && blocks > 100);
  s = r.snap();
  CHECK(s.mode == SCR_READY && s.notes == 11 && s.melody == -1 && s.harmony == -1);
  // melody only: the harmony line shows --
  r.send(T_TAKE_CTRL, {TK_CMD_PLAY, TK_MELODY, 30, 0});
  r.notes.clear();
  bool mel_only = true;
  int mel_seen = 0;
  for (int b = 0; b < 200 && r.ch.play_block(lr); ++b) {
    s = r.snap();
    mel_only &= s.harmony == -1;
    mel_seen += s.melody >= 0;
  }
  CHECK(mel_only && mel_seen > 50);
  r.send(T_TAKE_CTRL, {TK_CMD_STOP_PLAYBACK, 0, 30, 0});
  CHECK(r.snap().mode == SCR_READY);
  // LIVE_CTRL listening on the fake melody: LIVE with the note heard now
  r.send(T_LIVE_CTRL, {LC_LISTEN | LC_FAKE, 100, 0, 0});
  bool live_ok = true;
  int live_heard = 0;
  for (int k = 0; k < 200; ++k) {
    r.ch.hop_fake();
    s = r.snap();
    live_ok &= s.mode == SCR_LIVE && s.heard == r.ch.tracker().active();
    live_heard += s.heard >= 0;
  }
  CHECK(live_ok && live_heard > 50);
  r.send(T_LIVE_CTRL, {LC_SING, 100, 0, 0});  // singing only: LIVE, nothing heard
  s = r.snap();
  CHECK(s.mode == SCR_LIVE && s.heard == -1);
  r.send(T_LIVE_CTRL, {0, 100, 0, 0});
  CHECK(r.snap().mode == SCR_READY);
}

// ------------------------------------------------------------------ 6. 0.7.0: modules, the Mac's text, the text CRC
// Every line inside 128 x 64 and no overlap, allowing empty lines (the Mac may send blank ones).
static bool fits_host(const ScreenDraw& d) {
  ScreenDraw e = d;
  e.n = 0;
  for (int i = 0; i < d.n; ++i)
    if (d.line[i].text[0]) e.line[e.n++] = d.line[i];
  if (e.n == 0) {  // a blank screen: only the dot (if any) must fit
    e.line[0] = ScreenLine{0, 0, 1, {'x', 0}};
    e.n = 1;
  }
  return fits(e);
}
static std::string text_of(const ScreenDraw& d) {
  char t[200];
  screen_text(d, t, sizeof(t));
  return t;
}
static void test_v7() {
  // M2: the double click's replay without a Mac
  ScreenState s = st(SCR_PLAYING);
  s.play_module = 2;
  s.dur_ms = 9000;
  ScreenDraw d = describe(s);
  dump("playing, M2", d);
  CHECK(has_line(d, "M2 PLAY", 2) && !has_line(d, "M1 PLAY") && fits(d));
  s.transpose = -12;
  s.tempo = 200;
  s.pos_ms = 599999;
  s.dur_ms = 599999;
  CHECK(fits(describe(s)) && has_line(describe(s), "-12 st 200%", 1) && has_line(describe(s), "9:59/9:59", 1));
  // cat (long press, no Mac): quiet, a breathing dot; over idle and ready only
  for (uint8_t m : {SCR_IDLE, SCR_READY}) {
    s = st(m);
    s.notes = 3;
    s.own_mode = OWN_CAT;
    int rmin = 99, rmax = 0;
    bool ok = true;
    for (uint32_t t = 0; t < 12000; t += 120) {
      s.now_ms = t;
      d = describe(s);
      ok &= d.n == 1 && has_line(d, "CAT", 2) && d.dot && fits(d);
      rmin = std::min(rmin, (int)d.dot_r);
      rmax = std::max(rmax, (int)d.dot_r);
    }
    if (m == SCR_IDLE) dump("cat", d);
    CHECK(ok && rmin == 2 && rmax == 12);
  }
  s = st(SCR_RECORDING);
  s.own_mode = OWN_CAT;
  CHECK(has_line(describe(s), "M1 REC"));  // a recording shows itself, whatever the own mode
  // triple click, no Mac
  s = st(SCR_READY);
  s.notes = 2;
  s.own_mode = OWN_M3;
  d = describe(s);
  dump("M3 needs Mac", d);
  CHECK(has_line(d, "M3", 3) && has_line(d, "needs Mac", 2) && fits(d) && text_of(d) == "M3\nneeds Mac");
  // the Mac's text: 4 lines at size 1, exactly as sent; the breathing dot only with the flag
  s = st(SCR_RECORDING);
  s.host = true;
  const char* lines[4] = {"Module 2", "piano_cello", "", "123456789012345678901"};
  for (int i = 0; i < 4; ++i) snprintf(s.host_line[i], sizeof(s.host_line[i]), "%s", lines[i]);
  d = describe(s);
  dump("the Mac's text", d);
  CHECK(d.n == 4 && !d.dot && fits_host(d) && text_of(d) == "Module 2\npiano_cello\n\n123456789012345678901");
  bool sizes = true;
  for (int i = 0; i < 4; ++i) sizes &= d.line[i].size == 1 && d.line[i].x == 0 && d.line[i].y == 12 * i;
  CHECK(sizes);
  const std::string t = text_of(d);
  CHECK(screen_text_crc(d) == crc32_bytes(0, (const uint8_t*)t.data(), t.size()));
  // zlib.crc32(b"Module 2\npiano_cello\n\n123456789012345678901") (Python), so both ends agree
  if (g_dump) printf("crc of the Mac's text: %08x\n", (unsigned)screen_text_crc(d));
  s.breathe = true;
  int rmin = 99, rmax = 0;
  bool ok = true;
  for (uint32_t ms = 0; ms < 8000; ms += 50) {
    s.now_ms = ms;
    d = describe(s);
    ok &= d.dot && fits_host(d) && text_of(d) == t;
    rmin = std::min(rmin, (int)d.dot_r);
    rmax = std::max(rmax, (int)d.dot_r);
  }
  CHECK(ok && rmin == 1 && rmax == 6);
  for (int i = 0; i < 4; ++i) s.host_line[i][0] = 0;  // a blank screen from the Mac is allowed
  d = describe(s);
  CHECK(d.n == 4 && text_of(d) == "\n\n\n" && fits_host(d));
  // breathing radius helper
  CHECK(screen_breathe_r(0, 4000, 1, 6) == 1 && screen_breathe_r(2000, 4000, 1, 6) == 6 &&
        screen_breathe_r(4000, 4000, 1, 6) == 1 && screen_breathe_r(1000, 4000, 1, 5) == 3);
  // screen_text never runs past its buffer
  char tiny[5];
  s = st(SCR_IDLE);
  CHECK(screen_text(describe(s), tiny, sizeof(tiny)) == 4 && std::string(tiny) == "Duet");
}

int main(int argc, char** argv) {
  for (int k = 1; k < argc; ++k)
    if (strcmp(argv[k], "--dump") == 0) g_dump = true;
  test_helpers();
  test_states();
  test_extremes();
  test_equal();
  test_snapshot();
  test_v7();
  printf("screen tests: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
