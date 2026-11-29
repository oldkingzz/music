// Host unit tests of firmware 0.7.0 stage 1 (VERIFY_CONTRACT.md 2.1 - 2.3, 2.5): the button's debounce and gestures
// (duet_gesture.h) on a fake clock, what each gesture does with and without a Mac (LiveChain::button), Monday's
// safety net (no host frame at all: single records, single stops and plays back with harmony, double replays),
// HOST_BEAT presence, OLED_TEXT and RGB with time-to-live and BOARD_STATE read-back, the LED table (0.6.1's own
// colours pinned, plus the Mac's colour below recording and errors), the new frames. Built with sanitizers.
//   test_board          the tests
//   test_board --dump   also print what it measured
#include <stdio.h>
#include <string.h>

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

struct Got {
  uint8_t type, seq;
  std::vector<uint8_t> payload;
};
static void collect(const Frame& f, void* ctx) {
  ((std::vector<Got>*)ctx)->push_back(Got{f.type, f.seq, std::vector<uint8_t>(f.payload, f.payload + f.len)});
}

// ------------------------------------------------------------------ 1. the gesture button alone
// Drive a GestureButton with a list of (level, ms) segments sampled every 10 ms; collect what fired.
struct Fired {
  uint8_t kind;
  bool immediate;
  uint8_t clicks;
  uint32_t t;
};
struct Seg {
  bool pressed;
  uint32_t ms;
};
static std::vector<Fired> run(GestureButton& b, uint32_t& now, const std::vector<Seg>& segs, bool busy = false) {
  std::vector<Fired> out;
  for (const Seg& s : segs)
    for (uint32_t t = 0; t < s.ms; t += BTN_SAMPLE_MS, now += BTN_SAMPLE_MS) {
      Gesture g;
      if (b.step(now, s.pressed, busy, &g)) out.push_back(Fired{g.kind, g.immediate, g.clicks, g.t_ms});
    }
  return out;
}
static bool one(const std::vector<Fired>& v, uint8_t kind, uint8_t clicks = 0) {
  return v.size() == 1 && v[0].kind == kind && (clicks == 0 || v[0].clicks == clicks) && !v[0].immediate;
}

static void test_gesture_button() {
  CHECK(BTN_DEBOUNCE_MS == 25 && BTN_LONG_MS == 800 && BTN_GAP_MS == 400 && BTN_SAMPLE_MS == 10);
  CHECK(std::string(gesture_name(G_SINGLE)) == "single" && std::string(gesture_name(G_MANY)) == "many" &&
        std::string(gesture_name(G_LONG)) == "long" && std::string(gesture_name(0)) == "none");
  uint32_t now = 1000;
  {
    GestureButton b;
    // a single click fires 400 ms after the release edge (the first sample of the released level)
    std::vector<Fired> v = run(b, now, {{false, 100}, {true, 100}});
    const uint32_t release = now;
    v = run(b, now, {{false, 390}});
    CHECK(v.empty());
    v = run(b, now, {{false, 50}});
    CHECK(one(v, G_SINGLE, 1) && v[0].t == release + 400);
    // bounces under 25 ms (two samples) are ignored, both edges
    v = run(b, now, {{false, 500}, {true, 20}, {false, 600}});
    CHECK(v.empty() && !b.pressed());
    v = run(b, now, {{true, 150}, {false, 20}, {true, 150}, {false, 600}});  // a 20 ms dropout inside a press
    CHECK(one(v, G_SINGLE, 1));
    // the gap: 390 ms between release and next press counts as one gesture, 410 ms as two
    v = run(b, now, {{false, 500}, {true, 100}, {false, 390}, {true, 100}, {false, 600}});
    CHECK(one(v, G_DOUBLE, 2));
    v = run(b, now, {{false, 500}, {true, 100}, {false, 410}, {true, 100}, {false, 600}});
    CHECK(v.size() == 2 && v[0].kind == G_SINGLE && v[1].kind == G_SINGLE);
    // triple, many (4, 6)
    v = run(b, now, {{true, 80}, {false, 150}, {true, 80}, {false, 150}, {true, 80}, {false, 600}});
    CHECK(one(v, G_TRIPLE, 3));
    std::vector<Seg> four;
    for (int k = 0; k < 4; ++k) four.insert(four.end(), {{true, 80}, {false, 150}});
    four.push_back({false, 500});
    v = run(b, now, four);
    CHECK(one(v, G_MANY, 4));
    std::vector<Seg> six;
    for (int k = 0; k < 6; ++k) six.insert(six.end(), {{true, 60}, {false, 120}});
    six.push_back({false, 500});
    v = run(b, now, six);
    CHECK(one(v, G_MANY, 6));
    // long: once, at the 800 ms mark while held; the release after it fires nothing
    const uint32_t press = now;
    v = run(b, now, {{true, 790}});
    CHECK(v.empty());
    v = run(b, now, {{true, 2000}, {false, 600}});
    CHECK(one(v, G_LONG) && v[0].t == press + 800);
    // a press released at 790 ms is a click
    v = run(b, now, {{true, 790}, {false, 600}});
    CHECK(one(v, G_SINGLE, 1));
    // (2026-11-28, S's report) a thumb that clicks again 50..150 ms after letting go of a long press: no click is
    // lost; the four clicks are "many" (4), the three "triple"
    for (uint32_t after : {40u, 50u, 100u, 150u}) {  // (a 30 ms let-go is 3 samples: within the debounce, a bounce)
      v = run(b, now, {{true, 1000}, {false, after}});
      CHECK(one(v, G_LONG));
      std::vector<Seg> segs;
      for (int k = 0; k < 4; ++k) segs.insert(segs.end(), {{true, 120}, {false, 150}});
      segs.push_back({false, 500});
      v = run(b, now, segs);
      if (g_dump) printf("long, %u ms, 4 clicks -> %s (%u)\n", after, v.empty() ? "-" : gesture_name(v[0].kind),
                         v.empty() ? 0 : v[0].clicks);
      CHECK(one(v, G_MANY, 4));
      v = run(b, now, {{true, 1000}, {false, after}, {true, 80}, {false, 100}, {true, 80}, {false, 100}, {true, 80},
                       {false, 600}});
      CHECK(v.size() == 2 && v[0].kind == G_LONG && v[1].kind == G_TRIPLE && v[1].clicks == 3);
    }
    // the same right after a triple and after a single (the gesture just fired, 400 ms after the release)
    v = run(b, now, {{true, 80}, {false, 150}, {true, 80}, {false, 150}, {true, 80}, {false, 410}});
    CHECK(one(v, G_TRIPLE, 3));
    v = run(b, now, {{true, 120}, {false, 150}, {true, 120}, {false, 150}, {true, 120}, {false, 150}, {true, 120},
                     {false, 500}});
    CHECK(one(v, G_MANY, 4));
    // a press starting while the previous release is still being debounced (20 ms gap) is the same press: a bounce
    v = run(b, now, {{true, 100}, {false, 20}, {true, 100}, {false, 500}});
    CHECK(one(v, G_SINGLE, 1));
    // click then hold (reading of the contract): long, the click before it dropped
    v = run(b, now, {{true, 100}, {false, 200}, {true, 1000}, {false, 600}});
    CHECK(one(v, G_LONG));
  }
  {
    // busy: the first press fires single + immediate at the press (debounced: 30 ms in), no long when held, and
    // presses until the button has been up 400 ms are swallowed
    GestureButton b;
    run(b, now, {{false, 100}});
    const uint32_t press = now;
    std::vector<Fired> v = run(b, now, {{true, 30}}, true);  // samples at +0, +10, +20: not yet 25 ms
    CHECK(v.empty());
    v = run(b, now, {{true, 10}}, true);  // +30
    CHECK(v.size() == 1 && v[0].kind == G_SINGLE && v[0].immediate && v[0].t == press + 30);
    v = run(b, now, {{true, 1500}, {false, 300}, {true, 60}, {false, 390}, {true, 60}, {false, 390}}, true);
    CHECK(v.empty());  // held 1.5 s: no long; two more clicks inside the window: swallowed
    v = run(b, now, {{false, 20}, {true, 60}}, true);  // up 410 ms: the next press acts again
    CHECK(v.size() == 1 && v[0].immediate);
    v = run(b, now, {{false, 500}}, false);
    CHECK(v.empty() && b.idle());
    // a gesture in progress when the board becomes busy: the next press is immediate (the clicks are dropped)
    v = run(b, now, {{true, 80}, {false, 100}}, false);
    v = run(b, now, {{true, 60}, {false, 500}}, true);
    CHECK(v.size() == 1 && v[0].immediate);
  }
  {
    // held at boot: nothing until released, then a normal click works
    GestureButton b;
    b.begin(true);
    std::vector<Fired> v = run(b, now, {{true, 3000}, {false, 600}});
    CHECK(v.empty());
    v = run(b, now, {{true, 100}, {false, 600}});
    CHECK(one(v, G_SINGLE));
    // the levels it reports
    run(b, now, {{true, 10}});
    CHECK(b.raw() && !b.pressed());
    run(b, now, {{true, 30}});
    CHECK(b.raw() && b.pressed());
    run(b, now, {{false, 900}});
  }
}

// ------------------------------------------------------------------ 2. the board in a box
struct Rig {
  Engine e;
  LiveVoice v;
  LiveChain ch;
  Parser host;
  std::vector<Got> got;
  uint32_t now = 1000;
  static uint32_t s_clock;
  static uint32_t micros() { return s_clock += 3; }
  static void sink(const uint8_t* d, size_t n, void* ctx) { ((Rig*)ctx)->host.feed(d, n, collect, &((Rig*)ctx)->got); }
  static void pass(const Frame& f, void* ctx) { ((Rig*)ctx)->ch.on_frame(f); }
  Rig() {
    e.begin(sink, micros, nullptr, this, "duet_live", DUET_LIVE_VERSION);
    e.set_passthrough(pass, this);
    e.configure_local(H_THIRD_BELOW, 0, 4);  // the sketch's boot: no CONFIG frame from any Mac
    ch.begin(&e, &v, nullptr, nullptr);
    ch.button_begin(false);
    ch.button(now, false);
  }
  void send(uint8_t type, uint8_t seq, const std::vector<uint8_t>& p) {
    std::vector<uint8_t> f(HEADER_LEN + p.size() + 1);
    f.resize(encode(type, seq, p.data(), (uint16_t)p.size(), f.data()));
    e.feed(f.data(), f.size());
  }
  // sample the button every 10 ms for ms (and run the LED decision like the sketch's loop)
  void tick(uint32_t ms, bool pressed) {
    for (uint32_t t = 0; t < ms; t += 10, now += 10) {
      ch.button(now, pressed);
      ch.led_update(now, true, false);
    }
  }
  void click(uint32_t gap_after = 450) {
    tick(80, true);
    tick(gap_after, false);
  }
  void clicks(int n) {
    for (int k = 0; k < n; ++k) {
      tick(80, true);
      tick(k + 1 < n ? 150 : 450, false);
    }
  }
  std::vector<GestureMsg> gestures() const {
    std::vector<GestureMsg> out;
    for (const Got& g : got) {
      GestureMsg m;
      if (g.type == T_GESTURE && parse_gesture(g.payload.data(), (uint16_t)g.payload.size(), &m)) out.push_back(m);
    }
    return out;
  }
  std::vector<TakeState> states() const {
    std::vector<TakeState> out;
    for (const Got& g : got) {
      TakeState s;
      if (g.type == T_TAKE_STATE && parse_take_state(g.payload.data(), (uint16_t)g.payload.size(), &s)) out.push_back(s);
    }
    return out;
  }
  std::vector<LiveNote> notes() const {
    std::vector<LiveNote> out;
    for (const Got& g : got) {
      LiveNote n;
      if (g.type == T_LIVE_NOTE && parse_live_note(g.payload.data(), (uint16_t)g.payload.size(), &n)) out.push_back(n);
    }
    return out;
  }
  // BOARD_QUERY and its answer
  BoardState query(uint8_t seq = 77) { return answer(T_BOARD_QUERY, seq, {}); }
  BoardState answer(uint8_t type, uint8_t seq, const std::vector<uint8_t>& p) {
    got.clear();
    send(type, seq, p);
    BoardState b;
    memset(&b, 0, sizeof(b));
    b.own_mode = 0xEE;  // "no answer" marker
    for (const Got& g : got)
      if (g.type == T_BOARD_STATE && g.seq == seq) parse_board_state(g.payload.data(), (uint16_t)g.payload.size(), &b);
    return b;
  }
  BoardState oled(const std::vector<std::string>& lines, uint16_t ttl_ds, bool breathe = false, uint8_t seq = 5) {
    OledText t;
    memset(&t, 0, sizeof(t));
    t.flags = breathe ? OT_BREATHE : 0;
    t.ttl_ds = ttl_ds;
    for (size_t i = 0; i < lines.size() && i < 4; ++i) snprintf(t.line[i], sizeof(t.line[i]), "%s", lines[i].c_str());
    std::vector<uint8_t> p(OLED_TEXT_LEN);
    pack_oled_text(t, p.data());
    return answer(T_OLED_TEXT, seq, p);
  }
  BoardState rgb(uint8_t r, uint8_t g, uint8_t b, uint8_t mode, uint16_t ttl_ds, uint8_t seq = 6) {
    std::vector<uint8_t> p(RGB_LEN);
    pack_rgb(RgbCmd{r, g, b, mode, ttl_ds}, p.data());
    return answer(T_RGB, seq, p);
  }
  void beat() { send(T_HOST_BEAT, 0, {}); }
};
uint32_t Rig::s_clock = 0;

// The fake melody as the real microphone gives it (32-bit I2S words)
static void sing(Rig& r, uint32_t hops = 500) {
  int32_t raw[PT_HOP];
  int16_t h[PT_HOP];
  for (uint32_t k = 0; k < hops; ++k) {
    fake16_fill(k * PT_HOP, h, PT_HOP);
    for (int i = 0; i < PT_HOP; ++i) raw[i] = (int32_t)h[i] * 65536;
    r.ch.hop_raw(raw);
  }
}
// The speaker side until the take is over.
static std::vector<int16_t> play(Rig& r, int max_blocks = 100000) {
  std::vector<int16_t> out;
  int16_t lr[2 * SY_PLAY_BLOCK];
  r.v.start();
  for (int b = 0; b < max_blocks && r.ch.play_block(lr); ++b)
    for (int i = 0; i < SY_PLAY_BLOCK; ++i) out.push_back(lr[2 * i]);
  return out;
}

// The take of the fake melody after cleaning and its third_below harmony (test_take.cpp TAKE_NOTES / TAKE_HARM).
static const int TAKE_N = 11;
static const uint32_t TAKE_NOTES[TAKE_N][3] = {
    {60, 96, 464},   {60, 592, 976},   {67, 1088, 1968}, {69, 2096, 2976}, {67, 3088, 3968}, {65, 4096, 4464},
    {65, 4592, 4976}, {64, 5088, 5968}, {62, 6096, 6464}, {62, 6592, 6976}, {60, 7088, 7968},
};
static const int TAKE_HARM[TAKE_N] = {57, 57, 64, 65, 64, 62, 62, 60, 59, 59, 57};
static bool is_the_take_with_harmony(const std::vector<LiveNote>& v) {
  if (v.size() != 4u * TAKE_N) return false;
  for (int i = 0; i < TAKE_N; ++i) {
    const LiveNote* n = &v[4 * i];
    if (n[0].kind != LN_HEARD_ON || n[0].midi != TAKE_NOTES[i][0] || n[0].t_ms != TAKE_NOTES[i][1]) return false;
    if (n[1].kind != LN_SUNG_ON || n[1].midi != TAKE_HARM[i] || n[1].t_ms != TAKE_NOTES[i][1]) return false;
    if (n[2].kind != LN_HEARD_OFF || n[2].midi != TAKE_NOTES[i][0] || n[2].t_ms != TAKE_NOTES[i][2]) return false;
    if (n[3].kind != LN_SUNG_OFF || n[3].midi != TAKE_HARM[i] || n[3].t_ms != TAKE_NOTES[i][2]) return false;
  }
  return true;
}

// ------------------------------------------------------------------ 3. Monday's safety net: no Mac at all
static void test_no_mac() {
  std::unique_ptr<Rig> rp(new Rig);
  Rig& r = *rp;
  r.tick(100, false);
  CHECK(!r.ch.host_present());
  // single: recording with the real microphone
  r.got.clear();
  r.click();
  std::vector<GestureMsg> g = r.gestures();
  CHECK(r.ch.take_state() == TS_RECORDING && r.ch.want_mic() && !r.ch.speaker_wanted());
  CHECK(g.size() == 1 && g[0].gesture == G_SINGLE && (g[0].flags & GF_ACTED) && !(g[0].flags & GF_HOST_PRESENT));
  // the synth is muted while recording: no synth command is queued, the speaker is not wanted, SYNTH_NOTE is ignored
  sing(r);
  r.send(T_SYNTH_NOTE, 0, {69, 100});
  SynthCmd c;
  CHECK(!r.v.q.pop(&c) && !r.ch.speaker_wanted() && !r.ch.singing());
  // single while recording: stop at the press, play back with harmony on the board's synth
  r.got.clear();
  r.tick(40, true);
  CHECK(r.ch.take_state() == TS_PLAYING && r.ch.speaker_wanted() && !r.ch.want_mic());
  r.tick(60, true);
  r.tick(450, false);
  r.got.clear();
  std::vector<int16_t> pcm = play(r);
  CHECK(is_the_take_with_harmony(r.notes()) && r.ch.take_state() == TS_IDLE);
  int peak = 0;
  for (int16_t x : pcm) peak = std::max(peak, std::abs((int)x));
  if (g_dump) printf("no Mac: playback %zu samples, peak %d\n", pcm.size(), peak);
  CHECK(peak > 2000);
  // double: the last take again (M2 PLAY on the screen)
  r.got.clear();
  r.clicks(2);
  CHECK(r.ch.take_state() == TS_PLAYING && r.ch.play_module() == 2);
  BoardState b = r.query();
  CHECK(std::string(b.text).find("M2 PLAY") == 0 && !(b.flags & BF_HOST_PRESENT) && !(b.flags & BF_SCREEN_HOST));
  r.got.clear();
  play(r);
  CHECK(is_the_take_with_harmony(r.notes()));
  // a new recording after that replay, stopped by the Mac's STOP_PLAY: its playback is M1 again (not a stale M2)
  r.click();
  CHECK(r.ch.take_state() == TS_RECORDING && r.ch.play_module() == 1);
  sing(r);
  r.send(T_TAKE_CTRL, 1, {TK_CMD_STOP_PLAY, 0, 30, 0});
  CHECK(r.ch.take_state() == TS_PLAYING && std::string(r.query().text).find("M1 PLAY") == 0);
  play(r);
  // triple: nothing but the note on the screen, for 3 s
  r.got.clear();
  r.clicks(3);
  g = r.gestures();
  CHECK(g.size() == 1 && g[0].gesture == G_TRIPLE && (g[0].flags & GF_ACTED) && r.ch.take_state() == TS_IDLE);
  b = r.query();
  CHECK(b.own_mode == OWN_M3 && std::string(b.text) == "M3\nneeds Mac");
  r.tick(3000, false);
  b = r.query();
  CHECK(b.own_mode == OWN_NORMAL && std::string(b.text).find("READY") == 0);
  // long: the quiet screen; then single records again and leaves it
  r.got.clear();
  r.tick(900, true);
  r.tick(100, false);
  g = r.gestures();
  b = r.query();
  CHECK(g.size() == 1 && g[0].gesture == G_LONG && (g[0].flags & GF_ACTED) && b.own_mode == OWN_CAT &&
        std::string(b.text) == "CAT" && r.ch.take_state() == TS_IDLE);
  // many: reported, nothing changes
  r.got.clear();
  r.clicks(5);
  g = r.gestures();
  CHECK(g.size() == 1 && g[0].gesture == G_MANY && g[0].clicks == 5 && !(g[0].flags & GF_ACTED) &&
        r.ch.own_mode() == OWN_CAT && r.states().empty());
  r.click();
  CHECK(r.ch.take_state() == TS_RECORDING && r.ch.own_mode() == OWN_NORMAL);
  r.tick(40, true);
  r.tick(500, false);
  CHECK(r.ch.take_state() == TS_IDLE);  // nothing sung: no notes, nothing plays
  // no frame from any host was needed for any of this (the rig never sent one)
}

// ------------------------------------------------------------------ 4. a Mac is present (HOST_BEAT)
static void test_with_mac() {
  std::unique_ptr<Rig> rp(new Rig);
  Rig& r = *rp;
  r.tick(100, false);
  BoardState b = r.query();
  CHECK(!(b.flags & BF_HOST_PRESENT) && !(b.flags & BF_BEAT_SEEN) && b.beat_age_ms == 0xFFFFFFFFu);
  r.beat();
  r.tick(10, false);
  b = r.query();
  CHECK((b.flags & BF_HOST_PRESENT) && (b.flags & BF_BEAT_SEEN) && b.beat_age_ms <= 10);
  // a take to replay (recorded by the button, which acts with a Mac too)
  r.click();
  CHECK(r.ch.take_state() == TS_RECORDING);
  sing(r);
  r.tick(40, true);
  r.tick(500, false);
  CHECK(r.ch.take_state() == TS_PLAYING);
  play(r);
  // double / triple / long: reported only, with host_present
  auto beat_every_second = [&](uint32_t ms) {
    for (uint32_t t = 0; t < ms; t += 100) {
      if (t % 1000 == 0) r.beat();
      r.tick(100, false);
    }
  };
  for (int n : {2, 3}) {
    r.beat();
    r.got.clear();
    r.clicks(n);
    std::vector<GestureMsg> g = r.gestures();
    CHECK(g.size() == 1 && g[0].gesture == (n == 2 ? G_DOUBLE : G_TRIPLE) && (g[0].flags & GF_HOST_PRESENT) &&
          !(g[0].flags & GF_ACTED) && r.ch.take_state() == TS_IDLE && r.ch.own_mode() == OWN_NORMAL &&
          r.states().empty());
  }
  r.beat();
  r.got.clear();
  r.tick(900, true);
  r.tick(50, false);
  std::vector<GestureMsg> g = r.gestures();
  CHECK(g.size() == 1 && g[0].gesture == G_LONG && !(g[0].flags & GF_ACTED) && r.ch.own_mode() == OWN_NORMAL);
  // the READY hint follows presence
  b = r.query();
  CHECK(std::string(b.text).find("1x = record") != std::string::npos);
  // single still records with a Mac (the board acts by itself, the Mac only watches)
  r.beat();
  r.got.clear();
  r.click();
  g = r.gestures();
  CHECK(r.ch.take_state() == TS_RECORDING && g.size() == 1 && (g[0].flags & GF_ACTED) && (g[0].flags & GF_HOST_PRESENT));
  sing(r);
  r.tick(40, true);
  r.tick(500, false);
  CHECK(r.ch.take_state() == TS_PLAYING);
  play(r);
  // beats every second keep it present for a long time
  beat_every_second(10000);
  CHECK(r.ch.host_present());
  // the beats stop: present for 3 s after the last one, then a double click replays on the board again
  r.beat();
  r.tick(2900, false);
  CHECK(r.ch.host_present());
  r.tick(200, false);
  CHECK(!r.ch.host_present());
  b = r.query();
  CHECK(!(b.flags & BF_HOST_PRESENT) && (b.flags & BF_BEAT_SEEN) && b.beat_age_ms >= 3000);
  r.got.clear();
  r.clicks(2);
  g = r.gestures();
  CHECK(g.size() == 1 && !(g[0].flags & GF_HOST_PRESENT) && (g[0].flags & GF_ACTED) && r.ch.take_state() == TS_PLAYING);
}

// ------------------------------------------------------------------ 5. the Mac's screen text
static void test_oled() {
  std::unique_ptr<Rig> rp(new Rig);
  Rig& r = *rp;
  r.tick(100, false);
  BoardState b = r.query(3);
  CHECK(b.own_mode == OWN_NORMAL && !(b.flags & BF_SCREEN_HOST) && std::string(b.text) == "Duet\n1x = record" &&
        b.n_lines == 2 && b.screen_ttl_ms == 0 && b.screen_crc == crc32_bytes(0, (const uint8_t*)b.text, b.text_len));
  // 4 lines, 2 s: the answer has the same seq and shows them; the CRC is of "\n".join(lines)
  b = r.oled({"Module 2", "piano_cello", "", "1/4"}, 20, false, 9);
  const std::string want = "Module 2\npiano_cello\n\n1/4";
  CHECK(b.own_mode != 0xEE && (b.flags & BF_SCREEN_HOST) && !(b.flags & BF_BREATHE) && std::string(b.text) == want &&
        b.n_lines == 4 && b.screen_crc == crc32_bytes(0, (const uint8_t*)want.data(), want.size()) &&
        b.screen_ttl_ms == 2000);
  if (g_dump) printf("oled: crc %08x of \"Module 2\\npiano_cello\\n\\n1/4\"\n", (unsigned)b.screen_crc);
  CHECK(b.screen_crc == 0x1c9c65fbu);  // zlib.crc32(b"Module 2\npiano_cello\n\n1/4") in Python
  // the time-to-live runs on the button's clock; at the end the board's own screen is back
  r.tick(1500, false);
  b = r.query();
  CHECK((b.flags & BF_SCREEN_HOST) && b.screen_ttl_ms == 500);
  r.tick(500, false);
  b = r.query();
  CHECK(!(b.flags & BF_SCREEN_HOST) && std::string(b.text) == "Duet\n1x = record" && b.screen_ttl_ms == 0);
  // breathe, sanitising, a refresh before expiry, ttl 0 hands back at once
  std::string s21 = "abcdefghijklmnopqrstu";
  std::vector<uint8_t> p(OLED_TEXT_LEN, 0);
  p[0] = OT_BREATHE;
  put_u16(p.data() + 1, 50);
  const char* l0 = "caf\xc3\xa9\t!";  // non-ASCII and a control character -> '?'
  memcpy(p.data() + 3, l0, strlen(l0));
  memcpy(p.data() + 3 + 21, s21.data(), 21);  // a full 21-character line (no NUL in the frame)
  b = r.answer(T_OLED_TEXT, 10, p);
  CHECK((b.flags & BF_BREATHE) && std::string(b.text) == "caf\?\?\?!\n" + s21 + "\n\n");
  r.tick(4000, false);
  b = r.oled({"again"}, 50);
  r.tick(4000, false);
  b = r.query();
  CHECK((b.flags & BF_SCREEN_HOST) && std::string(b.text) == "again\n\n\n");
  b = r.oled({"gone"}, 0);
  CHECK(!(b.flags & BF_SCREEN_HOST) && std::string(b.text).find("Duet") == 0);
  // the Mac's text is shown over the board's own screens too (recording here), and goes back to them
  r.click();
  CHECK(r.ch.take_state() == TS_RECORDING);
  b = r.oled({"M1 REC (Mac)"}, 10);
  CHECK(std::string(b.text) == "M1 REC (Mac)\n\n\n");
  r.tick(1000, false);
  b = r.query();
  CHECK(std::string(b.text).find("M1 REC\n") == 0);
  // the screen task's report: drawn_crc / count (the sketch calls screen_drawn after each I2C frame)
  CHECK(b.drawn_count == 0 && b.drawn_crc == 0 && !(b.flags & BF_OLED_HW));
  r.ch.set_oled_hw(true);
  r.ch.screen_drawn(b.screen_crc);
  b = r.query();
  CHECK((b.flags & BF_OLED_HW) && b.drawn_count == 1 && b.drawn_crc == b.screen_crc);
  // a malformed OLED_TEXT (wrong length) is not a frame at all
  r.got.clear();
  r.send(T_OLED_TEXT, 11, std::vector<uint8_t>(OLED_TEXT_LEN - 1, 'x'));
  CHECK(r.got.empty());
}

// ------------------------------------------------------------------ 6. the LED: 0.6.1's colours and the Mac's
static void test_led() {
  std::unique_ptr<Rig> rp(new Rig);
  Rig& r = *rp;
  auto led = [&](uint32_t t, bool alive, bool err) { return r.ch.led_update(t, alive, err); };
  auto is = [](const LedOut& o, int R, int G, int B, uint8_t src) {
    return o.r == R && o.g == G && o.b == B && o.src == src;
  };
  // 0.6.1's own table (no Mac colour in force)
  CHECK(is(led(0, false, false), 0, 0, 12, RGBS_OWN) && is(led(60, false, false), 0, 0, 0, RGBS_OWN));  // no host
  CHECK(is(led(0, true, false), 0, 0, 12, RGBS_OWN));                                                   // host talks
  CHECK(is(led(0, true, true), 0, 0, 0, RGBS_ERROR) && is(led(100, false, true), 24, 0, 0, RGBS_ERROR));  // error
  r.send(T_LIVE_CTRL, 1, {LC_LISTEN | LC_FAKE, 100, 0, 0});
  CHECK(is(led(0, true, false), 8, 8, 8, RGBS_OWN));  // listening
  r.send(T_LIVE_CTRL, 1, {0, 100, 0, 0});
  r.send(T_LED, 0, {1});
  CHECK(is(led(0, true, false), 0, 24, 0, RGBS_OWN));  // the old LED command, while the host talks
  CHECK(is(led(0, false, false), 0, 0, 12, RGBS_OWN));
  r.send(T_LED, 0, {2});
  CHECK(is(led(0, true, false), 0, 0, 0, RGBS_OWN) && is(led(250, true, false), 0, 24, 0, RGBS_OWN));
  r.send(T_LED, 0, {0});
  CHECK(is(led(0, true, false), 0, 0, 0, RGBS_OWN));
  r.send(T_TAKE_CTRL, 1, {TK_CMD_START, TK_FAKE | TK_MELODY | TK_HARMONY, 30, 0});
  // 0.7.0 on purpose: recording now beats the old LED command too (0.6.1: the LED command came first)
  CHECK(is(led(0, true, false), 4, 0, 12, RGBS_RECORDING) && is(led(250, true, false), 24, 0, 12, RGBS_RECORDING));
  for (int k = 0; k < 500; ++k) r.ch.hop_fake();
  r.send(T_TAKE_CTRL, 1, {TK_CMD_STOP_PLAY, 0, 30, 0});
  r.send(T_LED, 0, {0xFF});  // > 2 = off (0.6.1)
  CHECK(r.ch.take_state() == TS_PLAYING && is(led(0, true, false), 0, 0, 0, RGBS_OWN));
  r.got.clear();
  // the Mac's colour: capped to 24, steady; recording and errors keep priority
  r.tick(10, false);
  BoardState b = r.rgb(255, 128, 0, RGB_STEADY, 30);
  CHECK(b.own_mode != 0xEE && b.rgb_ttl_ms == 3000 && b.target[0] == 24 && b.target[1] == 12 && b.target[2] == 0);
  LedOut o = led(r.now, true, false);
  CHECK(is(o, 24, 12, 0, RGBS_HOST) && o.mode == RGB_STEADY);
  b = r.query();
  CHECK(b.rgb_src == RGBS_HOST && b.rgb_mode == RGB_STEADY && b.shown[0] == 24 && b.shown[1] == 12 && b.shown[2] == 0);
  CHECK(is(led(r.now, true, true), 0, 0, 0, RGBS_ERROR) || is(led(r.now, true, true), 24, 0, 0, RGBS_ERROR));
  r.send(T_TAKE_CTRL, 1, {TK_CMD_STOP_PLAYBACK, 0, 30, 0});
  r.send(T_TAKE_CTRL, 1, {TK_CMD_START, TK_FAKE | TK_MELODY | TK_HARMONY, 30, 0});
  CHECK(led(r.now, true, false).src == RGBS_RECORDING);
  r.send(T_TAKE_CTRL, 1, {TK_CMD_STOP, 0, 30, 0});
  CHECK(led(r.now, true, false).src == RGBS_HOST);
  // breathe: between 15 % and 100 % of the capped colour over 3 s
  b = r.rgb(0, 0, 255, RGB_BREATHE, 100);
  int lo = 99, hi = 0;
  for (uint32_t t = 0; t < 3000; t += 10) {
    o = led(r.now + t, true, false);
    lo = std::min(lo, (int)o.b);
    hi = std::max(hi, (int)o.b);
    if (o.src != RGBS_HOST || o.mode != RGB_BREATHE || o.r || o.g) lo = -1;
  }
  CHECK(lo == 4 && hi == 24);
  // off while in force: dark; then the time-to-live ends and the board's own colour is back
  b = r.rgb(10, 10, 10, RGB_OFF, 10);
  CHECK(is(led(r.now, true, false), 0, 0, 0, RGBS_HOST));
  r.tick(990, false);
  CHECK(led(r.now, true, false).src == RGBS_HOST);
  r.tick(20, false);
  CHECK(is(led(r.now, true, false), 0, 0, 0, RGBS_OWN));  // the board's own: the old LED command "off" (above)
  CHECK(is(led(r.now, false, false), 0, 0, 12, RGBS_OWN) || is(led(r.now, false, false), 0, 0, 0, RGBS_OWN));
  led(r.now, true, false);
  b = r.query();
  CHECK(b.rgb_ttl_ms == 0 && b.rgb_src == RGBS_OWN && b.shown[0] == 0 && b.shown[1] == 0 && b.shown[2] == 0);
  // ttl 0 hands back at once; an unknown mode is steady
  r.rgb(255, 255, 255, 7, 50);
  CHECK(is(led(r.now, true, false), 24, 24, 24, RGBS_HOST));
  r.rgb(255, 255, 255, RGB_STEADY, 0);
  CHECK(led(r.now, true, false).src == RGBS_OWN);
}

// ------------------------------------------------------------------ 7. the frames
static void test_frames() {
  CHECK(T_HOST_BEAT == 0x1C && T_OLED_TEXT == 0x1D && T_RGB == 0x1E && T_BOARD_QUERY == 0x1F && T_GESTURE == 0x2C &&
        T_BOARD_STATE == 0x2D);
  uint16_t lo, hi;
  CHECK(len_range(T_HOST_BEAT, &lo, &hi) && lo == 0 && hi == 0);
  CHECK(len_range(T_OLED_TEXT, &lo, &hi) && lo == 87 && hi == 87 && OLED_TEXT_LEN == 87);
  CHECK(len_range(T_RGB, &lo, &hi) && lo == 6 && hi == 6);
  CHECK(len_range(T_BOARD_QUERY, &lo, &hi) && lo == 0 && hi == 0);
  CHECK(len_range(T_GESTURE, &lo, &hi) && lo == 8 && hi == 8);
  CHECK(len_range(T_BOARD_STATE, &lo, &hi) && lo == 44 && hi == 44 + 132);
  CHECK(BOARD_STATE_MAX <= MAX_DEVICE_PAYLOAD);
  uint8_t p[BOARD_STATE_MAX];
  GestureMsg g{G_TRIPLE, GF_ACTED | GF_IMMEDIATE, 3, TS_PLAYING, 0x01020304u}, g2;
  pack_gesture(g, p);
  const uint8_t want[8] = {3, 5, 3, 2, 4, 3, 2, 1};
  CHECK(memcmp(p, want, 8) == 0 && parse_gesture(p, 8, &g2) && g2.gesture == 3 && g2.t_ms == 0x01020304u);
  RgbCmd c{1, 2, 3, RGB_BREATHE, 0x0102}, c2;
  pack_rgb(c, p);
  CHECK(p[0] == 1 && p[3] == 2 && p[4] == 2 && p[5] == 1 && parse_rgb(p, 6, &c2) && c2.ttl_ds == 0x0102 && c2.b == 3);
  BoardState b, b2;
  memset(&b, 0, sizeof(b));
  b.flags = BF_HOST_PRESENT | BF_BTN_RAW;
  b.screen_crc = 0xAABBCCDDu;
  b.beat_age_ms = 0xFFFFFFFFu;
  b.gestures = 513;
  b.uptime_ms = 99;
  b.text_len = 5;
  memcpy(b.text, "ab\ncd", 6);
  const size_t n = pack_board_state(b, p);
  CHECK(n == 49 && p[12] == 0xDD && p[15] == 0xAA && p[36] == 1 && p[37] == 2 && memcmp(p + 44, "ab\ncd", 5) == 0);
  CHECK(parse_board_state(p, (uint16_t)n, &b2) && b2.text_len == 5 && std::string(b2.text) == "ab\ncd" &&
        b2.gestures == 513 && b2.uptime_ms == 99 && b2.beat_age_ms == 0xFFFFFFFFu && b2.flags == b.flags);
  CHECK(!parse_board_state(p, 43, &b2) && !parse_board_state(p, BOARD_STATE_MAX + 1, &b2));
  // the longest own screen text fits BOARD_STATE (6 lines of 21 + 5 '\n' = 131 <= 132)
  CHECK(6 * 21 + 5 <= BOARD_STATE_TEXT_MAX);
  // the 0.6.1 frames are untouched
  CHECK(len_range(T_TAKE_CTRL, &lo, &hi) && lo == 4 && hi == 6 && len_range(T_SIM_BUTTON, &lo, &hi) && lo == 1);
}

int main(int argc, char** argv) {
  for (int k = 1; k < argc; ++k)
    if (strcmp(argv[k], "--dump") == 0) g_dump = true;
  test_gesture_button();
  test_no_mac();
  test_with_mac();
  test_oled();
  test_led();
  test_frames();
  printf("board tests: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
