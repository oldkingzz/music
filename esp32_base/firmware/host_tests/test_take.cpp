// Host unit tests of the take mode of sketch duet_live (DuetCore duet_take.h and LiveChain's take part): the
// team's cleanRecording and button edges, the TAKE_CTRL / TAKE_STATE frames, a take of the fake melody (record,
// clean, harmonize, play back with two voices), refusal rules, stop / replay, an empty take, the limits, and the
// button state machine on a fake clock, and (0.5.0) the playback settings transpose / tempo. Built with sanitizers
// by build_and_test.sh.
//   test_take            the tests
//   test_take --dump     also print the measured lists
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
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

struct Got {
  uint8_t type, seq;
  std::vector<uint8_t> payload;
};
static void collect(const Frame& f, void* ctx) {
  ((std::vector<Got>*)ctx)->push_back(Got{f.type, f.seq, std::vector<uint8_t>(f.payload, f.payload + f.len)});
}
static std::vector<uint8_t> frame(uint8_t type, uint8_t seq, const std::vector<uint8_t>& payload) {
  std::vector<uint8_t> out(HEADER_LEN + payload.size() + 1);
  size_t n = encode(type, seq, payload.data(), (uint16_t)payload.size(), out.data());
  out.resize(n);
  return out;
}

// The board in a box: engine, chain, voice; the speaker side is driven by hand (play()).
struct Rig {
  Engine e;
  LiveVoice v;
  LiveChain ch;
  Parser host;
  std::vector<Got> got;
  static uint32_t s_clock;
  static uint32_t micros() { return s_clock += 3; }
  static void sink(const uint8_t* d, size_t n, void* ctx) { ((Rig*)ctx)->host.feed(d, n, collect, &((Rig*)ctx)->got); }
  static void pass(const Frame& f, void* ctx) { ((Rig*)ctx)->ch.on_frame(f); }
  Rig() {
    e.begin(sink, micros, nullptr, this, "duet_live", "0.6.0");
    e.set_passthrough(pass, this);
    ch.begin(&e, &v, nullptr, nullptr);
  }
  void send(uint8_t type, uint8_t seq, const std::vector<uint8_t>& p) {
    std::vector<uint8_t> f = frame(type, seq, p);
    e.feed(f.data(), f.size());
  }
  void config(uint8_t plugin) { send(T_CONFIG, 0, {plugin, 0, 4, 0, 0, 0, 0, 0}); }
  void live(uint8_t flags) { send(T_LIVE_CTRL, 0, {flags, 100, 0, 0}); }
  // TAKE_CTRL (the old 4-byte payload) and its answer
  TakeState take(uint8_t cmd, uint8_t flags = TK_MELODY | TK_HARMONY, uint8_t vol = 30, uint8_t seq = 9) {
    return take_payload(seq, {cmd, flags, vol, 0});
  }
  // TAKE_CTRL with the playback settings (the 6-byte payload of 0.5.0)
  TakeState take6(uint8_t cmd, int transpose, int tempo, uint8_t flags = TK_MELODY | TK_HARMONY, uint8_t vol = 30,
                  uint8_t seq = 10) {
    return take_payload(seq, {cmd, flags, vol, 0, (uint8_t)(int8_t)transpose, (uint8_t)tempo});
  }
  TakeState take_payload(uint8_t seq, const std::vector<uint8_t>& p) {
    got.clear();
    send(T_TAKE_CTRL, seq, p);
    TakeState s{};
    s.tempo = 0xEE;  // "no answer" marker
    for (const Got& g : got)
      if (g.type == T_TAKE_STATE && g.seq == seq) {
        CHECK(g.payload.size() == TAKE_STATE_LEN);
        parse_take_state(g.payload.data(), (uint16_t)g.payload.size(), &s);
      }
    return s;
  }
  // The speaker side until the take is over (or max blocks); returns the rendered mono samples.
  std::vector<int16_t> play(int max_blocks = 100000) {
    std::vector<int16_t> out;
    int16_t lr[2 * SY_PLAY_BLOCK];
    v.start();
    for (int b = 0; b < max_blocks && ch.play_block(lr); ++b)
      for (int i = 0; i < SY_PLAY_BLOCK; ++i) out.push_back(lr[2 * i]);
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
};
uint32_t Rig::s_clock = 0;

static std::vector<LiveNote> notes_of(const std::vector<Got>& v) {
  std::vector<LiveNote> out;
  for (const Got& g : v) {
    LiveNote n;
    if (g.type == T_LIVE_NOTE && parse_live_note(g.payload.data(), (uint16_t)g.payload.size(), &n)) out.push_back(n);
  }
  return out;
}
static void dump_notes(const char* name, const std::vector<LiveNote>& v) {
  printf("%s (%zu events): {", name, v.size());
  for (size_t i = 0; i < v.size(); ++i) printf("%s{%u,%u,%u}", i ? "," : "", v[i].kind, v[i].midi, (unsigned)v[i].t_ms);
  printf("}\n");
}
// The fake melody as the real-microphone path gets it (32-bit I2S words)
static void raw_fake_hop(uint32_t k, int32_t* raw) {
  int16_t h[PT_HOP];
  fake16_fill(k * PT_HOP, h, PT_HOP);
  for (int i = 0; i < PT_HOP; ++i) raw[i] = (int32_t)h[i] * 65536;
}

// ------------------------------------------------------------------ 1. their cleanRecording
static void test_clean() {
  CHECK(TK_MIN_NOTE_MS == 100 && TK_MERGE_GAP_MS == 120 && TK_LONG_PRESS_MS == 800 && TK_MAX_EVENTS == 4000 &&
        TK_DOUBLE_CLICK_MS == 450 && TK_MAX_MS == 120000);
  // notes {on, off, midi}: a blip (99 ms) is dropped, 100 ms is kept; 60 again 120 ms later merges, 121 ms does not
  const uint32_t notes[][3] = {{0, 300, 60}, {420, 600, 60}, {600, 699, 62}, {800, 900, 64}, {1021, 1200, 64},
                               {1300, 1400, 67}, {1450, 1460, 67}, {1500, 1700, 67}};
  std::vector<TakeEvt> ev;
  for (const auto& n : notes) {
    ev.push_back(TakeEvt{n[0], (uint8_t)n[2], 90, 1, 0});
    ev.push_back(TakeEvt{n[1], (uint8_t)n[2], 0, 0, 0});
  }
  const int n = take_clean(ev.data(), (int)ev.size());
  // 0-300 + 420-600 (gap 120) -> 0-600; 600-699 (62, 99 ms) dropped; 800-900, 1021-1200 (gap 121) stay apart;
  // 1450-1460 dropped first, then 1300-1400 and 1500-1700 (gap 100) merge -> 1300-1700
  const uint32_t want[][3] = {{0, 600, 60}, {800, 900, 64}, {1021, 1200, 64}, {1300, 1700, 67}};
  bool ok = n == 8;
  for (int i = 0; ok && i < 4; ++i)
    ok = ev[2 * i].ms == want[i][0] && ev[2 * i + 1].ms == want[i][1] && ev[2 * i].note == want[i][2] &&
         ev[2 * i].on == 1 && ev[2 * i + 1].on == 0;
  CHECK(ok);
  CHECK(take_clean(ev.data(), 0) == 0);
}

// ------------------------------------------------------------------ 2. their button edges
static void test_button_edges() {
  TakeButton b;  // released
  bool s = false, l = false;
  b.step(0, true, &s, &l);
  CHECK(!s && !l);
  b.step(10, false, &s, &l);  // press at 10
  CHECK(!s && !l);
  b.step(809, false, &s, &l);
  CHECK(!s && !l);
  b.step(810, false, &s, &l);  // held 800 ms: long, once
  CHECK(!s && l);
  b.step(900, false, &s, &l);
  CHECK(!s && !l);
  b.step(910, true, &s, &l);  // release after a long press: no short press
  CHECK(!s && !l);
  b.step(1000, false, &s, &l);
  b.step(1100, true, &s, &l);  // 100 ms press: short on release
  CHECK(s && !l);
  TakeButton held;
  held.begin(false);  // held at boot: ignored until released
  held.step(5000, false, &s, &l);
  CHECK(!s && !l);
  held.step(5010, true, &s, &l);
  CHECK(!s && !l);
}

// ------------------------------------------------------------------ 3. frames
static void test_frames() {
  CHECK(T_TAKE_CTRL == 0x1A && T_SIM_BUTTON == 0x1B && T_TAKE_STATE == 0x2B && LN_TAKE == 0x08);
  uint16_t lo = 0, hi = 0;
  CHECK(len_range(T_TAKE_CTRL, &lo, &hi) && lo == 4 && hi == 6);
  CHECK(len_range(T_SIM_BUTTON, &lo, &hi) && lo == 1 && hi == 1);
  CHECK(len_range(T_TAKE_STATE, &lo, &hi) && lo == 16 && hi == 18);
  CHECK(TAKE_CTRL_LEN == 6 && TAKE_CTRL_LEN_V1 == 4 && TAKE_STATE_LEN == 18 && TAKE_STATE_LEN_V1 == 16);
  uint8_t b[18];
  TakeCtrl c{TK_CMD_START, TK_FAKE | TK_MELODY, 55, 90, -7, 150}, c2;
  pack_take_ctrl(c, b);
  CHECK(b[0] == 1 && b[1] == 3 && b[2] == 55 && b[3] == 90 && b[4] == 0xF9 && b[5] == 150);
  CHECK(parse_take_ctrl(b, 6, &c2) && c2.cmd == 1 && c2.flags == 3 && c2.volume == 55 && c2.bpm == 90 &&
        c2.transpose == -7 && c2.tempo == 150);
  // the old 4-byte payload: transpose 0, tempo 100
  CHECK(parse_take_ctrl(b, 4, &c2) && c2.cmd == 1 && c2.flags == 3 && c2.volume == 55 && c2.bpm == 90 &&
        c2.transpose == 0 && c2.tempo == 100);
  CHECK(!parse_take_ctrl(b, 3, &c2) && !parse_take_ctrl(b, 5, &c2) && !parse_take_ctrl(b, 7, &c2));
  TakeState s{TS_PLAYING, TR_OK, TK_MELODY | TF_REPLY, 30, 14, 15, 0x01020304u, 0x0A0B0C0Du, -12, 200}, s2;
  pack_take_state(s, b);
  const uint8_t want[18] = {2, 1, 0x82, 30, 14, 0, 15, 0, 4, 3, 2, 1, 0x0D, 0x0C, 0x0B, 0x0A, 0xF4, 200};
  CHECK(memcmp(b, want, 18) == 0);
  CHECK(parse_take_state(b, 18, &s2) && s2.state == 2 && s2.result == 1 && s2.flags == 0x82 && s2.volume == 30 &&
        s2.notes == 14 && s2.raw_notes == 15 && s2.pos_ms == 0x01020304u && s2.dur_ms == 0x0A0B0C0Du &&
        s2.transpose == -12 && s2.tempo == 200);
  // a firmware before 0.5.0 sends 16 bytes: the same fields, transpose 0, tempo 100
  CHECK(parse_take_state(b, 16, &s2) && s2.notes == 14 && s2.dur_ms == 0x0A0B0C0Du && s2.transpose == 0 &&
        s2.tempo == 100);
  CHECK(!parse_take_state(b, 15, &s2) && !parse_take_state(b, 17, &s2));
  // both TAKE_CTRL lengths cross the framed parser; 5 bytes passes the header range but is not a TAKE_CTRL
  {
    std::unique_ptr<Rig> r(new Rig);
    CHECK(r->take(TK_CMD_QUERY).tempo == 100 && r->take6(TK_CMD_QUERY, 0, 100).tempo == 100);
    r->got.clear();
    r->send(T_TAKE_CTRL, 11, {TK_CMD_QUERY, 0, 30, 0, 0});
    CHECK(r->got.empty());
  }
}

// ------------------------------------------------------------------ 4. a take of the fake melody
// One 8 s loop (500 hops): her 14 notes as the tracker gives them (the HEARD events of PIN_CHAIN in test_live.cpp),
// {midi, on_ms, off_ms}.
static const uint32_t RAW_NOTES[14][3] = {
    {60, 96, 464},    {60, 592, 976},   {67, 1088, 1472}, {67, 1584, 1968}, {69, 2096, 2480},
    {69, 2592, 2976}, {67, 3088, 3968}, {65, 4096, 4464}, {65, 4592, 4976}, {64, 5088, 5472},
    {64, 5584, 5968}, {62, 6096, 6464}, {62, 6592, 6976}, {60, 7088, 7968},
};
// After their cleanRecording: 11 notes. The tracker leaves 112 ms between the repeated 67 67, 69 69 and 64 64
// (128 ms between 60 60, 65 65, 62 62), and their MERGE_GAP_MS is 120, so those three pairs become one note each.
static const int TAKE_N = 11;
static const uint32_t TAKE_NOTES[TAKE_N][3] = {
    {60, 96, 464},   {60, 592, 976},   {67, 1088, 1968}, {69, 2096, 2976}, {67, 3088, 3968}, {65, 4096, 4464},
    {65, 4592, 4976}, {64, 5088, 5968}, {62, 6096, 6464}, {62, 6592, 6976}, {60, 7088, 7968},
};
static const int TAKE_HARM[TAKE_N] = {57, 57, 64, 65, 64, 62, 62, 60, 59, 59, 57};  // third_below in C
static const uint32_t TAKE_HOPS = 500;

// The playback events expected for these notes (LN_TAKE flags): per note HEARD_ON, SUNG_ON at on, HEARD_OFF, SUNG_OFF
// at off (melody / harmony as chosen).
// With playback settings: every note + transpose, every time * 100 / tempo (rounded down), as the board plays it.
static std::vector<LiveNote> expected_playback(bool mel, bool harm, int transpose = 0, int tempo = 100) {
  std::vector<LiveNote> v;
  for (int i = 0; i < TAKE_N; ++i) {
    const uint8_t m = (uint8_t)(TAKE_NOTES[i][0] + transpose), h = (uint8_t)(TAKE_HARM[i] + transpose);
    const uint32_t on = TAKE_NOTES[i][1] * 100 / tempo, off = TAKE_NOTES[i][2] * 100 / tempo;
    if (mel) v.push_back(LiveNote{LN_HEARD_ON, m, 0, LN_TAKE, on});
    if (harm) v.push_back(LiveNote{LN_SUNG_ON, h, 0, LN_TAKE, on});
    if (mel) v.push_back(LiveNote{LN_HEARD_OFF, m, 0, LN_TAKE, off});
    if (harm) v.push_back(LiveNote{LN_SUNG_OFF, h, 0, LN_TAKE, off});
  }
  return v;
}
// Every ON has its OFF (same voice, same note), never an OFF without an ON: no voice is left sounding.
static bool paired(const std::vector<LiveNote>& v) {
  int open[2][128] = {};
  for (const LiveNote& n : v) {
    const int voice = (n.kind == LN_SUNG_ON || n.kind == LN_SUNG_OFF) ? 1 : 0;
    const bool on = n.kind == LN_HEARD_ON || n.kind == LN_SUNG_ON;
    if (n.midi > 127) return false;
    if (on) ++open[voice][n.midi];
    else if (--open[voice][n.midi] < 0) return false;
  }
  for (int a = 0; a < 2; ++a)
    for (int m = 0; m < 128; ++m)
      if (open[a][m]) return false;
  return true;
}
static bool same_events(const std::vector<LiveNote>& got, const std::vector<LiveNote>& want) {
  if (got.size() != want.size()) return false;
  for (size_t i = 0; i < got.size(); ++i)
    if (got[i].kind != want[i].kind || got[i].midi != want[i].midi || got[i].t_ms != want[i].t_ms ||
        got[i].flags != want[i].flags)
      return false;
  return true;
}

static void record_fake(Rig& r, uint8_t play_flags = TK_MELODY | TK_HARMONY) {
  r.config(H_THIRD_BELOW);
  TakeState s = r.take(TK_CMD_START, (uint8_t)(TK_FAKE | play_flags));
  CHECK(s.state == TS_RECORDING && s.result == TR_NONE && (s.flags & TF_REPLY) && (s.flags & TK_FAKE) && s.notes == 0);
  CHECK(r.ch.source_on() && r.ch.source_fake() && !r.ch.want_mic() && !r.ch.speaker_wanted() && !r.ch.listening());
  r.got.clear();
  for (uint32_t k = 0; k < TAKE_HOPS; ++k) r.ch.hop_fake();
}

static void test_fake_take() {
  std::unique_ptr<Rig> rp(new Rig);
  Rig& r = *rp;
  record_fake(r);
  // while recording: her notes as HEARD events with LN_TAKE | LN_FAKE, nothing sung, nothing to the synth
  std::vector<LiveNote> rec = notes_of(r.got);
  bool rec_ok = rec.size() == 28;
  for (size_t i = 0; rec_ok && i < rec.size(); ++i) {
    const uint32_t* n = RAW_NOTES[i / 2];
    rec_ok = rec[i].kind == (i % 2 ? LN_HEARD_OFF : LN_HEARD_ON) && rec[i].midi == n[0] &&
             rec[i].t_ms == n[1 + i % 2] && rec[i].flags == (LN_TAKE | LN_FAKE);
  }
  CHECK(rec_ok);
  SynthCmd c;
  CHECK(!r.v.q.pop(&c));
  // periodic TAKE_STATE every 6 hops (raw notes so far, time), and LIVE_STATE every 6 hops as before
  std::vector<TakeState> st = r.states();
  int n_live = 0;
  for (const Got& g : r.got) n_live += g.type == T_LIVE_STATE;
  CHECK(st.size() == TAKE_HOPS / 6 && n_live == (int)(TAKE_HOPS / 6));
  CHECK(!st.empty() && st.back().state == TS_RECORDING && st.back().notes == 14 && st.back().pos_ms == 498 * 16 &&
        !(st.back().flags & (TF_REPLY | TF_BUTTON)));
  // stop and play: 14 raw notes, 11 after cleaning, harmony = third_below
  TakeState s = r.take(TK_CMD_STOP_PLAY);
  CHECK(s.state == TS_PLAYING && s.result == TR_OK && s.notes == TAKE_N && s.raw_notes == 14 && s.dur_ms == 7968 &&
        s.pos_ms == 0);
  CHECK(!r.ch.source_on() && r.ch.speaker_wanted() && r.ch.take_state() == TS_PLAYING);
  r.got.clear();
  std::vector<int16_t> both = r.play();
  std::vector<LiveNote> pb = notes_of(r.got);
  if (g_dump) dump_notes("playback melody + harmony", pb);
  CHECK(same_events(pb, expected_playback(true, true)));
  CHECK(r.ch.take_state() == TS_IDLE && !r.ch.speaker_wanted());
  st = r.states();
  CHECK(!st.empty() && st.back().state == TS_IDLE && st.back().result == TR_OK && st.back().notes == TAKE_N);
  // periodic states while playing: about every 104 ms, the position grows
  bool pos_ok = st.size() >= 70;
  for (size_t i = 1; pos_ok && i + 1 < st.size(); ++i) pos_ok = st[i].state == TS_PLAYING && st[i].pos_ms > st[i - 1].pos_ms;
  CHECK(pos_ok);
  // length: last note off (7968 ms) plus the release tail, then idle
  const double len_ms = both.size() * 1000.0 / SY_PLAY_RATE;
  if (g_dump) printf("playback: %zu samples = %.0f ms, %zu TAKE_STATE\n", both.size(), len_ms, st.size());
  CHECK(len_ms > 7968 + 200 && len_ms < 7968 + 700);
  // sound starts where the first note is due (96 ms = sample 2116), silence before
  int first = -1;
  for (size_t i = 0; i < both.size() && first < 0; ++i)
    if (both[i] != 0) first = (int)i;
  if (g_dump) printf("playback: first non-zero sample %d (note due at %d)\n", first, (int)(96 * SY_PLAY_RATE / 1000));
  CHECK(first >= (int)(96 * SY_PLAY_RATE / 1000) && first <= (int)(96 * SY_PLAY_RATE / 1000) + 2);
  int peak = 0;
  for (int16_t x : both) peak = std::max(peak, std::abs((int)x));
  CHECK(peak > 2000 && peak <= 32767);

  // melody only, harmony only: two voices, and together they are the sum of the two (the synth adds its voices)
  r.got.clear();
  s = r.take(TK_CMD_PLAY, TK_MELODY);
  CHECK(s.state == TS_PLAYING && s.result == TR_OK && (s.flags & (TK_MELODY | TK_HARMONY)) == TK_MELODY);
  r.got.clear();
  std::vector<int16_t> mel = r.play();
  CHECK(same_events(notes_of(r.got), expected_playback(true, false)));
  s = r.take(TK_CMD_PLAY, TK_HARMONY);
  r.got.clear();
  std::vector<int16_t> harm = r.play();
  CHECK(same_events(notes_of(r.got), expected_playback(false, true)));
  const size_t n = std::min(both.size(), std::min(mel.size(), harm.size()));
  int worst = 0;
  double e_mel = 0, e_harm = 0;
  for (size_t i = 0; i < n; ++i) {
    worst = std::max(worst, std::abs((int)both[i] - (int)mel[i] - (int)harm[i]));
    e_mel += (double)mel[i] * mel[i];
    e_harm += (double)harm[i] * harm[i];
  }
  if (g_dump) printf("two voices: |both - (melody + harmony)| <= %d over %zu samples; rms melody %.0f harmony %.0f\n",
                     worst, n, sqrt(e_mel / n), sqrt(e_harm / n));
  CHECK(n > 7968u * SY_PLAY_RATE / 1000 && worst <= 2 && e_mel > 0 && e_harm > 0);
  // play again while playing (再放一遍 during a playback): starts from the top and still ends; no voice is left
  // sounding from the first playback (the speaker side is NOT restarted in between, as on the board)
  {
    s = r.take(TK_CMD_PLAY);
    int16_t lr2[2 * SY_PLAY_BLOCK];
    r.v.start();
    for (int b = 0; b < 100; ++b) r.ch.play_block(lr2);  // 1.16 s: inside note 3 (67, 1088 .. 1968)
    s = r.take(TK_CMD_PLAY);
    CHECK(s.state == TS_PLAYING && s.pos_ms == 0);
    r.got.clear();
    int blocks = 0;
    while (r.ch.play_block(lr2) && blocks < 2000) ++blocks;
    if (g_dump) printf("replay while playing: %d blocks until idle\n", blocks);
    CHECK(r.ch.take_state() == TS_IDLE && blocks < 800 && r.v.synth.idle());
    CHECK(same_events(notes_of(r.got), expected_playback(true, true)));
  }
  // nothing chosen: nothing plays
  s = r.take(TK_CMD_PLAY, 0);
  CHECK(s.state == TS_IDLE && s.result == TR_NO_NOTES);

  // replay gives the same events as the first playback; stop during playback ends the sounding notes
  s = r.take(TK_CMD_PLAY);
  r.got.clear();
  std::vector<int16_t> part = r.play(200);  // 200 blocks = 2322 ms: inside note 4 (69, 2096 .. 2976)
  std::vector<LiveNote> pre = notes_of(r.got);
  CHECK(r.ch.take_state() == TS_PLAYING);
  std::vector<LiveNote> want = expected_playback(true, true);
  CHECK(pre.size() == 14 && same_events(pre, std::vector<LiveNote>(want.begin(), want.begin() + 14)));
  s = r.take(TK_CMD_STOP_PLAYBACK);
  std::vector<LiveNote> offs = notes_of(r.got);
  CHECK(s.state == TS_IDLE && offs.size() == 2 && offs[0].kind == LN_HEARD_OFF && offs[0].midi == 69 &&
        offs[1].kind == LN_SUNG_OFF && offs[1].midi == 65 && offs[0].t_ms == 200u * 256 * 1000 / SY_PLAY_RATE);
  int16_t lr[2 * SY_PLAY_BLOCK];
  CHECK(!r.ch.play_block(lr) && !r.ch.speaker_wanted());
  // the speaker side then fades out as their stop does
  r.v.begin_stop();
  int fade = 0;
  while (r.v.stop_block(lr, r.ch.out_gain())) ++fade;
  CHECK(fade >= 1 && fade <= 8 && r.v.synth.idle());
  CHECK(fabsf(r.ch.out_gain() - synth_gain(30)) < 1e-6f);
  // stop playback when nothing plays: no change
  s = r.take(TK_CMD_STOP_PLAYBACK);
  CHECK(s.state == TS_IDLE && notes_of(r.got).empty());

  // no plug-in configured: the melody alone (Duet's note -1 everywhere)
  {
    std::unique_ptr<Rig> q(new Rig);
    q->take(TK_CMD_START, TK_FAKE | TK_MELODY | TK_HARMONY);
    for (uint32_t k = 0; k < TAKE_HOPS; ++k) q->ch.hop_fake();
    s = q->take(TK_CMD_STOP_PLAY);
    CHECK(s.state == TS_PLAYING && s.notes == TAKE_N);
    q->got.clear();
    q->play();
    CHECK(same_events(notes_of(q->got), expected_playback(true, false)));
  }
  // stop without playing (cmd 5), then play later
  {
    std::unique_ptr<Rig> q(new Rig);
    record_fake(*q);
    s = q->take(TK_CMD_STOP);
    CHECK(s.state == TS_IDLE && s.result == TR_OK && s.notes == TAKE_N && !q->ch.speaker_wanted());
    s = q->take(TK_CMD_PLAY);
    q->got.clear();
    q->play();
    CHECK(same_events(notes_of(q->got), expected_playback(true, true)));
  }
}

// ------------------------------------------------------------------ 5. who may run when
static void test_refusals() {
  std::unique_ptr<Rig> rp(new Rig);
  Rig& r = *rp;
  r.config(H_THIRD_BELOW);
  // live listening -> a take is refused
  r.live(LC_LISTEN | LC_FAKE);
  TakeState s = r.take(TK_CMD_START, TK_FAKE | TK_MELODY | TK_HARMONY);
  CHECK(s.state == TS_IDLE && s.result == TR_REFUSED && r.ch.listening());
  r.live(LC_SING);  // the speaker alone (speaker test): also refused
  s = r.take(TK_CMD_START, TK_FAKE);
  CHECK(s.state == TS_IDLE && s.result == TR_REFUSED);
  r.live(0);
  // a take records -> LIVE_CTRL listen / sing are ignored (the reply shows them off, a LOG says why)
  s = r.take(TK_CMD_START, TK_FAKE | TK_MELODY | TK_HARMONY);
  CHECK(s.state == TS_RECORDING && s.result == TR_NONE);
  for (int k = 0; k < 100; ++k) r.ch.hop_fake();
  r.got.clear();
  r.send(T_LIVE_CTRL, 4, {LC_LISTEN | LC_SING | LC_FAKE, 100, 0, 0});
  LiveState ls{};
  bool logged = false, replied = false;
  for (const Got& g : r.got) {
    if (g.type == T_LIVE_STATE && g.seq == 4) replied = parse_live_state(g.payload.data(), 24, &ls);
    if (g.type == T_LOG) logged = true;
  }
  CHECK(replied && logged && !(ls.flags & (LS_LISTEN | LS_SING)) && !r.ch.listening() && !r.ch.singing());
  CHECK(r.ch.take_state() == TS_RECORDING);
  // start again while recording: nothing changes; play while recording: nothing changes
  s = r.take(TK_CMD_START, TK_FAKE);
  CHECK(s.state == TS_RECORDING);
  s = r.take(TK_CMD_PLAY);
  CHECK(s.state == TS_RECORDING);
  for (uint32_t k = 100; k < TAKE_HOPS; ++k) r.ch.hop_fake();
  s = r.take(TK_CMD_STOP_PLAY);
  CHECK(s.state == TS_PLAYING);
  // while playing: LIVE_CTRL listen ignored too
  r.live(LC_LISTEN | LC_FAKE);
  CHECK(!r.ch.listening() && r.ch.take_state() == TS_PLAYING);
  // start recording during playback: the playback stops, the new recording starts
  s = r.take(TK_CMD_START, TK_FAKE | TK_MELODY | TK_HARMONY);
  CHECK(s.state == TS_RECORDING);
  s = r.take(TK_CMD_STOP);
  // no hop ran: an abortive recording; 0.7.0: the take before it is kept (was TR_NO_NOTES, the take was lost)
  CHECK(s.state == TS_IDLE && s.result == TR_KEPT && s.notes > 0);
  // the take is idle: real time works again
  r.live(LC_LISTEN | LC_FAKE);
  CHECK(r.ch.listening());
  r.live(0);
  // a speaker that failed to start ends the playback
  record_fake(r);
  s = r.take(TK_CMD_STOP_PLAY);
  CHECK(s.state == TS_PLAYING);
  r.got.clear();
  r.ch.take_speaker_failed();
  std::vector<TakeState> st = r.states();
  CHECK(st.size() == 1 && st[0].state == TS_IDLE && st[0].result == TR_SPK_FAILED);
  // a microphone that failed to start ends a real-mic recording
  s = r.take(TK_CMD_START, TK_MELODY | TK_HARMONY);
  CHECK(s.state == TS_RECORDING && r.ch.want_mic());
  r.got.clear();
  r.ch.take_mic_failed();
  st = r.states();
  CHECK(st.size() == 1 && st[0].state == TS_IDLE && st[0].result == TR_MIC_FAILED && !r.ch.want_mic());
}

// ------------------------------------------------------------------ 6. empty take, limits
static void test_empty_and_limits() {
  {
    std::unique_ptr<Rig> rp(new Rig);
    Rig& r = *rp;
    r.config(H_THIRD_BELOW);
    TakeState s = r.take(TK_CMD_PLAY);  // no take yet
    CHECK(s.state == TS_IDLE && s.result == TR_NO_NOTES);
    s = r.take(TK_CMD_START, TK_MELODY | TK_HARMONY);  // the real microphone, here silence
    CHECK(s.state == TS_RECORDING && r.ch.want_mic());
    int32_t zero[PT_HOP] = {0};
    for (int k = 0; k < 200; ++k) r.ch.hop_raw(zero);
    s = r.take(TK_CMD_STOP_PLAY);
    CHECK(s.state == TS_IDLE && s.result == TR_NO_NOTES && s.notes == 0 && s.raw_notes == 0 && !r.ch.speaker_wanted());
    int16_t lr[2 * SY_PLAY_BLOCK];
    CHECK(!r.ch.play_block(lr));
    // 120 s: the recording stops by itself and plays (here with a 3 s limit, to keep the test short)
    r.ch.set_take_max_ms(3000);
    s = r.take(TK_CMD_START, TK_FAKE | TK_MELODY | TK_HARMONY);
    r.got.clear();
    int hops = 0;
    while (r.ch.take_state() == TS_RECORDING && hops < 1000) {
      r.ch.hop_fake();
      ++hops;
    }
    std::vector<TakeState> st = r.states();
    if (g_dump && !st.empty())
      printf("3 s limit: %d hops, state %u result %u raw %u notes %u dur %u\n", hops, st.back().state, st.back().result,
             st.back().raw_notes, st.back().notes, (unsigned)st.back().dur_ms);
    CHECK(hops == 3000 / 16 + 1 && !st.empty() && st.back().state == TS_PLAYING && st.back().result == TR_OK &&
          st.back().raw_notes == 6 && st.back().notes == 4 && st.back().dur_ms == 2976 && !(st.back().flags & TF_BUTTON));
  }
  // the table is full (their MAX_EVENTS - 2): stops by itself with TR_FULL and plays. Notes of 10 hops voiced,
  // 8 hops silent, alternating 60 / 62, through the real-microphone path.
  {
    std::unique_ptr<Rig> rp(new Rig);
    Rig& r = *rp;
    r.config(H_THIRD_BELOW);
    r.ch.set_take_max_ms(0xFFFFFFFFu);
    TakeState s = r.take(TK_CMD_START, TK_MELODY | TK_HARMONY);
    CHECK(s.state == TS_RECORDING);
    int32_t raw[PT_HOP];
    uint32_t n = 0;
    int k = 0;
    while (r.ch.take_state() == TS_RECORDING && k < 60000) {
      const int note = k / 18, ph = k % 18;
      const double f = (note % 2) ? 293.66 : 261.63;
      for (int i = 0; i < PT_HOP; ++i, ++n)
        raw[i] = ph < 10 ? (int32_t)(8000.0 * sin(2 * M_PI * f * n / 16000.0)) * 65536 : 0;
      r.got.clear();
      r.ch.hop_raw(raw);
      ++k;
    }
    std::vector<TakeState> st = r.states();
    if (g_dump) printf("full take: stopped after %d hops\n", k);
    CHECK(r.ch.take_state() == TS_PLAYING && !st.empty() && st.back().result == TR_FULL &&
          st.back().raw_notes == (TK_MAX_EVENTS - 2) / 2 && st.back().notes == st.back().raw_notes);
  }
}

// ------------------------------------------------------------------ 7. the button on a fake clock
// 0.7.0 changed the gestures on purpose (VERIFY_CONTRACT.md 2.1 / 2.2): a single click records (0.6.1: a long press),
// a press while recording stops and plays at once (0.6.1: a short press, on release), a press while playing stops it
// at once, a double click replays only when no Mac is present (0.6.1: always, at the second click; now 400 ms after
// it), a long press shows the quiet screen without a Mac (0.6.1: it recorded). No Mac here: no HOST_BEAT is sent.
static void test_button_machine() {
  std::unique_ptr<Rig> rp(new Rig);
  Rig& r = *rp;
  r.config(H_THIRD_BELOW);
  uint32_t now = 1000;
  auto tick = [&](uint32_t ms, bool pressed) {  // sample every 10 ms for ms
    for (uint32_t t = 0; t < ms; t += 10, now += 10) r.ch.button(now, pressed);
  };
  auto gestures = [&]() {
    std::vector<GestureMsg> out;
    for (const Got& g : r.got) {
      GestureMsg m;
      if (g.type == T_GESTURE && parse_gesture(g.payload.data(), (uint16_t)g.payload.size(), &m)) out.push_back(m);
    }
    return out;
  };
  tick(100, false);
  // double click with no take: TR_NO_NOTES, reported with TF_BUTTON, 400 ms after the second release
  r.got.clear();
  tick(80, true);
  tick(100, false);
  tick(80, true);
  tick(390, false);
  CHECK(r.states().empty() && gestures().empty());
  tick(30, false);
  std::vector<TakeState> st = r.states();
  std::vector<GestureMsg> gs = gestures();
  CHECK(st.size() == 1 && st[0].state == TS_IDLE && st[0].result == TR_NO_NOTES && (st[0].flags & TF_BUTTON));
  CHECK(gs.size() == 1 && gs[0].gesture == G_DOUBLE && gs[0].clicks == 2 && !(gs[0].flags & GF_ACTED) &&
        !(gs[0].flags & GF_HOST_PRESENT) && !(gs[0].flags & GF_IMMEDIATE));
  tick(600, false);
  // single click: recording from the real microphone starts 400 ms after the release
  r.got.clear();
  tick(100, true);
  tick(390, false);
  CHECK(r.ch.take_state() == TS_IDLE);
  tick(30, false);
  st = r.states();
  gs = gestures();
  CHECK(r.ch.take_state() == TS_RECORDING && r.ch.want_mic() && st.size() == 1 && st[0].state == TS_RECORDING &&
        (st[0].flags & TF_BUTTON) && !(st[0].flags & TK_FAKE));
  CHECK(gs.size() == 1 && gs[0].gesture == G_SINGLE && (gs[0].flags & GF_ACTED) && !(gs[0].flags & GF_IMMEDIATE) &&
        gs[0].take_state == TS_RECORDING);
  // she sings (the melody through the real-mic path)
  int32_t raw[PT_HOP];
  for (uint32_t k = 0; k < TAKE_HOPS; ++k) {
    raw_fake_hop(k, raw);
    r.ch.hop_raw(raw);
  }
  // a press while recording: stop, clean, play AT THE PRESS (debounced: 30 ms), before any release
  r.got.clear();
  tick(30, true);
  CHECK(r.ch.take_state() == TS_RECORDING);
  tick(10, true);
  st = r.states();
  gs = gestures();
  CHECK(r.ch.take_state() == TS_PLAYING && st.size() == 1 && st[0].state == TS_PLAYING && st[0].notes == TAKE_N &&
        st[0].result == TR_OK && (st[0].flags & TF_BUTTON));
  CHECK(gs.size() == 1 && gs[0].gesture == G_SINGLE && (gs[0].flags & GF_IMMEDIATE) && (gs[0].flags & GF_ACTED) &&
        gs[0].take_state == TS_PLAYING);
  // held for a second: no long, the playback it started keeps going; a click within 400 ms is swallowed
  r.got.clear();
  r.v.start();
  int16_t lr[2 * SY_PLAY_BLOCK];
  tick(1000, true);
  tick(200, false);
  tick(60, true);
  tick(390, false);
  CHECK(r.ch.take_state() == TS_PLAYING && gestures().empty() && r.states().empty());
  // the playback renders the take with harmony
  std::vector<int16_t> pb = r.play();
  CHECK(same_events(notes_of(r.got), expected_playback(true, true)) && !pb.empty());
  // double click (no Mac): the last take again, from the start
  tick(600, false);
  r.got.clear();
  tick(60, true);
  tick(200, false);
  tick(60, true);
  tick(410, false);
  st = r.states();
  CHECK(r.ch.take_state() == TS_PLAYING && st.size() == 1 && st[0].result == TR_OK && st[0].pos_ms == 0);
  CHECK(r.ch.play_module() == 2);
  for (int b = 0; b < 50; ++b) r.ch.play_block(lr);
  // a press during that playback stops it at once
  r.got.clear();
  tick(40, true);
  st = r.states();
  gs = gestures();
  CHECK(r.ch.take_state() == TS_IDLE && !st.empty() && st.back().state == TS_IDLE && (st.back().flags & TF_BUTTON));
  CHECK(gs.size() == 1 && (gs[0].flags & GF_IMMEDIATE) && gs[0].take_state == TS_IDLE);
  tick(20, false);
  // a long press when idle: no recording (0.6.1 recorded), the quiet screen
  tick(600, false);
  r.got.clear();
  tick(900, true);
  tick(20, false);
  gs = gestures();
  CHECK(r.ch.take_state() == TS_IDLE && r.states().empty() && gs.size() == 1 && gs[0].gesture == G_LONG &&
        (gs[0].flags & GF_ACTED) && r.ch.own_mode() == OWN_CAT);
  // two clicks too far apart (500 ms): two singles -> record, then stop at once; nothing was sung and it lasted
  // under TK_KEEP_MS, so the take kept before it is still the current one (0.7.0, TR_KEPT, GF_KEPT, "M1 kept")
  tick(600, false);
  r.got.clear();
  tick(60, true);
  tick(500, false);
  CHECK(r.ch.take_state() == TS_RECORDING && r.ch.own_mode() == OWN_NORMAL);
  tick(60, true);
  tick(500, false);
  st = r.states();
  gs = gestures();
  CHECK(r.ch.take_state() == TS_IDLE && st.size() == 2 && st[1].result == TR_KEPT && st[1].notes == TAKE_N &&
        gestures().size() == 2 && (gs[1].flags & GF_KEPT) && !(gs[0].flags & GF_KEPT) && r.ch.take_kept());
  // the button while live listening: the single click's recording is refused
  r.live(LC_LISTEN | LC_FAKE);
  r.got.clear();
  tick(60, true);
  tick(450, false);
  st = r.states();
  gs = gestures();
  CHECK(r.ch.take_state() == TS_IDLE && st.size() == 1 && st[0].result == TR_REFUSED && r.ch.listening() &&
        gs.size() == 1 && !(gs[0].flags & GF_ACTED));
  r.live(0);
  // a button held at boot does nothing until released and pressed again
  std::unique_ptr<Rig> b(new Rig);
  b->ch.button_begin(true);
  for (int k = 0; k < 200; ++k) b->ch.button(5000 + 10 * k, true);
  for (int k = 0; k < 60; ++k) b->ch.button(7000 + 10 * k, false);
  CHECK(b->ch.take_state() == TS_IDLE && b->ch.gestures() == 0);
}

// ------------------------------------------------------------------ 7b. an abortive recording keeps the take (0.7.0)
static void test_kept_take() {
  std::unique_ptr<Rig> rp(new Rig);
  Rig& r = *rp;
  int32_t zero[PT_HOP] = {0};
  // no take yet: an abortive recording is simply empty
  TakeState s = r.take(TK_CMD_START, TK_MELODY | TK_HARMONY);
  for (int k = 0; k < 10; ++k) r.ch.hop_raw(zero);
  s = r.take(TK_CMD_STOP);
  CHECK(s.state == TS_IDLE && s.result == TR_NO_NOTES && s.notes == 0 && !r.ch.take_kept());
  record_fake(r);
  s = r.take(TK_CMD_STOP);
  CHECK(s.notes == TAKE_N && s.result == TR_OK);
  // 160 ms of silence: kept (the old take is current, its length and notes unchanged, it plays as before)
  s = r.take(TK_CMD_START, TK_MELODY | TK_HARMONY);
  CHECK(s.state == TS_RECORDING && !r.ch.take_kept());
  for (int k = 0; k < 10; ++k) r.ch.hop_raw(zero);
  s = r.take(TK_CMD_STOP_PLAY);
  CHECK(s.state == TS_IDLE && s.result == TR_KEPT && s.notes == TAKE_N && s.dur_ms == 7968 && r.ch.take_kept());
  ScreenState ss;
  screen_snapshot(r.ch, &ss);
  ScreenDraw d;
  screen_describe(ss, &d);
  char t[200];
  screen_text(d, t, sizeof(t));
  CHECK(std::string(t).find("M1 kept\n11 notes") == 0);
  s = r.take(TK_CMD_PLAY);
  CHECK(s.state == TS_PLAYING && s.result == TR_OK && !r.ch.take_kept());
  r.got.clear();
  r.play();
  CHECK(same_events(notes_of(r.got), expected_playback(true, true)));
  // 688 ms (43 hops) of silence: still kept; 704 ms (44 hops): a real (silent) recording, the take is replaced
  s = r.take(TK_CMD_START, TK_MELODY | TK_HARMONY);
  for (int k = 0; k < 43; ++k) r.ch.hop_raw(zero);
  CHECK(r.take(TK_CMD_STOP).result == TR_KEPT);
  s = r.take(TK_CMD_START, TK_MELODY | TK_HARMONY);
  for (int k = 0; k < 44; ++k) r.ch.hop_raw(zero);
  s = r.take(TK_CMD_STOP);
  CHECK(s.result == TR_NO_NOTES && s.notes == 0 && r.take(TK_CMD_PLAY).result == TR_NO_NOTES);
  // a short recording with one real note replaces it (30 hops = 480 ms: the melody's first note, 96..464 ms)
  record_fake(r);
  r.take(TK_CMD_STOP);
  s = r.take(TK_CMD_START, TK_FAKE | TK_MELODY | TK_HARMONY);
  for (int k = 0; k < 30; ++k) r.ch.hop_fake();
  s = r.take(TK_CMD_STOP);
  CHECK(s.result == TR_OK && s.notes == 1 && !r.ch.take_kept());
}

// ------------------------------------------------------------------ 7c. settings only (0.7.0, TK_CMD_SETTINGS)
static void test_take_settings() {
  std::unique_ptr<Rig> rp(new Rig);
  Rig& r = *rp;
  record_fake(r);
  TakeState s = r.take(TK_CMD_STOP);
  CHECK(s.notes == TAKE_N);
  r.take(TK_CMD_START, TK_FAKE, 0);  // a silent check left the volume at 0 ...
  r.take(TK_CMD_STOP);               // (abortive: the take is kept)
  CHECK(r.take(TK_CMD_QUERY).volume == 0 && r.take(TK_CMD_QUERY).notes == TAKE_N);
  // ... settings only: volume 45, -3 st, 150 %; nothing else changes
  s = r.take6(TK_CMD_SETTINGS, -3, 150, 0, 45);
  CHECK(s.state == TS_IDLE && s.volume == 45 && s.transpose == -3 && s.tempo == 150 && s.notes == TAKE_N &&
        s.dur_ms == 7968 * 100 / 150);
  // clamped as START / PLAY clamp them
  s = r.take6(TK_CMD_SETTINGS, 40, 10, 0, 200);
  CHECK(s.volume == 100 && s.transpose == 12 && s.tempo == 50);
  // during a playback: the volume acts at once, the playback's own transpose / tempo stay until the next one
  r.take6(TK_CMD_SETTINGS, 0, 100, 0, 30);
  s = r.take(TK_CMD_PLAY, TK_MELODY | TK_HARMONY, 30);
  r.v.start();
  int16_t lr[2 * SY_PLAY_BLOCK];
  for (int b = 0; b < 100; ++b) r.ch.play_block(lr);
  s = r.take6(TK_CMD_SETTINGS, 5, 200, 0, 0);
  CHECK(s.state == TS_PLAYING && s.volume == 0 && s.transpose == 0 && s.tempo == 100);  // the running playback's
  bool silent = true;
  for (int b = 0; b < 10; ++b) {
    r.ch.play_block(lr);
    for (int16_t v : lr) silent &= v == 0;
  }
  CHECK(silent && r.ch.take_transpose() == 5 && r.ch.take_tempo() == 200);
  // while recording it changes nothing but the settings
  r.take(TK_CMD_STOP_PLAYBACK);
  r.take(TK_CMD_START, TK_FAKE | TK_MELODY | TK_HARMONY, 30);
  s = r.take6(TK_CMD_SETTINGS, 0, 100, 0, 30);
  CHECK(s.state == TS_RECORDING && s.volume == 30);
}

// ------------------------------------------------------------------ 8. the playback settings (0.5.0)
static void test_playback_settings() {
  // the arithmetic: clamps, played note, played time (64-bit), the 120 s take at tempo 50
  CHECK(take_clamp_transpose(-13) == -12 && take_clamp_transpose(12) == 12 && take_clamp_transpose(100) == 12 &&
        take_clamp_transpose(-128) == -12 && take_clamp_transpose(0) == 0);
  CHECK(take_clamp_tempo(0) == 50 && take_clamp_tempo(49) == 50 && take_clamp_tempo(200) == 200 &&
        take_clamp_tempo(255) == 200 && take_clamp_tempo(100) == 100);
  CHECK(take_play_note(60, 12) == 72 && take_play_note(60, -12) == 48 && take_play_note(120, 12) == 127 &&
        take_play_note(5, -12) == 0 && take_play_note(127, 1) == 127 && take_play_note(0, -1) == 0);
  CHECK(take_play_ms(7968, 100) == 7968 && take_play_ms(7968, 50) == 15936 && take_play_ms(7968, 200) == 3984 &&
        take_play_ms(97, 200) == 48 && take_play_ms(1000, 150) == 666 && take_play_ms(1000, 0) == 1000);
  CHECK(take_play_ms(TK_MAX_MS, 50) == 240000u && take_play_ms(0xFFFFFFFFu, 50) == 0xFFFFFFFFu);
  CHECK((uint64_t)take_play_ms(TK_MAX_MS, 50) * SY_PLAY_RATE / 1000u == 5292000u);
  CHECK((uint64_t)240000u * SY_PLAY_RATE > 0xFFFFFFFFull);  // why play_block multiplies in 64 bits

  std::unique_ptr<Rig> rp(new Rig);
  Rig& r = *rp;
  // boot: transpose 0, tempo 100; a query (old payload) reports them
  CHECK(r.ch.take_transpose() == 0 && r.ch.take_tempo() == 100);
  TakeState s = r.take(TK_CMD_QUERY);
  CHECK(s.transpose == 0 && s.tempo == 100);
  record_fake(r);
  s = r.take(TK_CMD_STOP);  // stop without playing
  CHECK(s.state == TS_IDLE && s.notes == TAKE_N && s.dur_ms == 7968 && s.transpose == 0 && s.tempo == 100);

  // up 5, double speed: events transposed and at half the time; the played length halves
  s = r.take6(TK_CMD_PLAY, 5, 200);
  CHECK(s.state == TS_PLAYING && s.transpose == 5 && s.tempo == 200 && s.dur_ms == 3984 && s.pos_ms == 0);
  r.got.clear();
  std::vector<int16_t> fast = r.play();
  std::vector<LiveNote> pb = notes_of(r.got);
  if (g_dump) dump_notes("playback +5 at 200 %", pb);
  CHECK(same_events(pb, expected_playback(true, true, 5, 200)) && paired(pb));
  double len_ms = fast.size() * 1000.0 / SY_PLAY_RATE;
  CHECK(len_ms > 3984 + 200 && len_ms < 3984 + 700 && r.v.synth.idle());
  std::vector<TakeState> st = r.states();
  bool st_ok = !st.empty() && st.back().state == TS_IDLE && st.back().dur_ms == 3984 && st.back().tempo == 200;
  for (size_t i = 0; st_ok && i + 1 < st.size(); ++i) st_ok = st[i].pos_ms <= len_ms + 1 && st[i].transpose == 5;
  CHECK(st_ok);
  // the settings stay after the playback: a query (old 4-byte payload, which carries none) does not reset them
  s = r.take(TK_CMD_QUERY);
  CHECK(s.state == TS_IDLE && s.transpose == 5 && s.tempo == 200 && s.dur_ms == 3984);
  CHECK(r.ch.take_transpose() == 5 && r.ch.take_tempo() == 200);

  // down 7, half speed: the same stored take, twice as long; sound starts at 2 x 96 ms
  s = r.take6(TK_CMD_PLAY, -7, 50);
  CHECK(s.state == TS_PLAYING && s.transpose == -7 && s.tempo == 50 && s.dur_ms == 15936);
  r.got.clear();
  std::vector<int16_t> slow = r.play();
  pb = notes_of(r.got);
  CHECK(same_events(pb, expected_playback(true, true, -7, 50)) && paired(pb));
  len_ms = slow.size() * 1000.0 / SY_PLAY_RATE;
  CHECK(len_ms > 15936 + 200 && len_ms < 15936 + 700);
  int first = -1;
  for (size_t i = 0; i < slow.size() && first < 0; ++i)
    if (slow[i] != 0) first = (int)i;
  CHECK(first >= (int)(192 * SY_PLAY_RATE / 1000) && first <= (int)(192 * SY_PLAY_RATE / 1000) + 2);
  st = r.states();
  bool grow = st.size() > 140;
  for (size_t i = 1; grow && i + 1 < st.size(); ++i) grow = st[i].pos_ms > st[i - 1].pos_ms && st[i].dur_ms == 15936;
  CHECK(grow && st[st.size() - 2].pos_ms > 15936 && st.back().state == TS_IDLE);

  // the old 4-byte PLAY: transpose 0, tempo 100, and the stored take is unchanged (the first playback's events)
  s = r.take(TK_CMD_PLAY);
  CHECK(s.state == TS_PLAYING && s.transpose == 0 && s.tempo == 100 && s.dur_ms == 7968 && s.notes == TAKE_N);
  r.got.clear();
  r.play();
  CHECK(same_events(notes_of(r.got), expected_playback(true, true)));

  // clamping on the wire: +100 -> +12, tempo 255 -> 200; -128 -> -12, tempo 0 -> 50
  s = r.take6(TK_CMD_PLAY, 100, 255, TK_MELODY);
  CHECK(s.state == TS_PLAYING && s.transpose == 12 && s.tempo == 200);
  r.got.clear();
  r.play();
  pb = notes_of(r.got);
  CHECK(same_events(pb, expected_playback(true, false, 12, 200)) && paired(pb));
  s = r.take6(TK_CMD_PLAY, -128, 0, TK_HARMONY);
  CHECK(s.state == TS_PLAYING && s.transpose == -12 && s.tempo == 50 && s.dur_ms == 15936);
  r.got.clear();
  int16_t lr[2 * SY_PLAY_BLOCK];
  r.v.start();
  for (int b = 0; b < 300; ++b) r.ch.play_block(lr);  // 3.48 s of 15.9 s: inside note 3 (67 / 64, 2176 .. 3936 ms)
  pb = notes_of(r.got);  // take() clears r.got: keep what the playback sent before the stop
  std::vector<LiveNote> want50 = expected_playback(false, true, -12, 50);
  CHECK(pb.size() == 5 && same_events(pb, std::vector<LiveNote>(want50.begin(), want50.begin() + 5)));
  s = r.take(TK_CMD_STOP_PLAYBACK);
  for (const LiveNote& n : notes_of(r.got)) pb.push_back(n);
  if (g_dump) dump_notes("-12 at 50 %, stopped at 3.48 s", pb);
  CHECK(s.state == TS_IDLE && paired(pb) && pb.size() == 6 && pb.back().kind == LN_SUNG_OFF &&
        pb.back().midi == 64 - 12 && pb.back().t_ms == 300u * 256 * 1000 / SY_PLAY_RATE);

  // a new PLAY during a playback (再放一遍 with other settings): the old notes end with the OLD settings, the new
  // playback starts from the top with the new ones; the stored take is the same
  s = r.take6(TK_CMD_PLAY, 3, 100);
  r.v.start();
  for (int b = 0; b < 100; ++b) r.ch.play_block(lr);  // 1.16 s: inside note 3 (67, 1088 .. 1968)
  r.got.clear();
  s = r.take6(TK_CMD_PLAY, -3, 150);
  std::vector<LiveNote> offs = notes_of(r.got);
  CHECK(s.state == TS_PLAYING && s.pos_ms == 0 && s.transpose == -3 && s.tempo == 150 && s.dur_ms == 7968 * 100 / 150);
  CHECK(offs.size() == 2 && offs[0].kind == LN_HEARD_OFF && offs[0].midi == 67 + 3 && offs[1].kind == LN_SUNG_OFF &&
        offs[1].midi == 64 + 3);
  r.got.clear();
  int blocks = 0;
  while (r.ch.play_block(lr) && blocks < 2000) ++blocks;
  pb = notes_of(r.got);
  CHECK(r.ch.take_state() == TS_IDLE && r.v.synth.idle() && same_events(pb, expected_playback(true, true, -3, 150)));

  // START takes the settings for the playback after the stop (STOP_PLAY carries none)
  {
    std::unique_ptr<Rig> q(new Rig);
    q->config(H_THIRD_BELOW);
    s = q->take6(TK_CMD_START, 4, 200, TK_FAKE | TK_MELODY | TK_HARMONY);
    CHECK(s.state == TS_RECORDING && s.transpose == 4 && s.tempo == 200);
    for (uint32_t k = 0; k < TAKE_HOPS; ++k) q->ch.hop_fake();
    q->got.clear();
    // the recording is not transposed: her notes go out as heard
    s = q->take(TK_CMD_STOP_PLAY);
    CHECK(s.state == TS_PLAYING && s.notes == TAKE_N && s.transpose == 4 && s.tempo == 200 && s.dur_ms == 3984);
    q->got.clear();
    q->play();
    CHECK(same_events(notes_of(q->got), expected_playback(true, true, 4, 200)));
    // a START or PLAY refused (while recording) does not take the settings
    s = q->take6(TK_CMD_START, 0, 100, TK_FAKE | TK_MELODY | TK_HARMONY);
    CHECK(s.state == TS_RECORDING && s.transpose == 0 && s.tempo == 100);
    s = q->take6(TK_CMD_PLAY, 9, 60);
    CHECK(s.state == TS_RECORDING && s.transpose == 0 && s.tempo == 100);
    s = q->take6(TK_CMD_START, 9, 60);  // already recording: nothing changes
    CHECK(s.state == TS_RECORDING && s.transpose == 0 && s.tempo == 100);
    q->take(TK_CMD_STOP);
    // refused while LIVE listens: the settings stay
    q->live(LC_LISTEN | LC_FAKE);
    s = q->take6(TK_CMD_PLAY, -5, 80);
    CHECK(s.result == TR_REFUSED && s.transpose == 0 && s.tempo == 100);
    q->live(0);
  }

  // the board's button uses the last settings: PLAY -2 / 150, then a double click (no Mac) replays with them
  // (0.7.0: the replay starts 400 ms after the second release; 0.6.1 started it at the second click)
  {
    std::unique_ptr<Rig> q(new Rig);
    record_fake(*q);
    q->take(TK_CMD_STOP);
    s = q->take6(TK_CMD_PLAY, -2, 150);
    q->take(TK_CMD_STOP_PLAYBACK);
    uint32_t now = 1000;
    auto tick = [&](uint32_t ms, bool pressed) {
      for (uint32_t t = 0; t < ms; t += 10, now += 10) q->ch.button(now, pressed);
    };
    tick(100, false);
    q->got.clear();
    tick(60, true);
    tick(200, false);
    tick(60, true);
    tick(410, false);
    st = q->states();
    CHECK(q->ch.take_state() == TS_PLAYING && st.size() == 1 && (st[0].flags & TF_BUTTON) && st[0].transpose == -2 &&
          st[0].tempo == 150);
    q->got.clear();
    q->play();
    CHECK(same_events(notes_of(q->got), expected_playback(true, true, -2, 150)));
  }

  // a 120 s take (the recording limit, TK_MAX_MS) played at tempo 50: 240 s, every time doubled, no overflow
  {
    std::unique_ptr<Rig> q(new Rig);
    q->config(H_THIRD_BELOW);
    s = q->take6(TK_CMD_START, 0, 50, TK_FAKE | TK_MELODY | TK_HARMONY);
    std::vector<LiveNote> rec;
    int hops = 0;
    while (q->ch.take_state() == TS_RECORDING && hops < 8000) {
      q->got.clear();
      q->ch.hop_fake();
      ++hops;
      for (const LiveNote& n : notes_of(q->got)) rec.push_back(n);
    }
    st = q->states();
    CHECK(hops == (int)(TK_MAX_MS / 16) && !st.empty() && st.back().state == TS_PLAYING && st.back().tempo == 50);
    const TakeState s120 = st.back();
    if (g_dump) printf("120 s take: %d hops, %u raw, %u notes, dur %u ms played\n", hops, s120.raw_notes, s120.notes,
                       (unsigned)s120.dur_ms);
    CHECK(s120.notes > 150 && s120.dur_ms > 2 * 119000u && s120.dur_ms <= 240000u && s120.dur_ms % 2 == 0);
    q->got.clear();
    std::vector<int16_t> out = q->play(30000);
    std::vector<LiveNote> p50 = notes_of(q->got);
    std::vector<TakeState> pst = q->states();
    CHECK(q->ch.take_state() == TS_IDLE && paired(p50) && p50.size() == 4u * s120.notes);
    const double ms = out.size() * 1000.0 / SY_PLAY_RATE;
    CHECK(ms > s120.dur_ms + 200 && ms < s120.dur_ms + 700);
    CHECK(!pst.empty() && pst.back().dur_ms == s120.dur_ms && pst[pst.size() - 2].pos_ms > 239000u);
    // the same take at tempo 100: every event at half the time, same notes
    q->take(TK_CMD_PLAY);
    q->got.clear();
    q->play(30000);
    std::vector<LiveNote> p100 = notes_of(q->got);
    bool twice = p100.size() == p50.size();
    for (size_t i = 0; twice && i < p100.size(); ++i)
      twice = p50[i].kind == p100[i].kind && p50[i].midi == p100[i].midi && p50[i].t_ms == 2 * p100[i].t_ms;
    CHECK(twice && p100.back().t_ms <= TK_MAX_MS);
  }
}

// ------------------------------------------------------------------ 9. INFO announces the take
static void test_info() {
  LiveInfoFacts f{"ESP32-S3", 2, 240, 16777216, 8388608, 8300000, 280000, 48, 0, 86400000,
                  16000, 22050, {11, 12, 13}, {4, 5, 6}, 0, DUET_LIVE_CAP, STREAM_FS};
  char buf[241];
  live_info(buf, sizeof(buf), f);
  const std::string info(buf);
  CHECK(info.find(";spk_pins=4/5/6;take=2;oled=0;cap=bors;spk_fs=22050;chip=") != std::string::npos);  // 0.7.0: cap, spk_fs after oled
  CHECK(info.find("take=1") == std::string::npos);  // take=2 has the same length: no INFO field is pushed out
  if (g_dump) printf("INFO tail (%zu chars): %s\n", info.size(), buf);
}

int main(int argc, char** argv) {
  for (int k = 1; k < argc; ++k)
    if (strcmp(argv[k], "--dump") == 0) g_dump = true;
  test_clean();
  test_button_edges();
  test_frames();
  test_fake_take();
  test_refusals();
  test_empty_and_limits();
  test_button_machine();
  test_kept_take();
  test_take_settings();
  test_playback_settings();
  test_info();
  printf("take tests: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
