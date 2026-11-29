// Host unit tests of the speaker stream of firmware 0.7.0 stage 2 (duet_stream.h, VERIFY_CONTRACT.md 2.4): counters
// and CRC on the samples as received, gain applied after them (gain 0 = silent but counted), the ring (no trimming,
// overflow counted), priming, underruns counted once per dry spell, flush / stop / mute with click-free ramps,
// headroom against the synth, and the frames through LiveChain (SPK_CTRL, SPK_DATA, SPK_STATE every 50 ms, muted while
// a take records, the orphan close). Built with sanitizers by build_and_test.sh.
//   test_stream          the tests
//   test_stream --dump   also print what it measured
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <memory>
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

static int16_t sig(uint32_t n) { return (int16_t)(12000.0 * sin(2 * M_PI * 441.0 * n / STREAM_FS)); }
static std::vector<int16_t> signal(uint32_t n0, uint32_t n) {
  std::vector<int16_t> v(n);
  for (uint32_t i = 0; i < n; ++i) v[i] = sig(n0 + i);
  return v;
}
// write n samples in frames of up to 256, seq running
static void feed(SpkStream& s, uint32_t& pos, uint32_t n, uint8_t& seq) {
  while (n) {
    const uint32_t k = std::min<uint32_t>(n, SPK_FRAME_MAX);
    std::vector<int16_t> v = signal(pos, k);
    s.write(v.data(), k, seq++);
    pos += k;
    n -= k;
  }
}
// one speaker block (stereo) from silence; returns the left channel
static std::vector<int16_t> block(SpkStream& s, bool muted = false) {
  int16_t lr[2 * SY_PLAY_BLOCK] = {0};
  s.mix(lr, SY_PLAY_BLOCK, muted);
  std::vector<int16_t> out(SY_PLAY_BLOCK);
  for (int i = 0; i < SY_PLAY_BLOCK; ++i) out[i] = lr[2 * i];
  return out;
}
static int max_step(const std::vector<int16_t>& v, int16_t before = 0) {
  int m = std::abs((int)v[0] - before);
  for (size_t i = 1; i < v.size(); ++i) m = std::max(m, std::abs((int)v[i] - (int)v[i - 1]));
  return m;
}

// ------------------------------------------------------------------ 1. the stream alone
static void test_stream_alone() {
  CHECK(STREAM_FS == SY_PLAY_RATE && SPK_RING == 16384 && SPK_RING * 1000 / STREAM_FS == 743 && SPK_PRIME == 2205);
  std::unique_ptr<SpkStream> sp(new SpkStream);
  SpkStream& s = *sp;
  // closed: refused, counted; boots at gain 0
  int16_t x[4] = {1, 2, 3, 4};
  CHECK(!s.write(x, 4, 0) && s.counters().refused == 1 && s.gain() == 0 && !s.open() && !s.wants_output(false));
  s.start();
  CHECK(s.open() && s.counters().refused == 0 && s.wants_output(false) && !s.wants_output(true));
  // 1 s of a known signal at gain 0: counters and CRC as received; silence out; played at the block pace
  uint32_t pos = 0;
  uint8_t seq = 0;
  std::vector<int16_t> all = signal(0, STREAM_FS);
  uint32_t played_blocks = 0;
  bool silent = true;
  while (pos < STREAM_FS || s.counters().level > 0) {
    if (pos < STREAM_FS && s.counters().level < 4410) feed(s, pos, std::min<uint32_t>(512, STREAM_FS - pos), seq);
    std::vector<int16_t> b = block(s);
    for (int16_t v : b) silent &= v == 0;
    ++played_blocks;
    if (played_blocks > 1000) break;
  }
  SpkCounters c = s.counters();
  if (g_dump) printf("1 s at gain 0: rx %u, played %u, underruns %u, crc %08x, peak %u, blocks %u\n", c.rx_samples,
                     c.played, c.underruns, (unsigned)c.crc, c.peak, played_blocks);
  CHECK(silent && c.rx_samples == STREAM_FS && c.played == STREAM_FS && c.rx_frames == (STREAM_FS + 255) / 256 &&
        c.seq_gaps == 0 && c.overflow == 0);
  int want_peak = 0;
  for (int16_t v : all) want_peak = std::max(want_peak, std::abs((int)v));
  CHECK(c.crc == crc32_samples(0, all.data(), all.size()));
  CHECK(c.peak == want_peak);
  CHECK(c.underruns == 1);  // the end of the data: one dry spell, counted once
  // starved for a long time: no more underruns (it waits primed=false, not underrunning)
  for (int k = 0; k < 200; ++k) block(s);
  CHECK(s.counters().underruns == 1 && !s.counters().primed);
  // gain 100: the received samples at 0.6, after a 64-sample ramp in
  s.set_gain(100);
  s.start();  // counters reset
  CHECK(s.counters().played == 0 && s.counters().crc == 0 && s.gain() == 100);
  pos = 0;
  feed(s, pos, 4096, seq);
  std::vector<int16_t> b1 = block(s), b2 = block(s);
  bool exact = true;
  for (int i = 64; i < SY_PLAY_BLOCK; ++i) exact &= std::abs((int)b1[i] - (int)(sig(i) * 0.6f)) <= 1;
  for (int i = 0; i < SY_PLAY_BLOCK; ++i) exact &= std::abs((int)b2[i] - (int)(sig(256 + i) * 0.6f)) <= 1;
  CHECK(exact && max_step(b1) < 1000);  // a 441 Hz sine at 0.6 x 12000 moves at most ~905 per sample
  s.set_gain(250);
  CHECK(s.gain() == 100);
  // flush: level 0 at once; the output ramps to silence (no step bigger than a ramp step), counters kept
  const uint32_t played = s.counters().played;
  s.flush();
  CHECK(s.counters().level == 0 && s.counters().played == played);
  std::vector<int16_t> f = block(s);
  CHECK(max_step(f, b2.back()) <= 32767 / SPK_RAMP + 1 && f.back() == 0 && s.counters().underruns == 0);
  // the ring: 20000 samples into 16384 -> 3616 counted as overflow, the first 16384 play in order (no trimming)
  s.set_gain(100);
  s.start();
  pos = 0;
  feed(s, pos, 20000, seq);
  c = s.counters();
  CHECK(c.level == SPK_RING && c.overflow == 20000 - SPK_RING && c.rx_samples == 20000);
  s.set_gain(0);
  std::vector<int16_t> out;
  for (int k = 0; k < 64; ++k) block(s);
  CHECK(s.counters().played == SPK_RING && s.counters().underruns == 0);
  // a seq gap is counted
  int16_t y[2] = {5, 6};
  s.write(y, 2, (uint8_t)(seq + 3));
  CHECK(s.counters().seq_gaps == 1);
  // a short clip below the priming level still plays once the Mac stops writing (5 blocks)
  s.start();
  pos = 0;
  feed(s, pos, 300, seq);
  for (int k = 0; k < 5; ++k) block(s);
  CHECK(s.counters().played == 0);
  block(s);
  block(s);
  CHECK(s.counters().played == 300 && s.counters().underruns == 1);
  // muted (a take records): nothing taken, the level is held; the output ramps out, then the stream wants no speaker
  s.set_gain(100);
  s.start();
  pos = 0;
  feed(s, pos, 4000, seq);
  block(s);
  const uint32_t lvl = s.counters().level;
  std::vector<int16_t> m = block(s, true);
  CHECK(s.counters().level == lvl && m.back() == 0 && !s.wants_output(true));
  block(s, true);
  CHECK(s.counters().level == lvl);
  // stop: closed, empty, a ramp out, then no output wanted
  block(s);
  s.stop();
  CHECK(!s.open() && s.counters().level == 0 && s.wants_output(false));
  std::vector<int16_t> st = block(s);
  CHECK(st.back() == 0 && !s.wants_output(false));
}

// ------------------------------------------------------------------ 2. headroom: the stream over the synth
static void test_headroom() {
  std::unique_ptr<SpkStream> sp(new SpkStream);
  SpkStream& s = *sp;
  s.set_gain(100);
  s.start();
  std::vector<int16_t> full(4096);
  for (size_t i = 0; i < full.size(); ++i) full[i] = (i / 8) % 2 ? 32767 : -32767;  // a full-scale square
  uint8_t seq = 0;
  for (size_t k = 0; k < full.size(); k += 256) s.write(full.data() + k, 256, seq++);
  // the synth at its loudest (master volume cap 0.35)
  const int16_t synth = (int16_t)(SY_PLAY_VOLUME * 32767.0f);
  int peak = 0;
  bool clipped = false;
  for (int b = 0; b < 10; ++b) {
    int16_t lr[2 * SY_PLAY_BLOCK];
    for (int i = 0; i < 2 * SY_PLAY_BLOCK; ++i) lr[i] = (i / 16) % 2 ? synth : (int16_t)-synth;
    s.mix(lr, SY_PLAY_BLOCK, false);
    for (int i = 0; i < 2 * SY_PLAY_BLOCK; ++i) {
      peak = std::max(peak, std::abs((int)lr[i]));
      clipped |= lr[i] == 32767 || lr[i] == -32768;
    }
  }
  if (g_dump) printf("headroom: synth %d + stream at gain 100 (full scale) -> peak %d\n", synth, peak);
  CHECK(!clipped && peak <= (int)(0.951f * 32767));
}

// ------------------------------------------------------------------ 3. through the chain: the frames
struct Got {
  uint8_t type, seq;
  std::vector<uint8_t> payload;
};
static void collect(const Frame& f, void* ctx) {
  ((std::vector<Got>*)ctx)->push_back(Got{f.type, f.seq, std::vector<uint8_t>(f.payload, f.payload + f.len)});
}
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
    e.configure_local(H_THIRD_BELOW, 0, 4);
    ch.begin(&e, &v, nullptr, nullptr);
    ch.button(now, false);
  }
  void send(uint8_t type, uint8_t seq, const std::vector<uint8_t>& p) {
    std::vector<uint8_t> f(HEADER_LEN + p.size() + 1);
    f.resize(encode(type, seq, p.data(), (uint16_t)p.size(), f.data()));
    e.feed(f.data(), f.size());
  }
  void tick(uint32_t ms) {
    for (uint32_t t = 0; t < ms; t += 10, now += 10) ch.button(now, false);
  }
  SpkState ctrl(uint8_t cmd, uint8_t gain = 0xFF, uint8_t seq = 40) {
    got.clear();
    send(T_SPK_CTRL, seq, {cmd, gain});
    SpkState s;
    memset(&s, 0, sizeof(s));
    s.fs = 0xEEEE;  // no answer
    for (const Got& g : got)
      if (g.type == T_SPK_STATE && g.seq == seq) parse_spk_state(g.payload.data(), (uint16_t)g.payload.size(), &s);
    return s;
  }
  void data(const std::vector<int16_t>& x, uint8_t seq) {
    std::vector<uint8_t> p(2 * x.size());
    for (size_t i = 0; i < x.size(); ++i) put_u16(p.data() + 2 * i, (uint16_t)x[i]);
    send(T_SPK_DATA, seq, p);
  }
  std::vector<SpkState> reports() const {
    std::vector<SpkState> out;
    for (const Got& g : got) {
      SpkState s;
      if (g.type == T_SPK_STATE && parse_spk_state(g.payload.data(), (uint16_t)g.payload.size(), &s) &&
          !(s.flags & SS_REPLY))
        out.push_back(s);
    }
    return out;
  }
};
uint32_t Rig::s_clock = 0;

static void test_chain_frames() {
  CHECK(T_SPK_CTRL == 0x30 && T_SPK_DATA == 0x31 && T_SPK_STATE == 0x2E);
  uint16_t lo, hi;
  CHECK(len_range(T_SPK_CTRL, &lo, &hi) && lo == 2 && hi == 2 && len_range(T_SPK_DATA, &lo, &hi) && lo == 2 &&
        hi == 512 && len_range(T_SPK_STATE, &lo, &hi) && lo == 52 && hi == 52);
  std::unique_ptr<Rig> rp(new Rig);
  Rig& r = *rp;
  // query before start: closed, gain 0, fs and ring in the answer
  SpkState s = r.ctrl(SPKC_QUERY);
  CHECK(s.fs == STREAM_FS && (s.flags & SS_REPLY) && !(s.flags & SS_OPEN) && s.gain == 0 && s.ring_ms == 743);
  CHECK(!r.ch.speaker_wanted());
  // start at gain 0: open, the speaker is wanted (silent), no reports before 50 ms
  s = r.ctrl(SPKC_START, 0);
  CHECK((s.flags & SS_OPEN) && s.gain == 0 && s.played == 0 && r.ch.speaker_wanted());
  // 100 ms of a known signal in 9 frames (the last short); the CRC and counters are of what arrived
  std::vector<int16_t> sent = signal(0, 2205);
  for (uint32_t k = 0, q = 0; k < sent.size(); k += 256, ++q)
    r.data(std::vector<int16_t>(sent.begin() + k, sent.begin() + std::min<size_t>(sent.size(), k + 256)), (uint8_t)q);
  r.got.clear();
  r.tick(200);
  std::vector<SpkState> rep = r.reports();
  if (g_dump && !rep.empty())
    printf("reports %zu: level %u ms %u rx %u frames %u gaps %u crc %08x\n", rep.size(), rep[0].level, rep[0].level_ms,
           rep[0].rx_samples, rep[0].rx_frames, rep[0].seq_gaps, (unsigned)rep[0].crc);
  CHECK(rep.size() == 3 && (rep[0].flags & SS_OPEN) && rep[0].level == 2205 && rep[0].level_ms == 100 &&
        rep[0].rx_samples == 2205 && rep[0].rx_frames == 9 && rep[0].crc == crc32_samples(0, sent.data(), sent.size()) &&
        rep[0].seq_gaps == 0);
  // the speaker side plays it (gain 0: silence out, counted)
  int16_t lr[2 * SY_PLAY_BLOCK];
  bool silent = true;
  for (int b = 0; b < 12; ++b) {
    memset(lr, 0, sizeof(lr));
    r.v.stream.mix(lr, SY_PLAY_BLOCK, r.ch.stream_muted());
    for (int16_t v : lr) silent &= v == 0;
  }
  s = r.ctrl(SPKC_QUERY);
  CHECK(silent && s.played == 2205 && s.underruns == 1 && s.level == 0);
  // gain 40 with a query; flush; an odd-length frame is refused
  s = r.ctrl(SPKC_GAIN, 40);
  CHECK(s.gain == 40 && (s.flags & SS_OPEN));
  r.send(T_SPK_DATA, 9, {1, 2, 3});
  CHECK(r.ctrl(SPKC_QUERY).refused == 1);
  r.data(signal(0, 256), 10);
  s = r.ctrl(SPKC_FLUSH);
  CHECK(s.level == 0 && s.rx_samples == 2205 + 256);
  // a take records: muted (the ring held), the speaker not wanted for the stream
  r.data(signal(0, 256), 11);
  r.send(T_TAKE_CTRL, 1, {TK_CMD_START, TK_FAKE | TK_MELODY | TK_HARMONY, 30, 0});
  memset(lr, 0, sizeof(lr));
  r.v.stream.mix(lr, SY_PLAY_BLOCK, r.ch.stream_muted());  // the ramp out (it was silent at gain 0 anyway)
  s = r.ctrl(SPKC_QUERY);
  CHECK((s.flags & SS_MUTED) && s.level == 256 && !r.ch.speaker_wanted());
  r.got.clear();
  r.tick(100);
  rep = r.reports();
  CHECK(!rep.empty() && (rep.back().flags & SS_MUTED));
  r.send(T_TAKE_CTRL, 1, {TK_CMD_STOP, 0, 30, 0});
  CHECK(!(r.ctrl(SPKC_QUERY).flags & SS_MUTED) && r.ch.speaker_wanted());
  // the orphan close: no HOST_BEAT and no SPK_* frame for 3 s -> closed, reported
  r.got.clear();
  r.tick(2900);
  CHECK(r.ch.speaker_wanted() || r.v.stream.open());
  r.tick(200);
  rep = r.reports();
  CHECK(!r.v.stream.open() && !rep.empty() && (rep.back().flags & SS_ORPHANED) && !(rep.back().flags & SS_OPEN));
  // with HOST_BEAT every second the stream stays open without data
  r.ctrl(SPKC_START);
  for (int k = 0; k < 6; ++k) {
    r.send(T_HOST_BEAT, 0, {});
    r.tick(1000);
  }
  CHECK(r.v.stream.open());
  // stop: closed, answered at once
  s = r.ctrl(SPKC_STOP);
  CHECK(!(s.flags & SS_OPEN) && s.level == 0);
  // reports stop once closed
  r.got.clear();
  r.tick(300);
  CHECK(r.reports().empty());
}

// ------------------------------------------------------------------ 4. a take playing while the stream is open
static void test_take_and_stream() {
  std::unique_ptr<Rig> rp(new Rig);
  Rig& r = *rp;
  r.send(T_TAKE_CTRL, 1, {TK_CMD_START, TK_FAKE | TK_MELODY | TK_HARMONY, 30, 0});
  for (int k = 0; k < 500; ++k) r.ch.hop_fake();
  r.send(T_TAKE_CTRL, 1, {TK_CMD_STOP, 0, 30, 0});
  // the take alone
  r.send(T_TAKE_CTRL, 1, {TK_CMD_PLAY, TK_MELODY | TK_HARMONY, 30, 0});
  r.v.start();
  std::vector<int16_t> alone;
  int16_t lr[2 * SY_PLAY_BLOCK];
  for (int b = 0; b < 100 && r.ch.play_block(lr); ++b) alone.insert(alone.end(), lr, lr + 2 * SY_PLAY_BLOCK);
  // again with the stream open at gain 0 and fed: identical output (gain after the counters)
  r.ctrl(SPKC_START, 0);
  r.send(T_TAKE_CTRL, 1, {TK_CMD_PLAY, TK_MELODY | TK_HARMONY, 30, 0});
  r.v.start();
  std::vector<int16_t> both;
  uint8_t q = 0;
  for (int b = 0; b < 100; ++b) {
    r.data(signal(b * 256, 256), q++);
    if (!r.ch.play_block(lr)) break;
    r.v.stream.mix(lr, SY_PLAY_BLOCK, r.ch.stream_muted());
    both.insert(both.end(), lr, lr + 2 * SY_PLAY_BLOCK);
  }
  CHECK(both == alone && r.ctrl(SPKC_QUERY).played > 20000);
  // at gain 50 the stream is heard on top
  r.ctrl(SPKC_GAIN, 50);
  r.send(T_TAKE_CTRL, 1, {TK_CMD_PLAY, TK_MELODY | TK_HARMONY, 30, 0});
  r.v.start();
  bool differs = false;
  for (int b = 0; b < 20; ++b) {
    r.data(signal(b * 256, 256), q++);
    r.ch.play_block(lr);
    r.v.stream.mix(lr, SY_PLAY_BLOCK, false);
    for (int i = 0; i < 2 * SY_PLAY_BLOCK; ++i) differs |= lr[i] != alone[(size_t)b * 2 * SY_PLAY_BLOCK + i];
  }
  CHECK(differs);
  // the take is stopped mid-note while the stream stays open: the speaker stays up, so the synth's stop fade must
  // run under the stream (tail_block), then the synth is idle and reset; no voice is left gated
  r.send(T_TAKE_CTRL, 1, {TK_CMD_PLAY, TK_MELODY | TK_HARMONY, 30, 0});
  r.v.start();
  for (int b = 0; b < 100; ++b) r.ch.play_block(lr);  // 1.16 s: inside a note
  CHECK(!r.v.synth.idle());
  r.send(T_TAKE_CTRL, 1, {TK_CMD_STOP_PLAYBACK, 0, 30, 0});
  CHECK(r.ch.speaker_wanted() && r.ch.take_state() == TS_IDLE);
  int fade = 0, last_peak = 0;
  while (r.v.tail_block(lr, r.ch.out_gain()) && fade < 100) {
    ++fade;
    last_peak = 0;
    for (int i = 0; i < 2 * SY_PLAY_BLOCK; ++i) last_peak = std::max(last_peak, std::abs((int)lr[i]));
  }
  if (g_dump) printf("synth fade under the stream: %d blocks, last block peak %d\n", fade, last_peak);
  CHECK(fade >= 1 && fade <= SY_STOP_FADE_BLOCKS && r.v.synth.idle() && !r.v.tail_block(lr, r.ch.out_gain()));
  // orphan close puts the gain back to 0 (the next start is silent until the Mac raises it again)
  r.ctrl(SPKC_GAIN, 60);
  r.tick(3100);
  CHECK(!r.v.stream.open() && r.ctrl(SPKC_QUERY).gain == 0);
}

int main(int argc, char** argv) {
  for (int k = 1; k < argc; ++k)
    if (strcmp(argv[k], "--dump") == 0) g_dump = true;
  test_stream_alone();
  test_headroom();
  test_chain_frames();
  test_take_and_stream();
  printf("stream tests: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
