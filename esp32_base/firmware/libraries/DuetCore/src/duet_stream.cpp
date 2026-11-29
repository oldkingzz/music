#include "duet_stream.h"

#include <string.h>

#include "duet_standin.h"

namespace duet {

static_assert((SPK_RING & (SPK_RING - 1)) == 0, "the ring index wraps by a mask");
static_assert(SPK_RING * 1000 / STREAM_FS >= 500, "a ring of at least 500 ms (VERIFY_CONTRACT.md 2.4)");

SpkStream::SpkStream()
    : head_(0), tail_(0), open_(false), gain_(0), primed_(false), write_gen_(0), played_(0), underruns_(0),
      last_out_(0), seen_gen_(0), idle_blocks_(0), ramp_in_(0), rx_samples_(0), overflow_(0), crc_(0), rx_frames_(0),
      peak_(0), seq_gaps_(0), refused_(0), have_seq_(false), last_seq_(0) {
  memset(ring_, 0, sizeof(ring_));
}

// Held for a copy of at most SPK_FRAME_MAX samples on either side (a few microseconds); the two sides run on
// different cores on the board, so a spin is the cheapest correct lock.
void SpkStream::lock() const {
  while (spin_.test_and_set(std::memory_order_acquire)) {
  }
}
void SpkStream::unlock() const { spin_.clear(std::memory_order_release); }

void SpkStream::start() {
  lock();
  tail_ = head_;
  unlock();
  primed_.store(false);
  played_.store(0);
  underruns_.store(0);
  rx_samples_ = overflow_ = crc_ = rx_frames_ = 0;
  peak_ = seq_gaps_ = refused_ = 0;
  have_seq_ = false;
  open_.store(true);
}

void SpkStream::stop() {
  open_.store(false);
  flush();
}

void SpkStream::flush() {
  lock();
  tail_ = head_;
  unlock();
  primed_.store(false);
}

void SpkStream::set_gain(uint8_t g) { gain_.store(g > 100 ? 100 : g); }

bool SpkStream::write(const int16_t* x, size_t n, uint8_t seq) {
  if (!open_.load()) {
    ++refused_;
    return false;
  }
  if (have_seq_ && (uint8_t)(last_seq_ + 1) != seq) ++seq_gaps_;
  have_seq_ = true;
  last_seq_ = seq;
  ++rx_frames_;
  rx_samples_ += (uint32_t)n;
  crc_ = crc32_samples(crc_, x, n);
  for (size_t i = 0; i < n; ++i) {
    const int a = x[i] < 0 ? -(int)x[i] : x[i];
    if (a > peak_) peak_ = (uint16_t)(a > 65535 ? 65535 : a);
  }
  lock();
  const uint32_t room = SPK_RING - level_locked();
  const uint32_t k = n < room ? (uint32_t)n : room;
  for (uint32_t i = 0; i < k; ++i) ring_[(head_ + i) & (SPK_RING - 1)] = x[i];
  head_ += k;
  unlock();
  overflow_ += (uint32_t)n - k;
  write_gen_.fetch_add(1);
  return true;
}

SpkCounters SpkStream::counters() const {
  SpkCounters c;
  lock();
  c.level = level_locked();
  unlock();
  c.open = open_.load();
  c.primed = primed_.load();
  c.gain = gain_.load();
  c.rx_samples = rx_samples_;
  c.played = played_.load();
  c.underruns = underruns_.load();
  c.overflow = overflow_;
  c.crc = crc_;
  c.rx_frames = rx_frames_;
  c.peak = peak_;
  c.seq_gaps = seq_gaps_;
  c.refused = refused_;
  return c;
}

static inline int16_t sat16(int32_t v) { return (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v); }

void SpkStream::mix(int16_t* lr, int frames, bool muted) {
  static int16_t buf[SPK_FRAME_MAX];
  if (frames <= 0) return;
  if (frames > (int)SPK_FRAME_MAX) frames = (int)SPK_FRAME_MAX;
  int got = 0;
  const bool open = open_.load();
  if (open && !muted) {
    const uint32_t gen = write_gen_.load();
    if (gen != seen_gen_) {
      seen_gen_ = gen;
      idle_blocks_ = 0;
    } else if (idle_blocks_ < 1000000) {
      ++idle_blocks_;
    }
    lock();
    const uint32_t level = level_locked();
    if (!primed_.load() && level > 0 && (level >= SPK_PRIME || idle_blocks_ >= SPK_PRIME_IDLE_BLOCKS)) {
      primed_.store(true);
      ramp_in_ = SPK_RAMP;
    }
    if (primed_.load()) {
      got = level < (uint32_t)frames ? (int)level : frames;
      for (int i = 0; i < got; ++i) buf[i] = ring_[(tail_ + (uint32_t)i) & (SPK_RING - 1)];
      tail_ += (uint32_t)got;
    }
    unlock();
    if (primed_.load() && got < frames) {  // the ring ran dry: silence for the rest, prime again
      underruns_.fetch_add(1);
      primed_.store(false);
    }
    played_.fetch_add((uint32_t)got);
  }
  const float g = (float)gain_.load() / 100.0f * SPK_FULL;
  int32_t last = last_out_.load();
  for (int i = 0; i < frames; ++i) {
    int32_t v;
    if (i < got) {
      float s = (float)buf[i] * g;
      if (ramp_in_ > 0) {
        s *= (float)(SPK_RAMP - ramp_in_) / (float)SPK_RAMP;
        --ramp_in_;
      }
      v = (int32_t)s;
    } else {  // ramp from the last sample to silence over SPK_RAMP samples, then silence
      const int32_t step = 32767 / SPK_RAMP + 1;
      v = last > step ? last - step : last < -step ? last + step : 0;
    }
    last = v;
    lr[2 * i] = sat16((int32_t)lr[2 * i] + v);
    lr[2 * i + 1] = sat16((int32_t)lr[2 * i + 1] + v);
  }
  last_out_.store(last);
}

}  // namespace duet
