// The Mac's audio through the board's speaker (firmware 0.7.0 stage 2, VERIFY_CONTRACT.md 2.4). Portable C++: the
// sketch, the Mac simulator and the host tests run this code.
//
//   Mac --SPK_DATA (mono int16 at STREAM_FS)--> write() [USB RX task, under the chain lock]
//        counters on the samples AS RECEIVED: rx_samples, rx_frames, seq_gaps, crc (CRC-32 of the int16 LE bytes),
//        peak; then into the ring (SPK_RING samples = 743 ms); a sample that does not fit is counted (overflow),
//        never anything already in the ring (no trimming, no dropping to catch up)
//   ring --mix() [speaker task, no lock]--> added into the speaker block, after the synth, at the stream gain
//
// The output rate is the synth's (22050 Hz, the I2S output that already carries it): the Mac resamples to STREAM_FS.
// Gain 0..100 (boot 0 = muted) is applied AFTER every counter, so the whole path can be verified in silence: at gain
// 0 the samples are still taken out of the ring at the I2S pace (played), only the sound is zero.
// Headroom: gain 100 puts the stream at SPK_FULL (0.6) of full scale; the synth's master volume is at most 0.35, so a
// chime over the song does not clip (the sum is still saturated as a last guard).
//
// Priming: after start, flush, an underrun or a recording, nothing is taken from the ring (silence, not an underrun)
// until it holds SPK_PRIME samples (100 ms) or the Mac has stopped writing for SPK_PRIME_IDLE_BLOCKS blocks (about
// 58 ms: a short clip still plays). Underrun: primed, and the output wanted a block the ring could not fill: the
// missing part is silence (after a 64-sample ramp from the last sample: no click), the count goes up once and the
// ring primes again. Muted (a take is recording): nothing is taken (the ring is held), the output ramps to silence and
// the speaker is not wanted for the stream; the Mac flushes when the recording ends. flush: the ring is emptied at
// once (level 0 in the next report); stop: closed, emptied, the output ramps to silence (64 samples, 2.9 ms).
// Every other change of what is heard (the first samples after priming) ramps in over 64 samples.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <atomic>

namespace duet {

constexpr uint32_t STREAM_FS = 22050;               // = SY_PLAY_RATE (static_assert in duet_live.h)
constexpr uint32_t SPK_RING = 16384;             // samples (743 ms), a power of two
constexpr uint32_t SPK_PRIME = 2205;             // 100 ms
constexpr uint32_t SPK_PRIME_IDLE_BLOCKS = 5;    // blocks of the speaker task without a new write (5 x 11.6 ms)
constexpr int SPK_RAMP = 64;                     // samples of every fade (2.9 ms)
constexpr float SPK_FULL = 0.6f;                 // gain 100 = 0.6 of full scale
constexpr uint32_t SPK_FRAME_MAX = 256;          // samples per SPK_DATA frame (512 bytes)
constexpr uint32_t SPK_REPORT_MS = 50;           // SPK_STATE while open
constexpr uint32_t SPK_ORPHAN_MS = 3000;         // no HOST_BEAT and no SPK_* frame for this long: the stream closes

struct SpkCounters {
  bool open, primed;
  uint8_t gain;
  uint32_t level, rx_samples, played, underruns, overflow, crc, rx_frames;
  uint16_t peak, seq_gaps, refused;
};

class SpkStream {
 public:
  SpkStream();
  // ---- producer side (the chain lock holder)
  void start();               // open; counters and ring reset; primed false; the gain stays
  void stop();                // close and empty; the output ramps out
  void flush();               // empty now (counters kept)
  void set_gain(uint8_t g);   // 0..100 (more = 100)
  // Samples as received (n <= SPK_FRAME_MAX), with the frame's seq. Returns false (refused, counted) when closed.
  bool write(const int16_t* x, size_t n, uint8_t seq);
  void refuse() { ++refused_; }  // a malformed SPK_DATA (odd length)
  SpkCounters counters() const;
  bool open() const { return open_.load(); }
  uint8_t gain() const { return gain_.load(); }
  // ---- consumer side (the speaker task)
  // Should the speaker run for the stream? (open and not muted, or a fade out still to render)
  bool wants_output(bool muted) const { return (open_.load() && !muted) || last_out_.load() != 0; }
  // Add the stream into frames of 16-bit stereo (L = R) in lr (what is there, the synth, is kept). muted: a take
  // records (nothing is taken from the ring).
  void mix(int16_t* lr, int frames, bool muted);

 private:
  void lock() const;
  void unlock() const;
  uint32_t level_locked() const { return head_ - tail_; }
  mutable std::atomic_flag spin_ = ATOMIC_FLAG_INIT;
  int16_t ring_[SPK_RING];
  uint32_t head_, tail_;            // under spin_
  std::atomic<bool> open_;
  std::atomic<uint8_t> gain_;
  std::atomic<bool> primed_;
  std::atomic<uint32_t> write_gen_;  // +1 per write: the consumer's "the Mac stopped writing" clock
  std::atomic<uint32_t> played_, underruns_;
  std::atomic<int32_t> last_out_;    // the stream's last output sample (after gain), for the ramps
  // consumer only
  uint32_t seen_gen_, idle_blocks_;
  int ramp_in_;                      // samples of fade-in left
  // producer only
  uint32_t rx_samples_, overflow_, crc_, rx_frames_;
  uint16_t peak_, seq_gaps_, refused_;
  bool have_seq_;
  uint8_t last_seq_;
};

}  // namespace duet
