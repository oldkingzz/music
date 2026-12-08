// The live chain of sketch duet_live: everything between the I2S calls. Portable C++ (no Arduino), so the
// sketch and the Mac simulator (board_sim --live) run exactly this code.
//
//   hop (fake melody or real mic) -> PitchTracker -> HEARD_ON / HEARD_OFF
//        -> the configured plug-in (Engine::plugin_step) -> SUNG_ON / SUNG_OFF -> synth commands (LiveVoice::q)
//   and to the host, through Engine::send: LIVE_NOTE per event, LIVE_STATE every 6 hops, MIC_HOP per hop (monitor)
//
// Threads. LiveChain is not thread-safe by itself. On the board ONE lock serialises every call into the Engine
// and into LiveChain (feed / idle in the USB RX task, the hop calls in the microphone task, the I2S error LOG):
// CONFIG (inside Engine::feed) swaps the plug-in that the hop calls, and both send through the Engine's one
// transmit buffer. The gate getters (flags(), listening(), gain(), epoch() ...) are atomic and may be read by any
// task without the lock. The synth commands go to LiveVoice::q, a single-producer single-consumer ring: the
// producer side is always a caller holding that lock, the consumer is the speaker task.
//
// Timing: one hop = 256 samples at 16 kHz = 16 ms. t_ms of an event = (hops processed since LISTEN went on,
// including the hop that caused it) x 16. The plug-in gets onset = t_ms / 1000 * bpm / 60 beats and prev_dur =
// (HEARD_OFF t_ms - HEARD_ON t_ms of her previous note) / 1000 * bpm / 60 beats (negative for the first note).
//
// Take mode (TAKE_CTRL or the board's button; duet_take.h): RECORDING runs the same source and tracker but only
// stores her notes (no plug-in, nothing sung); stopping cleans the take (the team's cleanRecording), runs the
// plug-in over the cleaned notes (i, onset and prev_dur in beats exactly as above, from the note times) and then
// PLAYING renders her melody and Duet's harmony on the speaker side (play_block), with the microphone off.
// Playback settings (0.5.0): transpose and tempo (duet_take.h) are taken by TAKE_CTRL START / PLAY, kept for later
// playbacks (the button's too), latched when a playback starts (take_play) and applied only in the playback path
// (take_apply, play_block, take_stop_play, the TAKE_STATE times): the stored take and its harmony never change.
// That path only reads take_ev_[0..take_n_) and take_harm_[], so a note list from elsewhere can reuse it.
// A take and real-time listening never run together:
//   * TAKE_CTRL start / play (or the button) while LIVE_CTRL has LISTEN or SING on -> refused (TR_REFUSED),
//     nothing changes;
//   * LIVE_CTRL while a take records or plays -> its LISTEN and SING bits are ignored (the reply shows them off;
//     a LOG frame says why); volume, bpm, FAKE and MONITOR are applied as usual.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <atomic>

#include "duet_engine.h"
#include "duet_fake16.h"
#include "duet_gesture.h"
#include "duet_pitch.h"
#include "duet_protocol.h"
#include "duet_stream.h"
#include "duet_synth.h"
#include "duet_take.h"

namespace duet {

static_assert(PT_HOP == MIC_HOP_SAMPLES, "one MIC_HOP carries one tracker hop");
static_assert(PT_SAMPLE_RATE == FAKE16_RATE, "the fake microphone runs at the tracker's rate");
static_assert(PT_HOP * 1000 / PT_SAMPLE_RATE == LIVE_HOP_MS && (PT_HOP * 1000) % PT_SAMPLE_RATE == 0,
              "one hop is a whole number of ms");

static const uint8_t LIVE_DEFAULT_BPM = 120;

// The firmware version of sketch duet_live; the Mac simulator (board_sim --live) reports the same.
// Real-time mode (LIVE_CTRL guard > 0, real microphone, no take): frames that must agree before a note (team: 5).
// 0.7.1: back to the team's 5 (80 ms). With 3 (48 ms, tried on 11-29) a sung slide reported the semitone it
// passes through as a note of its own and the harmony jumped with it; 32 ms more delay buys steady notes.
constexpr int LIVE_FAST_SETTLE = 5;
#define DUET_LIVE_VERSION "0.7.1"
// INFO cap= of this firmware (duet_protocol.h, "the board joins in"): button events, OLED text, RGB, speaker stream.
#define DUET_LIVE_CAP "bors"
static_assert(STREAM_FS == SY_PLAY_RATE, "the stream plays on the synth's I2S output");

// The RGB LED's colour, decided by LiveChain::led_update (portable, so the simulator reports what the board shows).
struct LedOut {
  uint8_t r, g, b;
  uint8_t src;   // RGBS_*
  uint8_t mode;  // RGB_*: the Mac's mode when src is RGBS_HOST, else RGB_STEADY (the board's own patterns)
};

// The speaker side: the synth and the command ring. Owned by the speaker task on the board (or the stand-in
// speaker sink of the simulator); only `q` and `blocks` are touched from elsewhere.
class LiveVoice {
 public:
  LiveVoice() : synth(SY_PLAY_RATE), blocks(0) {}
  // The speaker just came up: every voice silent (their playback start). Queued commands are kept.
  void start() {
    synth.reset();
    used_ = fading_ = false;
  }
  // Apply the queued commands, render one SY_PLAY_BLOCK block of 16-bit stereo (2 * 256 int16) at gain, count it.
  void block(int16_t* lr, float gain);
  // Their stop fade: call begin_stop() once, then stop_block() until it returns false (it renders and counts a
  // block only when it returns true): every gate off, fast release, until idle or SY_STOP_FADE_BLOCKS blocks.
  void begin_stop();
  bool stop_block(int16_t* lr, float gain);
  // The speaker is off: drop whatever was queued (nothing is rendered).
  void drop_pending();
  // 0.7.0 stage 2: the synth stopped being a source (a take ended or was stopped, SING went off) while the speaker
  // stays up for the Mac's stream, so the speaker's own stop path does not run. Call when neither the take nor SING
  // renders this block: renders the same stop fade (begin_stop / stop_block) into lr and returns true while it lasts,
  // then resets the synth (as a speaker restart would) and returns false until the synth is used again.
  bool tail_block(int16_t* lr, float gain);
  void synth_used() {  // the take or SING rendered a block (play_block / block)
    used_ = true;
    fading_ = false;
  }

  Synth synth;
  SynthQueue<64> q;
  SpkStream stream;  // 0.7.0 stage 2: the Mac's audio (duet_stream.h); written by the chain, mixed by the speaker side
  std::atomic<uint32_t> blocks;  // synth blocks handed to the speaker since boot

 private:
  int stop_left_ = 0;
  bool used_ = false, fading_ = false;
};

// Hardware facts the chain reports in LIVE_STATE; the platform fills them.
struct LiveHw {
  bool mic_up;   // microphone I2S running (simulator: its stand-in silence source)
  bool spk_up;   // speaker I2S running (simulator: the counting sink)
  bool error;    // an I2S begin failed
  uint16_t rx_pending;  // 0.7.0: bytes waiting in the USB receive buffer (simulator: 0)
  uint16_t spk_short;   // 0.7.0: speaker I2S writes that came back short since boot
};
typedef void (*LiveHwFn)(LiveHw* hw, void* ctx);

class LiveChain {
 public:
  LiveChain();
  void begin(Engine* engine, LiveVoice* voice, LiveHwFn hw, void* hw_ctx);

  // A frame the engine passed through. Handles LIVE_CTRL and SYNTH_NOTE and returns true for them.
  bool on_frame(const Frame& f);
  // LIVE_CTRL. reply_seq >= 0: answer LIVE_STATE with that seq and LS_REPLY.
  void control(const LiveCtrl& c, int reply_seq);
  // SYNTH_NOTE: ignored unless SING is on.
  void synth_note(uint8_t midi, uint8_t vel);
  // TAKE_CTRL. reply_seq >= 0: answer TAKE_STATE with that seq and TF_REPLY.
  void take_ctrl(const TakeCtrl& c, int reply_seq);
  // The board's button, sampled about every 10 ms (pressed = the pin reads LOW). button_begin once at boot.
  // 0.7.0: debounce and gestures (duet_gesture.h); what each gesture does (VERIFY_CONTRACT.md 2.2):
  //   single   idle -> record a take with the real microphone; recording -> stop, clean, harmonise, play it back;
  //            playing -> stop the playback. While recording or playing it acts at the press (immediate).
  //   double   Mac present: reported only. No Mac: play the last take again (the screen says M2 PLAY).
  //   triple   Mac present: reported only. No Mac: nothing but the screen note "M3 needs Mac" (SCREEN_M3_MS).
  //   long     Mac present: reported only. No Mac: the board's quiet screen (CAT, breathing dot).
  //   many     reported only.
  // Every gesture goes to the Mac as one GESTURE frame (after the TAKE_STATE with TF_BUTTON of what it changed).
  // This call is also the chain's clock (clock_ms()): host presence and the time-to-live of the Mac's screen text and
  // colour are measured against the time of the last call.
  void button_begin(bool pressed) { gbtn_.begin(pressed); }
  void button(uint32_t now_ms, bool pressed);
  // The RGB LED now (call every loop, after button()): error > recording > the Mac's colour (RGB, within its
  // time-to-live) > the Mac's old LED command > playing > listening > host talking > no host. host_alive: a byte
  // came from the host within the last second; hw_error: an I2S begin failed. Stores the result as "shown".
  LedOut led_update(uint32_t now_ms, bool host_alive, bool hw_error);
  // The platform's screen task drew a frame whose text has this CRC (screen_text_crc); BOARD_STATE reports it.
  void screen_drawn(uint32_t text_crc) {
    drawn_crc_ = text_crc;
    ++drawn_count_;
  }
  void set_oled_hw(bool present) { oled_hw_ = present; }
  void send_board_state(uint8_t seq);
  // 0.7.0 state, read under the lock (the screen snapshot, BOARD_STATE).
  uint32_t clock_ms() const { return now_ms_; }
  bool host_present() const { return beat_seen_ && now_ms_ - last_beat_ms_ < HOST_PRESENT_MS; }
  bool host_text_active() const { return host_text_on_ && (int32_t)(host_text_until_ - now_ms_) > 0; }
  bool host_rgb_active() const { return host_rgb_on_ && (int32_t)(host_rgb_until_ - now_ms_) > 0; }
  const char* host_line(int i) const { return host_text_.line[i < 0 ? 0 : i >= OLED_LINES ? OLED_LINES - 1 : i]; }
  bool host_breathe() const { return (host_text_.flags & OT_BREATHE) != 0; }
  uint8_t own_mode() const { return own_mode_; }
  uint8_t play_module() const { return play_module_; }
  bool take_kept() const { return take_kept_; }
  const GestureButton& gesture_button() const { return gbtn_; }
  uint16_t gestures() const { return gestures_; }
  const LedOut& led_shown() const { return led_shown_; }
  // Speaker side, while take_state() == TS_PLAYING: render the next SY_PLAY_BLOCK frames of the take (16-bit
  // stereo) with the voice's synth, emitting the LIVE_NOTE of every note it starts or ends. Returns false (and
  // renders nothing) when no take is playing. Call under the same lock as the rest of the chain.
  bool play_block(int16_t* lr);
  // The platform's I2S failed to start: end the take with TR_SPK_FAILED / TR_MIC_FAILED.
  void take_speaker_failed();
  void take_mic_failed();
  void send_take_state(uint8_t seq, bool reply, bool by_button);

  // One hop of the source. Call only while source_on(): hop_fake() for the fake melody (source_fake()), hop_raw()
  // with the PT_HOP 32-bit I2S words of the real microphone.
  void hop_fake();
  void hop_raw(const int32_t* raw);

  // Gates in force (atomic, any task).
  uint8_t flags() const { return flags_.load(); }
  bool listening() const { return (flags_.load() & LC_LISTEN) != 0; }
  bool singing() const { return (flags_.load() & LC_SING) != 0; }
  bool fake() const { return (flags_.load() & LC_FAKE) != 0; }
  // The microphone source runs: LIVE_CTRL listening, or a take recording. source_fake(): from the fake melody.
  bool source_on() const { return listening() || take_state() == TS_RECORDING; }
  bool source_fake() const { return take_state() == TS_RECORDING ? take_fake_.load() : fake(); }
  bool want_mic() const { return source_on() && !source_fake(); }  // real mic needed
  // The speaker runs: LIVE_CTRL SING, or a take playing. out_gain(): the gain of whichever used it last.
  // 0.7.0: or the Mac's stream (open and no take recording, or its fade out still to render).
  bool speaker_wanted() const {
    return singing() || take_state() == TS_PLAYING ||
           (voice_ && voice_->stream.wants_output(take_state() == TS_RECORDING));
  }
  bool stream_muted() const { return take_state() == TS_RECORDING; }
  void send_spk_state(uint8_t seq, bool reply);
  float out_gain() const { return take_out_.load() ? synth_gain(take_volume_.load()) : gain(); }
  uint8_t take_state() const { return take_state_.load(); }
  // The playback settings in force for the next playback (TAKE_CTRL START / PLAY; boot 0 and 100). Under the lock.
  int8_t take_transpose() const { return take_transpose_; }
  uint8_t take_tempo() const { return take_tempo_; }
  uint8_t volume() const { return volume_.load(); }
  float gain() const { return synth_gain(volume_.load()); }
  // +1 at every restart of the source (rising LISTEN, FAKE change while listening): restart the hop clock.
  uint32_t epoch() const { return epoch_.load(); }

  // For the status screen (0.6.0, duet_screen.h); read-only, under the lock. Notes in the kept take (0 while
  // recording, until it stops). During a playback: position and length on the played timeline (as TAKE_STATE says
  // them), her melody note and Duet's note sounding now (transposed; -1 = none, or that voice is not played), and
  // the settings latched for it.
  int take_notes() const { return take_state() == TS_RECORDING ? 0 : take_n_ / 2; }
  uint32_t play_pos_ms() const { return voice_ ? (uint32_t)(take_sample_ * 1000u / voice_->synth.rate()) : 0; }
  uint32_t play_dur_ms() const { return take_play_ms(take_dur_ms_, play_tempo_); }
  int play_melody() const {
    return (take_k_ % 2 == 1 && (take_flags_ & TK_MELODY)) ? take_play_note(take_ev_[take_k_ - 1].note, play_transpose_) : -1;
  }
  int play_harmony() const {
    const int h = take_k_ % 2 == 1 ? take_harm_[take_k_ / 2] : -1;
    return (h >= 0 && (take_flags_ & TK_HARMONY)) ? take_play_note((uint8_t)h, play_transpose_) : -1;
  }
  int8_t play_transpose() const { return play_transpose_; }
  uint8_t play_tempo() const { return play_tempo_; }

  uint32_t hops() const { return hops_; }
  int sung() const { return sung_; }
  const PitchTracker& tracker() const { return tracker_; }
  void send_state(uint8_t seq, bool reply);

  // Tests only: the fake melody's silent gap (FAKE16_GAP by default).
  void set_fake_gap(uint32_t gap) { fake_gap_ = gap; }
  // Tests only: the recording time limit (TK_MAX_MS by default).
  void set_take_max_ms(uint32_t ms) { take_max_ms_ = ms; }

 private:
  void restart_source();
  void take_after_hop(int n_ev, const PitchEvent* ev, uint8_t src, uint32_t t);
  void take_start(uint8_t flags, bool by_button);
  void take_stop(bool play, uint8_t result, bool by_button);
  void take_play(uint8_t flags, bool by_button);
  void take_stop_play(bool by_button);
  void take_apply(int k);  // playback cursor k: even = note k/2 on, odd = note k/2 off
  bool live_busy() const { return (flags_.load() & (LC_LISTEN | LC_SING)) != 0; }
  void release_all(uint8_t old_flags);
  void after_hop(const int16_t* x16, int n_ev, const PitchEvent* ev);
  void end_sung(uint8_t src, uint32_t t_ms);
  void emit(uint8_t kind, uint8_t midi, uint8_t vel, uint8_t fl, uint32_t t_ms);
  void synth_cmd(uint8_t op, uint8_t midi, uint8_t vel);
  float beats(uint32_t ms) const { return (float)ms / 1000.0f * (float)bpm_ / 60.0f; }
  uint32_t now_ms() const { return listening() ? hops_ * LIVE_HOP_MS : 0; }

  Engine* engine_;
  LiveVoice* voice_;
  LiveHwFn hw_;
  void* hw_ctx_;
  PitchTracker tracker_;
  std::atomic<uint8_t> flags_;
  std::atomic<uint8_t> volume_;
  std::atomic<uint32_t> epoch_;
  uint8_t bpm_;
  uint32_t fake_gap_;
  uint32_t fake_pos_;  // next fake sample index
  uint32_t hops_;
  uint16_t heard_n_, sung_n_;
  uint8_t note_seq_, state_seq_, hop_seq_;
  int heard_i_;         // index of her next note for the plug-in
  uint32_t heard_on_ms_;
  bool have_prev_;
  uint32_t prev_dur_ms_;
  int sung_;            // Duet's note from the plug-in, -1 = none
  // latest hop
  float freq_;
  uint8_t conf_;
  int8_t level_, cents_;
  uint8_t guard_ = 0;        // LiveCtrl::guard (0 = off); under the lock like the rest of the hop state
  bool heard_open_ = false;  // a HEARD_ON was reported and its HEARD_OFF not yet (the guard drops quiet notes whole)
  int16_t x16_[PT_HOP];
  uint8_t hop_payload_[MIC_HOP_LEN];
  // take
  std::atomic<uint8_t> take_state_;  // TS_*
  std::atomic<bool> take_fake_;      // the recording's source is the fake melody
  std::atomic<bool> take_out_;       // the speaker was last used by a take (out_gain)
  std::atomic<uint8_t> take_volume_;
  uint8_t take_flags_;               // TK_* in force (record source, what plays)
  uint8_t take_bpm_;
  int8_t take_transpose_;            // playback settings for the next playback (clamped when stored)
  uint8_t take_tempo_;
  int8_t play_transpose_;            // the same, latched by take_play for the running playback
  uint8_t play_tempo_;
  uint8_t take_result_;              // TR_*
  uint8_t take_seq_;                 // own seq of the periodic TAKE_STATE
  TakeEvt take_ev_[TK_MAX_EVENTS];   // the take: on / off pairs (their evts[])
  int take_n_;                       // events in take_ev_ (their evtCount)
  bool take_open_;                   // their recNoteOpen
  uint8_t take_note_;                // their recNote
  int take_raw_;                     // raw notes of the last recording (before cleaning)
  // 0.7.0: the take kept before the recording that runs now, restored if that recording is abortive (TK_KEEP_MS)
  TakeEvt bak_ev_[TK_MAX_EVENTS];
  int8_t bak_harm_[TK_MAX_NOTES];
  int bak_n_, bak_raw_;
  uint32_t bak_dur_ms_;
  uint8_t bak_flags_;
  bool take_kept_;                   // the last recording was abortive and the previous take was restored
  int8_t take_harm_[TK_MAX_NOTES];   // Duet's note per cleaned note, -1 = none
  uint32_t take_dur_ms_;             // last note off of the cleaned take
  uint32_t take_max_ms_;             // TK_MAX_MS
  int take_k_;                       // playback cursor (0 .. take_n_)
  uint64_t take_sample_;             // playback samples rendered (their sampleCounter)
  uint32_t take_blocks_;
  bool take_drain_;                  // first block of a playback: drop stale synth commands
  // 0.7.0: the button, the Mac's presence, screen text and colour
  void on_gesture(const Gesture& g);
  GestureButton gbtn_;
  uint32_t now_ms_;                  // time of the last button() call
  bool beat_seen_;
  uint32_t last_beat_ms_;
  OledText host_text_;
  bool host_text_on_;
  uint32_t host_text_until_;
  RgbCmd host_rgb_;                  // r, g, b already scaled to RGB_CAP
  bool host_rgb_on_;
  uint32_t host_rgb_until_;
  uint8_t own_mode_;                 // OWN_*
  uint32_t own_until_;               // OWN_M3 ends here
  uint8_t play_module_;              // 1 or 2 (duet_screen.h)
  uint8_t led_cmd_;                  // the old LED frame: 0 off, 1 on, 2 blink; 0xFF = none yet
  LedOut led_shown_;
  uint32_t drawn_crc_, drawn_count_;
  bool oled_hw_;
  uint16_t gestures_;
  uint8_t last_gesture_;
  uint8_t gesture_seq_;
  // 0.7.0 stage 2
  uint32_t spk_rx_ms_, spk_report_ms_;
  uint8_t spk_seq_;
  bool spk_orphaned_;
};

// ------------------------------------------------------------------ INFO of duet_live
// Platform facts for INFO. The engine puts fw, ver, proto, plugins in front (56 bytes for duet_live); the whole
// payload is capped at MAX_TEXT = 240, so live_info appends whole key=value fields only, in this order of need:
// flash, psram (first-contact check), the live keys (check_live), then the rest of sketch 1's keys; a field that
// does not fit is left out, never cut.
struct LiveInfoFacts {
  const char* chip;
  unsigned rev, cpu_mhz;
  uint32_t flash, psram, psram_free, heap_free;
  int rgb_gpio;
  uint32_t tx_dropped, uptime_ms;
  uint32_t mic_rate, spk_rate;
  int mic_pins[3];  // BCLK, WS, SD
  int spk_pins[3];  // BCLK, LRC, DIN
  int oled_addr;    // 7-bit I2C address of the status screen that answered at boot (0x3C / 0x3D), 0 = none (0.6.0)
  const char* cap;  // 0.7.0: INFO cap= letters (DUET_LIVE_CAP); nullptr or "" = no cap field
  uint32_t spk_fs;  // 0.7.0 stage 2: the speaker stream's rate (INFO spk_fs=); 0 = no stream, no field
};
// take=2: take mode with the playback settings transpose / tempo (firmware 0.5.0; take=1 was 0.4.x: take mode only).
// oled=0, or oled=1;oled_addr=<decimal 7-bit address> (firmware 0.6.0): whether the status screen answered at boot.
// It is part of the head, so it is never left out. On the board (typical values, test_live) the tail fields that no
// longer fit are then: without a screen tx_dropped, psram_free, uptime_ms (psram_free and uptime_ms already did not
// fit in 0.5.0); with a screen heap_free;rgb_gpio, psram_free, uptime_ms (tx_dropped fits again).
// Writes "flash=..;psram=..;live=1;mic_rate=..;spk_rate=..;mic_pins=a/b/c;spk_pins=a/b/c;take=2;oled=..;chip=..;rev=..;
// cpu_mhz=..;heap_free=..;rgb_gpio=..;tx_dropped=..;psram_free=..;uptime_ms=.." (no trailing ';'), NUL-terminated,
// at most cap - 1 characters. Returns the length.
size_t live_info(char* buf, size_t cap, const LiveInfoFacts& f);
// 0.7.0: cap=<letters> (and in stage 2 spk_fs=<Hz>) follow oled, in the head, so they are never left out.
// Only the first part: flash, psram, the live keys, oled, cap, spk_fs (the simulator appends its own facts after it).
size_t live_info_head(char* buf, size_t cap, const LiveInfoFacts& f);
// Append text to buf[0..n) if all of it fits (with its NUL) in cap; returns the new length.
size_t info_append(char* buf, size_t cap, size_t n, const char* text);

}  // namespace duet
