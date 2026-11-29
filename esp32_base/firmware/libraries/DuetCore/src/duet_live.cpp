#include "duet_live.h"

#include "duet_screen.h"
#include "duet_standin.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

namespace duet {

// ------------------------------------------------------------------ LiveVoice (speaker side)
void LiveVoice::block(int16_t* lr, float gain) {
  SynthCmd c;
  while (q.pop(&c)) synth_apply(synth, c);
  synth.render(lr, SY_PLAY_BLOCK, true, gain);
  blocks.fetch_add(1, std::memory_order_relaxed);
  synth_used();
}

bool LiveVoice::tail_block(int16_t* lr, float gain) {
  if (!used_) return false;
  if (!fading_) {
    begin_stop();
    fading_ = true;
  }
  if (stop_block(lr, gain)) return true;
  synth.reset();
  used_ = fading_ = false;
  return false;
}

void LiveVoice::begin_stop() {
  SynthCmd c;
  while (q.pop(&c)) synth_apply(synth, c);
  synth.release_all_fast();
  stop_left_ = SY_STOP_FADE_BLOCKS;
}

// their: for (int blk = 0; blk < 30 && !voicesIdle() && ok; blk++) { render a block; write it }
bool LiveVoice::stop_block(int16_t* lr, float gain) {
  if (stop_left_ <= 0 || synth.idle()) {
    stop_left_ = 0;
    return false;
  }
  --stop_left_;
  synth.render(lr, SY_PLAY_BLOCK, true, gain);
  blocks.fetch_add(1, std::memory_order_relaxed);
  return true;
}

void LiveVoice::drop_pending() {
  SynthCmd c;
  while (q.pop(&c)) {
  }
}

// ------------------------------------------------------------------ LiveChain
LiveChain::LiveChain()
    : engine_(nullptr), voice_(nullptr), hw_(nullptr), hw_ctx_(nullptr), flags_(0), volume_(100), epoch_(0),
      bpm_(LIVE_DEFAULT_BPM), fake_gap_(FAKE16_GAP) {
  restart_source();
  epoch_.store(0);
  take_state_.store(TS_IDLE);
  take_fake_.store(false);
  take_out_.store(false);
  take_volume_.store(30);
  take_flags_ = TK_MELODY | TK_HARMONY;
  take_bpm_ = LIVE_DEFAULT_BPM;
  take_transpose_ = play_transpose_ = 0;
  take_tempo_ = play_tempo_ = TK_TEMPO_DEFAULT;
  take_result_ = TR_NONE;
  take_seq_ = 0;
  take_n_ = 0;
  take_open_ = false;
  take_note_ = 0;
  take_raw_ = 0;
  take_dur_ms_ = 0;
  bak_n_ = bak_raw_ = 0;
  bak_dur_ms_ = 0;
  bak_flags_ = take_flags_;
  take_kept_ = false;
  take_max_ms_ = TK_MAX_MS;
  take_k_ = 0;
  take_sample_ = 0;
  take_blocks_ = 0;
  take_drain_ = false;
  now_ms_ = 0;
  beat_seen_ = false;
  last_beat_ms_ = 0;
  memset(&host_text_, 0, sizeof(host_text_));
  host_text_on_ = false;
  host_text_until_ = 0;
  memset(&host_rgb_, 0, sizeof(host_rgb_));
  host_rgb_on_ = false;
  host_rgb_until_ = 0;
  own_mode_ = OWN_NORMAL;
  own_until_ = 0;
  play_module_ = 1;
  led_cmd_ = 0xFF;
  led_shown_ = LedOut{0, 0, 0, RGBS_OWN, RGB_STEADY};
  drawn_crc_ = drawn_count_ = 0;
  oled_hw_ = false;
  gestures_ = 0;
  last_gesture_ = G_NONE;
  gesture_seq_ = 0;
  spk_rx_ms_ = spk_report_ms_ = 0;
  spk_seq_ = 0;
  spk_orphaned_ = false;
}

void LiveChain::begin(Engine* engine, LiveVoice* voice, LiveHwFn hw, void* hw_ctx) {
  engine_ = engine;
  voice_ = voice;
  hw_ = hw;
  hw_ctx_ = hw_ctx;
}

bool LiveChain::on_frame(const Frame& f) {
  if (f.type == T_LIVE_CTRL) {
    LiveCtrl c;
    if (parse_live_ctrl(f.payload, f.len, &c)) control(c, f.seq);
    return true;
  }
  if (f.type == T_SYNTH_NOTE) {
    if (f.len == SYNTH_NOTE_LEN) synth_note(f.payload[0], f.payload[1]);
    return true;
  }
  if (f.type == T_TAKE_CTRL) {
    TakeCtrl c;
    if (parse_take_ctrl(f.payload, f.len, &c)) take_ctrl(c, f.seq);
    return true;
  }
  // 0.7.0: the Mac's presence, screen text and colour
  if (f.type == T_HOST_BEAT) {
    beat_seen_ = true;
    last_beat_ms_ = now_ms_;
    return true;
  }
  if (f.type == T_OLED_TEXT) {
    OledText t;
    if (parse_oled_text(f.payload, f.len, &t)) {
      host_text_ = t;
      host_text_on_ = t.ttl_ds != 0;
      host_text_until_ = now_ms_ + (uint32_t)t.ttl_ds * 100u;
      send_board_state(f.seq);
    }
    return true;
  }
  if (f.type == T_RGB) {
    RgbCmd c;
    if (parse_rgb(f.payload, f.len, &c)) {
      c.r = (uint8_t)(((uint32_t)c.r * RGB_CAP + 127) / 255);  // the brightness cap, hue kept
      c.g = (uint8_t)(((uint32_t)c.g * RGB_CAP + 127) / 255);
      c.b = (uint8_t)(((uint32_t)c.b * RGB_CAP + 127) / 255);
      if (c.mode > RGB_BREATHE) c.mode = RGB_STEADY;
      host_rgb_ = c;
      host_rgb_on_ = c.ttl_ds != 0;
      host_rgb_until_ = now_ms_ + (uint32_t)c.ttl_ds * 100u;
      send_board_state(f.seq);
    }
    return true;
  }
  if (f.type == T_SPK_DATA) {
    spk_rx_ms_ = now_ms_;
    if (!voice_) return true;
    if (f.len % 2) {
      voice_->stream.refuse();
      return true;
    }
    int16_t x[SPK_FRAME_MAX];
    const size_t n = f.len / 2;
    for (size_t i = 0; i < n; ++i) x[i] = (int16_t)get_u16(f.payload + 2 * i);
    voice_->stream.write(x, n, f.seq);
    return true;
  }
  if (f.type == T_SPK_CTRL) {
    spk_rx_ms_ = now_ms_;
    if (voice_) {
      SpkStream& st = voice_->stream;
      const uint8_t cmd = f.payload[0], g = f.payload[1];
      if (g != 0xFF) st.set_gain(g);
      if (cmd == SPKC_START) {
        st.start();
        spk_orphaned_ = false;
        spk_report_ms_ = now_ms_;
      } else if (cmd == SPKC_STOP) {
        st.stop();
      } else if (cmd == SPKC_FLUSH) {
        st.flush();
      }
    }
    send_spk_state(f.seq, true);
    return true;
  }
  if (f.type == T_BOARD_QUERY) {
    send_board_state(f.seq);
    return true;
  }
  if (f.type == T_LED) {  // sketch 1's LED frame (0.6.1 kept it in the sketch; now here so the simulator shows it too)
    led_cmd_ = f.payload[0] <= 2 ? f.payload[0] : 0;
    return true;
  }
  return false;
}

void LiveChain::restart_source() {
  tracker_.reset();
  fake_pos_ = 0;
  hops_ = 0;
  heard_n_ = sung_n_ = 0;
  note_seq_ = state_seq_ = hop_seq_ = 0;
  heard_i_ = 0;
  heard_on_ms_ = 0;
  have_prev_ = false;
  prev_dur_ms_ = 0;
  sung_ = -1;
  heard_open_ = false;
  freq_ = 0.0f;
  conf_ = 0;
  level_ = -100;
  cents_ = 0;
  epoch_.fetch_add(1);
}

void LiveChain::release_all(uint8_t old_flags) {
  const uint8_t src = (old_flags & LC_FAKE) ? LN_FAKE : 0;
  const uint32_t t = hops_ * LIVE_HOP_MS;
  if (tracker_.active() >= 0 && (!guard_ || heard_open_)) emit(LN_HEARD_OFF, (uint8_t)tracker_.active(), 0, src, t);
  heard_open_ = false;
  end_sung(src, t);
  tracker_.reset();  // heard = -1 from now on
}

void LiveChain::control(const LiveCtrl& c, int reply_seq) {
  const uint8_t old = flags_.load();
  uint8_t nf = c.flags & LC_KNOWN;
  if (take_state() != TS_IDLE && (nf & (LC_LISTEN | LC_SING))) {  // a take owns the microphone and the speaker
    nf &= (uint8_t)~(LC_LISTEN | LC_SING);
    if (engine_) engine_->log("duet_live: LIVE_CTRL listen / sing ignored while a take records or plays");
  }
  if (nf & LC_SING) take_out_.store(false);
  const bool was_listen = (old & LC_LISTEN) != 0, listen = (nf & LC_LISTEN) != 0;
  const bool fake_changed = ((old ^ nf) & LC_FAKE) != 0;
  // Sounding notes end (with their OFF events) before the source stops or changes.
  if (was_listen && (!listen || fake_changed)) release_all(old);
  if ((old & LC_SING) && !(nf & LC_SING)) synth_cmd(SC_ALL_OFF, 0, 0);
  volume_.store(c.volume > 100 ? 100 : c.volume);
  guard_ = c.guard > 100 ? 100 : c.guard;
  bpm_ = c.bpm ? c.bpm : LIVE_DEFAULT_BPM;
  flags_.store(nf);
  if (listen && (!was_listen || fake_changed)) restart_source();
  if (reply_seq >= 0) send_state((uint8_t)reply_seq, true);
}

void LiveChain::synth_note(uint8_t midi, uint8_t vel) {
  if (!singing() || midi > 127) return;
  if (vel) {
    synth_cmd(SC_NOTE_ON, midi, vel);
    emit(LN_SUNG_ON, midi, vel, LN_FROM_HOST, now_ms());
  } else {
    synth_cmd(SC_NOTE_OFF, midi, 0);
    emit(LN_SUNG_OFF, midi, 0, LN_FROM_HOST, now_ms());
  }
}

void LiveChain::hop_fake() {
  fake16_fill(fake_pos_, x16_, PT_HOP, fake_gap_);
  fake_pos_ += PT_HOP;
  PitchEvent ev[PitchTracker::MAX_EVENTS];
  const int n = tracker_.hop_i16(x16_, ev);
  after_hop(x16_, n, ev);
}

void LiveChain::hop_raw(const int32_t* raw) {
  tracker_.set_settle((guard_ && listening() && take_state() != TS_RECORDING) ? LIVE_FAST_SETTLE : PT_SETTLE_FRAMES);
  for (int i = 0; i < PT_HOP; i++) x16_[i] = PitchTracker::raw_to_i16(raw[i]);
  PitchEvent ev[PitchTracker::MAX_EVENTS];
  const int n = tracker_.hop_raw(raw, ev);
  after_hop(x16_, n, ev);
}

void LiveChain::after_hop(const int16_t* x16, int n_ev, const PitchEvent* ev) {
  if (flags_.load() & LC_MONITOR) {
    for (int i = 0; i < PT_HOP; i++) put_u16(hop_payload_ + 2 * i, (uint16_t)x16[i]);
    if (engine_) engine_->send(T_MIC_HOP, hop_seq_, hop_payload_, MIC_HOP_LEN);
    ++hop_seq_;
  }
  ++hops_;
  const uint32_t t = hops_ * LIVE_HOP_MS;
  const uint8_t src = source_fake() ? LN_FAKE : 0;
  const bool recording = take_state() == TS_RECORDING;
  const int n_take = recording ? n_ev : 0;
  if (recording) n_ev = 0;  // a take only stores her notes: take_after_hop below, after the hop facts
  for (int k = 0; k < n_ev; ++k) {
    const PitchEvent& e = ev[k];
    if (e.kind == PT_NOTE_OFF) {
      if (guard_ && !heard_open_) continue;  // the OFF of a note the guard dropped
      heard_open_ = false;
      emit(LN_HEARD_OFF, e.midi, 0, src, t);
      prev_dur_ms_ = t - heard_on_ms_;
      have_prev_ = true;
      end_sung(src, t);
    } else if (e.kind == PT_NOTE_ON) {
      // The live guard: a note this quiet is taken for the board's own speaker in the microphone, not her voice.
      // The tracker itself (the team's code and constants) is untouched; only this report is dropped.
      if (guard_ && !src) {
        const float r = tracker_.rms();
        const float db_now = r > 0.0f ? 20.0f * log10f(r) : -100.0f;
        if (!(db_now >= -(float)guard_)) continue;
      }
      heard_open_ = true;
      emit(LN_HEARD_ON, e.midi, e.vel, src, t);
      ++heard_n_;
      end_sung(src, t);  // her next note replaces Duet's (normally her OFF came first and ended it)
      const int i = heard_i_++;
      const float onset = beats(t);
      const float prev = have_prev_ ? beats(prev_dur_ms_) : -1.0f;
      heard_on_ms_ = t;
      const int m = (engine_ && engine_->plugin()) ? engine_->plugin_step(i, onset, e.midi, prev) : -1;
      if (m >= 0) {
        sung_ = m;
        ++sung_n_;
        emit(LN_SUNG_ON, (uint8_t)m, e.vel, src, t);
        synth_cmd(SC_NOTE_ON, (uint8_t)m, e.vel);
      }
    }
  }
  // latest-hop facts for LIVE_STATE
  freq_ = tracker_.freq();
  conf_ = (uint8_t)pt_constrain((long)lroundf(tracker_.conf() * 100.0f), 0L, 100L);
  const float rms = tracker_.rms();
  float db = rms > 0.0f ? 20.0f * log10f(rms) : -100.0f;
  db = pt_constrain(db, -100.0f, 0.0f);  // also catches -inf; a NaN rms stays at -100 below
  level_ = (int8_t)(db == db ? lroundf(db) : -100);
  cents_ = (int8_t)pt_constrain((long)lroundf(tracker_.cents()), -50L, 50L);
  if (hops_ % LIVE_STATE_EVERY == 0) send_state(state_seq_++, false);
  if (recording) take_after_hop(n_take, ev, (uint8_t)(src | LN_TAKE), t);
}

void LiveChain::end_sung(uint8_t src, uint32_t t_ms) {
  if (sung_ < 0) return;
  emit(LN_SUNG_OFF, (uint8_t)sung_, 0, src, t_ms);
  synth_cmd(SC_NOTE_OFF, (uint8_t)sung_, 0);
  sung_ = -1;
}

void LiveChain::emit(uint8_t kind, uint8_t midi, uint8_t vel, uint8_t fl, uint32_t t_ms) {
  LiveNote n{kind, midi, vel, fl, t_ms};
  uint8_t p[LIVE_NOTE_LEN];
  pack_live_note(n, p);
  if (engine_) engine_->send(T_LIVE_NOTE, note_seq_, p, LIVE_NOTE_LEN);
  ++note_seq_;
}

void LiveChain::synth_cmd(uint8_t op, uint8_t midi, uint8_t vel) {
  // Only while SING is on: with the speaker off nothing renders, and the speaker side drops what is queued.
  if (!voice_ || !(flags_.load() & LC_SING)) return;
  voice_->q.push(SynthCmd{op, midi, vel});
}

void LiveChain::send_state(uint8_t seq, bool reply) {
  LiveHw hw{false, false, false, 0, 0};
  if (hw_) hw_(&hw, hw_ctx_);
  LiveState s;
  s.flags = (uint8_t)((flags_.load() & LC_KNOWN) | (hw.mic_up ? LS_MIC_UP : 0) | (hw.spk_up ? LS_SPK_UP : 0) |
                      (hw.error ? LS_ERROR : 0) | (reply ? LS_REPLY : 0));
  s.volume = volume_.load();
  s.heard = (int8_t)tracker_.active();
  s.sung = (int8_t)sung_;
  s.freq = freq_;
  s.conf = conf_;
  s.level = level_;
  s.cents = cents_;
  s.hops = hops_;
  s.heard_n = heard_n_;
  s.sung_n = sung_n_;
  s.spk_blocks = voice_ ? voice_->blocks.load(std::memory_order_relaxed) : 0;
  uint8_t p[LIVE_STATE_LEN];
  pack_live_state(s, p);
  if (engine_) engine_->send(T_LIVE_STATE, seq, p, LIVE_STATE_LEN);
}

// ------------------------------------------------------------------ take mode
// Her notes while recording: their recordEvent() (on: only if room for the matching off; off: only if a note is
// open), each stored event also sent as LIVE_NOTE with LN_TAKE. Then their auto-stop when the table is full.
void LiveChain::take_after_hop(int n_ev, const PitchEvent* ev, uint8_t src, uint32_t t) {
  for (int k = 0; k < n_ev; ++k) {
    const PitchEvent& e = ev[k];
    if (e.kind == PT_NOTE_ON) {
      if (take_n_ < TK_MAX_EVENTS - 1) {  // their: keep space for matching note-off
        take_ev_[take_n_++] = TakeEvt{t, e.midi, e.vel, 1, 0};
        take_open_ = true;
        take_note_ = e.midi;
        ++heard_n_;
        emit(LN_HEARD_ON, e.midi, e.vel, src, t);
      }
    } else if (take_open_) {
      take_ev_[take_n_++] = TakeEvt{t, take_note_, 0, 0, 0};
      take_open_ = false;
      emit(LN_HEARD_OFF, take_note_, 0, src, t);
    }
  }
  if (take_n_ >= TK_MAX_EVENTS - 2) {  // their: if (shortPress || evtCount >= MAX_EVENTS - 2) stop
    take_stop(true, TR_FULL, false);
    send_take_state(take_seq_++, false, false);
  } else if (t >= take_max_ms_) {
    take_stop(true, TR_OK, false);
    send_take_state(take_seq_++, false, false);
  } else if (hops_ % LIVE_STATE_EVERY == 0) {
    send_take_state(take_seq_++, false, false);
  }
}

void LiveChain::take_start(uint8_t flags, bool by_button) {
  (void)by_button;
  if (take_state() == TS_RECORDING) return;  // already recording: nothing changes
  if (live_busy()) {
    take_result_ = TR_REFUSED;
    return;
  }
  if (take_state() == TS_PLAYING) take_stop_play(by_button);
  // 0.7.0: keep the current take aside until this recording proves itself (take_stop, TK_KEEP_MS)
  bak_n_ = take_n_;
  for (int i = 0; i < take_n_; ++i) bak_ev_[i] = take_ev_[i];
  for (int i = 0; i < take_n_ / 2; ++i) bak_harm_[i] = take_harm_[i];
  bak_raw_ = take_raw_;
  bak_dur_ms_ = take_dur_ms_;
  bak_flags_ = take_flags_;
  take_kept_ = false;
  take_flags_ = (uint8_t)(flags & TK_KNOWN);
  take_fake_.store((flags & TK_FAKE) != 0);
  take_n_ = 0;
  take_open_ = false;
  take_raw_ = 0;
  take_dur_ms_ = 0;
  take_result_ = TR_NONE;
  play_module_ = 1;  // whatever plays this take after it stops is "M1 PLAY" (the double click sets 2 for its replay)
  const uint8_t keep = note_seq_;  // LIVE_NOTE seq runs on across takes (only LISTEN restarts it)
  restart_source();                // tracker, hop clock (t_ms from 0), epoch: the mic task restarts its schedule
  note_seq_ = keep;
  take_state_.store(TS_RECORDING);
}

// their stopRecording() (close an open note at the stop time), then cleanRecording(), then the plug-in over the
// cleaned notes, then (play) the playback.
void LiveChain::take_stop(bool play, uint8_t result, bool by_button) {
  if (take_state() != TS_RECORDING) return;
  const uint32_t t = hops_ * LIVE_HOP_MS;
  if (take_open_ && take_n_ < TK_MAX_EVENTS) {
    take_ev_[take_n_++] = TakeEvt{t, take_note_, 0, 0, 0};
    emit(LN_HEARD_OFF, take_note_, 0, (uint8_t)(LN_TAKE | (take_fake_.load() ? LN_FAKE : 0)), t);
  }
  take_open_ = false;
  tracker_.reset();
  take_state_.store(TS_IDLE);
  take_raw_ = take_n_ / 2;
  take_n_ = take_clean(take_ev_, take_n_);
  const int n = take_n_ / 2;
  take_dur_ms_ = n ? take_ev_[take_n_ - 1].ms : 0;
  if (n == 0 && t < TK_KEEP_MS && bak_n_ > 0) {  // abortive: the previous take stays the current one
    take_n_ = bak_n_;
    for (int i = 0; i < bak_n_; ++i) take_ev_[i] = bak_ev_[i];
    for (int i = 0; i < bak_n_ / 2; ++i) take_harm_[i] = bak_harm_[i];
    take_raw_ = bak_raw_;
    take_dur_ms_ = bak_dur_ms_;
    take_flags_ = bak_flags_;
    take_fake_.store((bak_flags_ & TK_FAKE) != 0);
    take_result_ = TR_KEPT;
    take_kept_ = true;
    return;
  }
  if (n == 0) {
    take_result_ = TR_NO_NOTES;
    return;
  }
  // Duet's note for each cleaned note: the live chain's call (onset, prev_dur in beats at the take's bpm)
  const float bps = (float)take_bpm_ / 60.0f;
  for (int i = 0; i < n; ++i) {
    const float onset = (float)take_ev_[2 * i].ms / 1000.0f * bps;
    const float prev =
        i > 0 ? (float)(take_ev_[2 * i - 1].ms - take_ev_[2 * i - 2].ms) / 1000.0f * bps : -1.0f;
    const int m = (engine_ && engine_->plugin()) ? engine_->plugin_step(i, onset, take_ev_[2 * i].note, prev) : -1;
    take_harm_[i] = (int8_t)(m >= 0 && m <= 127 ? m : -1);
  }
  take_result_ = result;
  if (play) take_play(take_flags_, by_button);
}

void LiveChain::take_play(uint8_t flags, bool by_button) {
  (void)by_button;
  if (take_state() == TS_RECORDING) return;
  if (live_busy()) {
    take_result_ = TR_REFUSED;
    return;
  }
  if (take_state() == TS_PLAYING) take_stop_play(by_button);  // play again from the start
  take_flags_ = (uint8_t)((take_flags_ & TK_FAKE) | (flags & (TK_MELODY | TK_HARMONY)));
  if (take_n_ == 0 || !(take_flags_ & (TK_MELODY | TK_HARMONY))) {  // no take, or nothing chosen to play
    take_result_ = TR_NO_NOTES;
    return;
  }
  if (take_result_ != TR_FULL) take_result_ = TR_OK;
  take_kept_ = false;
  play_transpose_ = take_transpose_;  // after take_stop_play above: the old playback's OFFs used its own settings
  play_tempo_ = take_tempo_;
  take_k_ = 0;
  take_sample_ = 0;
  take_blocks_ = 0;
  take_drain_ = true;
  take_out_.store(true);
  take_state_.store(TS_PLAYING);
}

// Stop a playback: the notes that are sounding end (their OFF events at the playback time); the speaker side
// then runs its stop fade (LiveVoice::begin_stop), as their playStop does.
void LiveChain::take_stop_play(bool by_button) {
  (void)by_button;
  if (take_state() != TS_PLAYING) return;
  if (take_k_ % 2 == 1) {  // note take_k_ / 2 is on, its off not reached yet
    const int i = take_k_ / 2;
    const uint32_t t = voice_ ? (uint32_t)(take_sample_ * 1000u / voice_->synth.rate()) : 0;
    if (take_flags_ & TK_MELODY) emit(LN_HEARD_OFF, take_play_note(take_ev_[2 * i].note, play_transpose_), 0, LN_TAKE, t);
    if ((take_flags_ & TK_HARMONY) && take_harm_[i] >= 0)
      emit(LN_SUNG_OFF, take_play_note((uint8_t)take_harm_[i], play_transpose_), 0, LN_TAKE, t);
  }
  take_state_.store(TS_IDLE);
}

// The playback settings act here (and in play_block's due time): the played note = stored note + transpose
// (clamped; the on and the off of note i both come from take_ev_[2i] and take_harm_[i], so they always match), the
// played time = stored ms * 100 / tempo. "No harmony" (-1) is tested on the stored value, before transposing.
void LiveChain::take_apply(int k) {
  const int i = k / 2;
  const uint32_t t = take_play_ms(take_ev_[k].ms, play_tempo_);
  const uint8_t note = take_play_note(take_ev_[2 * i].note, play_transpose_), vel = take_ev_[2 * i].vel;
  const int h = take_harm_[i];
  const uint8_t hn = h >= 0 ? take_play_note((uint8_t)h, play_transpose_) : 0;
  Synth& sy = voice_->synth;
  const bool mel = (take_flags_ & TK_MELODY) != 0, harm = (take_flags_ & TK_HARMONY) && h >= 0;
  if (k % 2 == 0) {
    if (mel) {
      sy.note_on(note, vel);
      emit(LN_HEARD_ON, note, vel, LN_TAKE, t);
    }
    if (harm) {
      sy.note_on(hn, vel);
      emit(LN_SUNG_ON, hn, vel, LN_TAKE, t);
    }
  } else {
    if (mel) {
      sy.note_off(note);
      emit(LN_HEARD_OFF, note, 0, LN_TAKE, t);
    }
    if (harm) {
      sy.note_off(hn);
      emit(LN_SUNG_OFF, hn, 0, LN_TAKE, t);
    }
  }
}

// One block of their playback loop: per sample, start / end every note that is due (event sample = played ms *
// rate / 1000 in 64 bits: 240000 ms * 22050 does not fit u32), render, master volume, clip, int16, L = R. Done when no event is left and the voices are idle.
bool LiveChain::play_block(int16_t* lr) {
  if (take_state() != TS_PLAYING || !voice_) return false;
  Synth& sy = voice_->synth;
  if (take_drain_) {  // a playback starts: drop commands queued for the real-time path, and silence every voice
    SynthCmd c;       // (their playback start: voices[i].active = false; fastRelease = false). Without the reset, a
    while (voice_->q.pop(&c)) {  // replay during a playback would leave the old notes' voices gated forever.
    }
    sy.reset();
    take_drain_ = false;
  }
  const float g = synth_gain(take_volume_.load());
  const uint64_t rate = sy.rate();
  for (int i = 0; i < SY_PLAY_BLOCK; i++) {
    while (take_k_ < take_n_ && (uint64_t)take_play_ms(take_ev_[take_k_].ms, play_tempo_) * rate / 1000u <= take_sample_)
      take_apply(take_k_++);
    float s = sy.render_sample() * g;
    if (s > 1.0f) s = 1.0f;
    else if (s < -1.0f) s = -1.0f;
    const int16_t v16 = (int16_t)(s * 32767.0f);
    lr[2 * i] = v16;
    lr[2 * i + 1] = v16;
    take_sample_++;
  }
  voice_->blocks.fetch_add(1, std::memory_order_relaxed);
  voice_->synth_used();
  ++take_blocks_;
  if (take_k_ >= take_n_ && sy.idle()) {  // their: if (!haveEvt && voicesIdle()) break;  finished
    take_state_.store(TS_IDLE);
    send_take_state(take_seq_++, false, false);
  } else if (take_blocks_ % 9 == 0) {
    send_take_state(take_seq_++, false, false);
  }
  return true;
}

void LiveChain::take_speaker_failed() {
  if (take_state() != TS_PLAYING) return;
  take_stop_play(false);
  take_result_ = TR_SPK_FAILED;
  send_take_state(take_seq_++, false, false);
}

void LiveChain::take_mic_failed() {
  if (take_state() != TS_RECORDING || take_fake_.load()) return;
  take_stop(false, TR_OK, false);
  take_result_ = TR_MIC_FAILED;
  send_take_state(take_seq_++, false, false);
}

void LiveChain::take_ctrl(const TakeCtrl& c, int reply_seq) {
  const uint8_t vol = c.volume > 100 ? 100 : c.volume;
  switch (c.cmd) {
    case TK_CMD_START:
      if (take_state() != TS_RECORDING && !live_busy()) {
        take_volume_.store(vol);
        take_bpm_ = c.bpm ? c.bpm : LIVE_DEFAULT_BPM;
        take_transpose_ = take_clamp_transpose(c.transpose);  // for the playback after the stop
        take_tempo_ = take_clamp_tempo(c.tempo);
      }
      take_start(c.flags, false);
      break;
    case TK_CMD_STOP_PLAY: take_stop(true, TR_OK, false); break;
    case TK_CMD_STOP: take_stop(false, TR_OK, false); break;
    case TK_CMD_PLAY:
      if (take_state() != TS_RECORDING && !live_busy()) {
        take_volume_.store(vol);
        take_transpose_ = take_clamp_transpose(c.transpose);
        take_tempo_ = take_clamp_tempo(c.tempo);
        take_result_ = TR_NONE;  // a new playback: TR_OK unless refused
      }
      take_play(c.flags, false);
      play_module_ = 1;
      break;
    case TK_CMD_STOP_PLAYBACK: take_stop_play(false); break;
    case TK_CMD_SETTINGS:  // 0.7.0: settings only
      take_volume_.store(vol);
      take_transpose_ = take_clamp_transpose(c.transpose);
      take_tempo_ = take_clamp_tempo(c.tempo);
      break;
    default: break;  // TK_CMD_QUERY and unknown commands: just the state
  }
  if (reply_seq >= 0) send_take_state((uint8_t)reply_seq, true, false);
}

// 0.7.0: the gestures of duet_gesture.h and what they do (VERIFY_CONTRACT.md 2.2; duet_live.h, button()).
void LiveChain::button(uint32_t now, bool pressed) {
  now_ms_ = now;
  if (voice_ && voice_->stream.open()) {  // 0.7.0 stage 2: the stream's reports; a Mac that vanished closes it
    const bool beat_recent = beat_seen_ && now - last_beat_ms_ < SPK_ORPHAN_MS;
    if (!beat_recent && now - spk_rx_ms_ >= SPK_ORPHAN_MS) {
      voice_->stream.stop();
      voice_->stream.set_gain(0);  // the next start is silent until a Mac raises it again
      spk_orphaned_ = true;
      send_spk_state(spk_seq_++, false);
    } else if (now - spk_report_ms_ >= SPK_REPORT_MS) {
      spk_report_ms_ = now;
      send_spk_state(spk_seq_++, false);
    }
  }
  if (own_mode_ == OWN_M3 && (int32_t)(own_until_ - now) <= 0) own_mode_ = OWN_NORMAL;
  const uint8_t ts = take_state();
  Gesture g;
  if (gbtn_.step(now, pressed, ts != TS_IDLE, &g)) on_gesture(g);
}

void LiveChain::on_gesture(const Gesture& g) {
  const uint8_t ts = take_state();
  const bool host = host_present();
  bool acted = false, take_touched = false;
  switch (g.kind) {
    case G_SINGLE:
      take_touched = true;
      if (ts == TS_RECORDING) {  // stop, clean, harmonise, play back (as 0.6.1's short press)
        play_module_ = 1;
        take_stop(true, TR_OK, true);
        acted = true;
      } else if (ts == TS_PLAYING) {
        take_stop_play(true);
        acted = true;
      } else {  // record with the real microphone (0.6.1: the long press)
        own_mode_ = OWN_NORMAL;
        take_start((uint8_t)(take_flags_ & (TK_MELODY | TK_HARMONY)), true);
        acted = take_state() == TS_RECORDING;
      }
      break;
    case G_DOUBLE:
      if (!host) {  // no Mac: the last take again (0.6.1's double click)
        own_mode_ = OWN_NORMAL;
        take_touched = true;
        if (!live_busy()) take_result_ = TR_NONE;
        take_play(take_flags_, true);
        play_module_ = 2;
        acted = take_state() == TS_PLAYING;
      }
      break;
    case G_TRIPLE:
      if (!host) {
        own_mode_ = OWN_M3;
        own_until_ = g.t_ms + SCREEN_M3_MS;
        acted = true;
      }
      break;
    case G_LONG:
      if (!host) {
        own_mode_ = OWN_CAT;
        acted = true;
      }
      break;
    default: break;  // many: reported, no action
  }
  if (take_touched) send_take_state(take_seq_++, false, true);
  ++gestures_;
  last_gesture_ = g.kind;
  GestureMsg m{g.kind,
               (uint8_t)((g.immediate ? GF_IMMEDIATE : 0) | (host ? GF_HOST_PRESENT : 0) | (acted ? GF_ACTED : 0) |
                         (ts == TS_RECORDING && take_kept_ ? GF_KEPT : 0)),
               g.clicks, take_state(), g.t_ms};
  uint8_t p[GESTURE_LEN];
  pack_gesture(m, p);
  if (engine_) engine_->send(T_GESTURE, gesture_seq_++, p, GESTURE_LEN);
}

LedOut LiveChain::led_update(uint32_t now, bool host_alive, bool hw_error) {
  LedOut o{0, 0, 0, RGBS_OWN, RGB_STEADY};
  const uint8_t ts = take_state();
  if (hw_error) {
    o.r = ((now / 100) & 1) ? 24 : 0;  // red 5 Hz: an I2S begin failed
    o.src = RGBS_ERROR;
  } else if (ts == TS_RECORDING) {
    o.r = ((now / 250) & 1) ? 24 : 4;  // purple pulse: recording a take
    o.b = 12;
    o.src = RGBS_RECORDING;
  } else if (host_rgb_active()) {
    o.src = RGBS_HOST;
    o.mode = host_rgb_.mode;
    if (host_rgb_.mode == RGB_STEADY) {
      o.r = host_rgb_.r;
      o.g = host_rgb_.g;
      o.b = host_rgb_.b;
    } else if (host_rgb_.mode == RGB_BREATHE) {  // 3 s triangle between 15 % and 100 %
      const uint32_t ph = now % 3000u, tri = ph < 1500u ? ph : 3000u - ph;
      const uint32_t f = 150u + 850u * tri / 1500u;
      o.r = (uint8_t)((host_rgb_.r * f + 500u) / 1000u);
      o.g = (uint8_t)((host_rgb_.g * f + 500u) / 1000u);
      o.b = (uint8_t)((host_rgb_.b * f + 500u) / 1000u);
    }  // RGB_OFF: dark while it is in force
  } else if (host_alive && led_cmd_ != 0xFF) {
    const bool on = led_cmd_ == 1 || (led_cmd_ == 2 && ((now / 250) & 1));
    o.g = on ? 24 : 0;  // green: the host's LED command
  } else if (ts == TS_PLAYING) {
    o.g = 12;  // cyan: playing a take
    o.b = 12;
  } else if (listening()) {
    o.r = o.g = o.b = 8;  // dim white: listening
  } else if (host_alive) {
    o.b = 12;  // steady dim blue: host is talking
  } else {
    o.b = (now % 1000) < 50 ? 12 : 0;  // blue blip each second: no host
  }
  led_shown_ = o;
  return o;
}

void LiveChain::send_spk_state(uint8_t seq, bool reply) {
  LiveHw hw{false, false, false, 0, 0};
  if (hw_) hw_(&hw, hw_ctx_);
  SpkState s;
  memset(&s, 0, sizeof(s));
  const SpkCounters c = voice_ ? voice_->stream.counters() : SpkCounters{};
  const bool muted = c.open && stream_muted();
  s.flags = (uint8_t)((c.open ? SS_OPEN : 0) | (muted ? SS_MUTED : 0) | (c.primed ? SS_PRIMED : 0) |
                      (c.open && !muted && hw.spk_up ? SS_OUT : 0) | (spk_orphaned_ ? SS_ORPHANED : 0) |
                      (reply ? SS_REPLY : 0));
  s.gain = c.gain;
  s.level = c.level;
  s.level_ms = (uint16_t)((uint64_t)c.level * 1000u / STREAM_FS);
  s.rx_samples = c.rx_samples;
  s.played = c.played;
  s.underruns = c.underruns;
  s.overflow = c.overflow;
  s.crc = c.crc;
  s.peak = c.peak;
  s.ring_ms = (uint16_t)(SPK_RING * 1000u / STREAM_FS);
  s.fs = STREAM_FS;
  s.rx_frames = c.rx_frames;
  s.seq_gaps = c.seq_gaps;
  s.refused = c.refused;
  s.rx_pending = hw.rx_pending;
  s.out_short = hw.spk_short;
  s.dev_ms = now_ms_;
  uint8_t p[SPK_STATE_LEN];
  pack_spk_state(s, p);
  if (engine_) engine_->send(T_SPK_STATE, seq, p, SPK_STATE_LEN);
}

void LiveChain::send_board_state(uint8_t seq) {
  BoardState b;
  memset(&b, 0, sizeof(b));
  const bool beat = beat_seen_;
  const bool text = host_text_active(), rgb = host_rgb_active();
  b.flags = (uint8_t)((host_present() ? BF_HOST_PRESENT : 0) | (text ? BF_SCREEN_HOST : 0) |
                      (text && host_breathe() ? BF_BREATHE : 0) | (oled_hw_ ? BF_OLED_HW : 0) |
                      (gbtn_.pressed() ? BF_BTN_PRESSED : 0) | (gbtn_.raw() ? BF_BTN_RAW : 0) |
                      (beat ? BF_BEAT_SEEN : 0));
  b.own_mode = own_mode_;
  b.take_state = take_state();
  b.rgb_src = led_shown_.src;
  b.rgb_mode = led_shown_.mode;
  if (rgb) {
    b.target[0] = host_rgb_.r;
    b.target[1] = host_rgb_.g;
    b.target[2] = host_rgb_.b;
  } else {
    b.target[0] = led_shown_.r;
    b.target[1] = led_shown_.g;
    b.target[2] = led_shown_.b;
  }
  b.shown[0] = led_shown_.r;
  b.shown[1] = led_shown_.g;
  b.shown[2] = led_shown_.b;
  b.last_gesture = last_gesture_;
  ScreenState ss;
  screen_snapshot(*this, &ss);
  ScreenDraw d;
  screen_describe(ss, &d);
  b.text_len = (uint16_t)screen_text(d, b.text, sizeof(b.text));
  b.n_lines = (uint8_t)d.n;
  b.screen_crc = crc32_bytes(0, (const uint8_t*)b.text, b.text_len);
  b.drawn_crc = drawn_crc_;
  b.drawn_count = drawn_count_;
  b.screen_ttl_ms = text ? host_text_until_ - now_ms_ : 0;
  b.rgb_ttl_ms = rgb ? host_rgb_until_ - now_ms_ : 0;
  b.beat_age_ms = beat ? now_ms_ - last_beat_ms_ : 0xFFFFFFFFu;
  b.gestures = gestures_;
  b.uptime_ms = now_ms_;
  uint8_t p[BOARD_STATE_MAX];
  const size_t n = pack_board_state(b, p);
  if (engine_) engine_->send(T_BOARD_STATE, seq, p, (uint16_t)n);
}

void LiveChain::send_take_state(uint8_t seq, bool reply, bool by_button) {
  TakeState s;
  const uint8_t st = take_state();
  s.state = st;
  s.result = take_result_;
  s.flags = (uint8_t)(take_flags_ | (by_button ? TF_BUTTON : 0) | (reply ? TF_REPLY : 0));
  s.volume = take_volume_.load();
  const bool playing = st == TS_PLAYING;
  s.transpose = playing ? play_transpose_ : take_transpose_;
  s.tempo = playing ? play_tempo_ : take_tempo_;
  if (st == TS_RECORDING) {
    const int raw = (take_n_ + 1) / 2;  // an open note counts
    s.notes = (uint16_t)raw;
    s.raw_notes = (uint16_t)raw;
    s.pos_ms = hops_ * LIVE_HOP_MS;
    s.dur_ms = s.pos_ms;
  } else {
    s.notes = (uint16_t)(take_n_ / 2);
    s.raw_notes = (uint16_t)take_raw_;
    s.pos_ms = (playing && voice_) ? (uint32_t)(take_sample_ * 1000u / voice_->synth.rate()) : 0;  // played time
    s.dur_ms = take_play_ms(take_dur_ms_, s.tempo);  // the length on the played timeline
  }
  uint8_t p[TAKE_STATE_LEN];
  pack_take_state(s, p);
  if (engine_) engine_->send(T_TAKE_STATE, seq, p, TAKE_STATE_LEN);
}

// ------------------------------------------------------------------ INFO
size_t info_append(char* buf, size_t cap, size_t n, const char* text) {
  const size_t k = strlen(text);
  if (n + k + 1 > cap) return n;  // +1 for the NUL
  memcpy(buf + n, text, k + 1);
  return n + k;
}

size_t live_info_head(char* buf, size_t cap, const LiveInfoFacts& f) {
  if (cap == 0) return 0;
  char tmp[80];
  buf[0] = 0;
  size_t n = 0;
  snprintf(tmp, sizeof(tmp), "flash=%lu;psram=%lu", (unsigned long)f.flash, (unsigned long)f.psram);
  n = info_append(buf, cap, n, tmp);
  snprintf(tmp, sizeof(tmp), ";live=1;mic_rate=%lu;spk_rate=%lu", (unsigned long)f.mic_rate, (unsigned long)f.spk_rate);
  n = info_append(buf, cap, n, tmp);
  snprintf(tmp, sizeof(tmp), ";mic_pins=%d/%d/%d;spk_pins=%d/%d/%d", f.mic_pins[0], f.mic_pins[1], f.mic_pins[2],
           f.spk_pins[0], f.spk_pins[1], f.spk_pins[2]);
  n = info_append(buf, cap, n, tmp);
  n = info_append(buf, cap, n, ";take=2");  // take mode (TAKE_CTRL / TAKE_STATE, the button) + transpose / tempo
  if (f.oled_addr > 0 && f.oled_addr < 128) {  // the status screen (0.6.0), as one append: both fields or neither
    snprintf(tmp, sizeof(tmp), ";oled=1;oled_addr=%d", f.oled_addr);
    n = info_append(buf, cap, n, tmp);
  } else {
    n = info_append(buf, cap, n, ";oled=0");
  }
  if (f.cap && f.cap[0]) {  // 0.7.0
    snprintf(tmp, sizeof(tmp), ";cap=%.8s", f.cap);
    n = info_append(buf, cap, n, tmp);
  }
  if (f.spk_fs) {
    snprintf(tmp, sizeof(tmp), ";spk_fs=%lu", (unsigned long)f.spk_fs);
    n = info_append(buf, cap, n, tmp);
  }
  return n;
}

size_t live_info(char* buf, size_t cap, const LiveInfoFacts& f) {
  if (cap == 0) return 0;
  char tmp[80];
  size_t n = live_info_head(buf, cap, f);
  snprintf(tmp, sizeof(tmp), ";chip=%.20s;rev=%u;cpu_mhz=%u", f.chip ? f.chip : "?", f.rev, f.cpu_mhz);
  n = info_append(buf, cap, n, tmp);
  snprintf(tmp, sizeof(tmp), ";heap_free=%lu;rgb_gpio=%d", (unsigned long)f.heap_free, f.rgb_gpio);
  n = info_append(buf, cap, n, tmp);
  snprintf(tmp, sizeof(tmp), ";tx_dropped=%lu", (unsigned long)f.tx_dropped);
  n = info_append(buf, cap, n, tmp);
  snprintf(tmp, sizeof(tmp), ";psram_free=%lu", (unsigned long)f.psram_free);
  n = info_append(buf, cap, n, tmp);
  snprintf(tmp, sizeof(tmp), ";uptime_ms=%lu", (unsigned long)f.uptime_ms);
  n = info_append(buf, cap, n, tmp);
  return n;
}

}  // namespace duet
