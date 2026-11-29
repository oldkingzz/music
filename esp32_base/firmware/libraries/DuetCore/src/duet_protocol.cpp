#include "duet_protocol.h"

#include <string.h>

namespace duet {

bool len_range(uint8_t type, uint16_t* min_len, uint16_t* max_len) {
  uint16_t lo, hi;
  switch (type) {
    case T_MIC_AUDIO: lo = hi = 480; break;
    case T_SPK_AUDIO: lo = hi = 480; break;
    case T_SERVO: lo = hi = 2; break;
    case T_LED: lo = hi = 1; break;
    case T_PING: lo = hi = 4; break;
    case T_STATUS: lo = hi = 5; break;
    case T_DIAG: lo = hi = 16; break;
    case T_PONG: lo = hi = 8; break;
    case T_HELLO: lo = hi = 0; break;
    case T_CONFIG: lo = CONFIG_HEADER_LEN; hi = (uint16_t)(CONFIG_HEADER_LEN + MAX_POS); break;
    case T_NOTE_IN: lo = hi = NOTE_IN_LEN; break;
    case T_AUDIO_CTRL: lo = hi = 1; break;
    case T_INFO: lo = 1; hi = MAX_TEXT; break;
    case T_NOTE_OUT: lo = hi = NOTE_OUT_LEN; break;
    case T_LOG: lo = 1; hi = MAX_TEXT; break;
    case T_CONFIG_ACK: lo = hi = CONFIG_ACK_LEN; break;
    case T_AUDIO_QUERY: lo = hi = 0; break;
    case T_AUDIO_STATS: lo = hi = AUDIO_STATS_LEN; break;
    case T_LIVE_CTRL: lo = hi = LIVE_CTRL_LEN; break;
    case T_SYNTH_NOTE: lo = hi = SYNTH_NOTE_LEN; break;
    case T_LIVE_NOTE: lo = hi = LIVE_NOTE_LEN; break;
    case T_LIVE_STATE: lo = hi = LIVE_STATE_LEN; break;
    case T_MIC_HOP: lo = hi = MIC_HOP_LEN; break;
    case T_TAKE_CTRL: lo = TAKE_CTRL_LEN_V1; hi = TAKE_CTRL_LEN; break;
    case T_SIM_BUTTON: lo = hi = SIM_BUTTON_LEN; break;
    case T_TAKE_STATE: lo = TAKE_STATE_LEN_V1; hi = TAKE_STATE_LEN; break;
    case T_HOST_BEAT: lo = hi = 0; break;
    case T_OLED_TEXT: lo = hi = OLED_TEXT_LEN; break;
    case T_RGB: lo = hi = RGB_LEN; break;
    case T_BOARD_QUERY: lo = hi = 0; break;
    case T_GESTURE: lo = hi = GESTURE_LEN; break;
    case T_BOARD_STATE: lo = BOARD_STATE_FIXED; hi = BOARD_STATE_MAX; break;
    case T_SPK_CTRL: lo = hi = SPK_CTRL_LEN; break;
    case T_SPK_DATA: lo = 2; hi = SPK_DATA_MAX; break;
    case T_SPK_STATE: lo = hi = SPK_STATE_LEN; break;
    default: return false;
  }
  if (min_len) *min_len = lo;
  if (max_len) *max_len = hi;
  return true;
}

uint8_t checksum(uint8_t type, uint8_t seq, uint16_t len, const uint8_t* payload) {
  uint32_t s = (uint32_t)type + seq + (len & 0xFF) + (len >> 8);
  for (uint16_t i = 0; i < len; ++i) s += payload[i];
  return (uint8_t)s;
}

void pack_audio_stats(const AudioStats& s, uint8_t* out) {
  out[0] = s.mode;
  out[1] = s.flags;
  out[2] = s.spk_level;
  out[3] = s.spk_state;
  put_u32(out + 4, s.mic_sent);
  put_u32(out + 8, s.mic_dropped);
  put_u32(out + 12, s.spk_rx);
  put_u32(out + 16, s.spk_played);
  put_u32(out + 20, s.spk_silent);
  put_u32(out + 24, s.spk_underruns);
  put_u32(out + 28, s.spk_dropped);
  put_u32(out + 32, s.spk_seq_gaps);
  put_u32(out + 36, s.spk_crc);
  put_u16(out + 40, s.spk_peak);
  put_u16(out + 42, 0);
  put_u32(out + 44, s.dev_us);
}

bool parse_audio_stats(const uint8_t* p, uint16_t len, AudioStats* s) {
  if (len != AUDIO_STATS_LEN || !s) return false;
  s->mode = p[0];
  s->flags = p[1];
  s->spk_level = p[2];
  s->spk_state = p[3];
  s->mic_sent = get_u32(p + 4);
  s->mic_dropped = get_u32(p + 8);
  s->spk_rx = get_u32(p + 12);
  s->spk_played = get_u32(p + 16);
  s->spk_silent = get_u32(p + 20);
  s->spk_underruns = get_u32(p + 24);
  s->spk_dropped = get_u32(p + 28);
  s->spk_seq_gaps = get_u32(p + 32);
  s->spk_crc = get_u32(p + 36);
  s->spk_peak = get_u16(p + 40);
  s->dev_us = get_u32(p + 44);
  return true;
}

void pack_live_ctrl(const LiveCtrl& c, uint8_t* out) {
  out[0] = c.flags;
  out[1] = c.volume;
  out[2] = c.bpm;
  out[3] = c.guard;
}

bool parse_live_ctrl(const uint8_t* p, uint16_t len, LiveCtrl* c) {
  if (len != LIVE_CTRL_LEN || !c) return false;
  c->flags = p[0];
  c->volume = p[1];
  c->bpm = p[2];
  c->guard = p[3];
  return true;
}

void pack_live_note(const LiveNote& n, uint8_t* out) {
  out[0] = n.kind;
  out[1] = n.midi;
  out[2] = n.vel;
  out[3] = n.flags;
  put_u32(out + 4, n.t_ms);
}

bool parse_live_note(const uint8_t* p, uint16_t len, LiveNote* n) {
  if (len != LIVE_NOTE_LEN || !n) return false;
  n->kind = p[0];
  n->midi = p[1];
  n->vel = p[2];
  n->flags = p[3];
  n->t_ms = get_u32(p + 4);
  return true;
}

void pack_live_state(const LiveState& s, uint8_t* out) {
  out[0] = s.flags;
  out[1] = s.volume;
  out[2] = (uint8_t)s.heard;
  out[3] = (uint8_t)s.sung;
  memcpy(out + 4, &s.freq, 4);  // IEEE-754 little-endian on both ends
  out[8] = s.conf;
  out[9] = (uint8_t)s.level;
  out[10] = (uint8_t)s.cents;
  out[11] = 0;
  put_u32(out + 12, s.hops);
  put_u16(out + 16, s.heard_n);
  put_u16(out + 18, s.sung_n);
  put_u32(out + 20, s.spk_blocks);
}

bool parse_live_state(const uint8_t* p, uint16_t len, LiveState* s) {
  if (len != LIVE_STATE_LEN || !s) return false;
  s->flags = p[0];
  s->volume = p[1];
  s->heard = (int8_t)p[2];
  s->sung = (int8_t)p[3];
  memcpy(&s->freq, p + 4, 4);
  s->conf = p[8];
  s->level = (int8_t)p[9];
  s->cents = (int8_t)p[10];
  s->hops = get_u32(p + 12);
  s->heard_n = get_u16(p + 16);
  s->sung_n = get_u16(p + 18);
  s->spk_blocks = get_u32(p + 20);
  return true;
}

void pack_take_ctrl(const TakeCtrl& c, uint8_t* out) {
  out[0] = c.cmd;
  out[1] = c.flags;
  out[2] = c.volume;
  out[3] = c.bpm;
  out[4] = (uint8_t)c.transpose;
  out[5] = c.tempo;
}

bool parse_take_ctrl(const uint8_t* p, uint16_t len, TakeCtrl* c) {
  if ((len != TAKE_CTRL_LEN && len != TAKE_CTRL_LEN_V1) || !c) return false;
  c->cmd = p[0];
  c->flags = p[1];
  c->volume = p[2];
  c->bpm = p[3];
  c->transpose = len == TAKE_CTRL_LEN ? (int8_t)p[4] : 0;  // the old 4-byte payload: as recorded
  c->tempo = len == TAKE_CTRL_LEN ? p[5] : 100;
  return true;
}

void pack_take_state(const TakeState& s, uint8_t* out) {
  out[0] = s.state;
  out[1] = s.result;
  out[2] = s.flags;
  out[3] = s.volume;
  put_u16(out + 4, s.notes);
  put_u16(out + 6, s.raw_notes);
  put_u32(out + 8, s.pos_ms);
  put_u32(out + 12, s.dur_ms);
  out[16] = (uint8_t)s.transpose;
  out[17] = s.tempo;
}

bool parse_take_state(const uint8_t* p, uint16_t len, TakeState* s) {
  if ((len != TAKE_STATE_LEN && len != TAKE_STATE_LEN_V1) || !s) return false;
  s->state = p[0];
  s->result = p[1];
  s->flags = p[2];
  s->volume = p[3];
  s->notes = get_u16(p + 4);
  s->raw_notes = get_u16(p + 6);
  s->pos_ms = get_u32(p + 8);
  s->dur_ms = get_u32(p + 12);
  s->transpose = len == TAKE_STATE_LEN ? (int8_t)p[16] : 0;  // a firmware before 0.5.0: as recorded
  s->tempo = len == TAKE_STATE_LEN ? p[17] : 100;
  return true;
}

void pack_spk_state(const SpkState& s, uint8_t* out) {
  out[0] = s.flags;
  out[1] = s.gain;
  put_u16(out + 2, s.level_ms);
  put_u32(out + 4, s.level);
  put_u32(out + 8, s.rx_samples);
  put_u32(out + 12, s.played);
  put_u32(out + 16, s.underruns);
  put_u32(out + 20, s.overflow);
  put_u32(out + 24, s.crc);
  put_u16(out + 28, s.peak);
  put_u16(out + 30, s.ring_ms);
  put_u32(out + 32, s.fs);
  put_u32(out + 36, s.rx_frames);
  put_u16(out + 40, s.seq_gaps);
  put_u16(out + 42, s.refused);
  put_u16(out + 44, s.rx_pending);
  put_u16(out + 46, s.out_short);
  put_u32(out + 48, s.dev_ms);
}

bool parse_spk_state(const uint8_t* p, uint16_t len, SpkState* s) {
  if (len != SPK_STATE_LEN || !s) return false;
  s->flags = p[0];
  s->gain = p[1];
  s->level_ms = get_u16(p + 2);
  s->level = get_u32(p + 4);
  s->rx_samples = get_u32(p + 8);
  s->played = get_u32(p + 12);
  s->underruns = get_u32(p + 16);
  s->overflow = get_u32(p + 20);
  s->crc = get_u32(p + 24);
  s->peak = get_u16(p + 28);
  s->ring_ms = get_u16(p + 30);
  s->fs = get_u32(p + 32);
  s->rx_frames = get_u32(p + 36);
  s->seq_gaps = get_u16(p + 40);
  s->refused = get_u16(p + 42);
  s->rx_pending = get_u16(p + 44);
  s->out_short = get_u16(p + 46);
  s->dev_ms = get_u32(p + 48);
  return true;
}

void pack_oled_text(const OledText& t, uint8_t* out) {
  out[0] = t.flags;
  put_u16(out + 1, t.ttl_ds);
  for (int i = 0; i < OLED_LINES; ++i) {
    uint8_t* l = out + 3 + i * OLED_LINE_CHARS;
    memset(l, 0, OLED_LINE_CHARS);
    for (int k = 0; k < OLED_LINE_CHARS && t.line[i][k]; ++k) l[k] = (uint8_t)t.line[i][k];
  }
}

bool parse_oled_text(const uint8_t* p, uint16_t len, OledText* t) {
  if (len != OLED_TEXT_LEN || !t) return false;
  t->flags = p[0];
  t->ttl_ds = get_u16(p + 1);
  for (int i = 0; i < OLED_LINES; ++i) {
    const uint8_t* l = p + 3 + i * OLED_LINE_CHARS;
    int k = 0;
    for (; k < OLED_LINE_CHARS && l[k]; ++k) t->line[i][k] = (l[k] >= 0x20 && l[k] <= 0x7E) ? (char)l[k] : '?';
    t->line[i][k] = 0;
  }
  return true;
}

void pack_rgb(const RgbCmd& c, uint8_t* out) {
  out[0] = c.r;
  out[1] = c.g;
  out[2] = c.b;
  out[3] = c.mode;
  put_u16(out + 4, c.ttl_ds);
}

bool parse_rgb(const uint8_t* p, uint16_t len, RgbCmd* c) {
  if (len != RGB_LEN || !c) return false;
  c->r = p[0];
  c->g = p[1];
  c->b = p[2];
  c->mode = p[3];
  c->ttl_ds = get_u16(p + 4);
  return true;
}

void pack_gesture(const GestureMsg& g, uint8_t* out) {
  out[0] = g.gesture;
  out[1] = g.flags;
  out[2] = g.clicks;
  out[3] = g.take_state;
  put_u32(out + 4, g.t_ms);
}

bool parse_gesture(const uint8_t* p, uint16_t len, GestureMsg* g) {
  if (len != GESTURE_LEN || !g) return false;
  g->gesture = p[0];
  g->flags = p[1];
  g->clicks = p[2];
  g->take_state = p[3];
  g->t_ms = get_u32(p + 4);
  return true;
}

size_t pack_board_state(const BoardState& s, uint8_t* out) {
  out[0] = s.flags;
  out[1] = s.own_mode;
  out[2] = s.take_state;
  out[3] = s.rgb_src;
  out[4] = s.rgb_mode;
  memcpy(out + 5, s.target, 3);
  memcpy(out + 8, s.shown, 3);
  out[11] = s.last_gesture;
  put_u32(out + 12, s.screen_crc);
  put_u32(out + 16, s.drawn_crc);
  put_u32(out + 20, s.drawn_count);
  put_u32(out + 24, s.screen_ttl_ms);
  put_u32(out + 28, s.rgb_ttl_ms);
  put_u32(out + 32, s.beat_age_ms);
  put_u16(out + 36, s.gestures);
  out[38] = s.n_lines;
  out[39] = 0;
  put_u32(out + 40, s.uptime_ms);
  const uint16_t n = s.text_len > BOARD_STATE_TEXT_MAX ? BOARD_STATE_TEXT_MAX : s.text_len;
  memcpy(out + BOARD_STATE_FIXED, s.text, n);
  return BOARD_STATE_FIXED + n;
}

bool parse_board_state(const uint8_t* p, uint16_t len, BoardState* s) {
  if (len < BOARD_STATE_FIXED || len > BOARD_STATE_MAX || !s) return false;
  s->flags = p[0];
  s->own_mode = p[1];
  s->take_state = p[2];
  s->rgb_src = p[3];
  s->rgb_mode = p[4];
  memcpy(s->target, p + 5, 3);
  memcpy(s->shown, p + 8, 3);
  s->last_gesture = p[11];
  s->screen_crc = get_u32(p + 12);
  s->drawn_crc = get_u32(p + 16);
  s->drawn_count = get_u32(p + 20);
  s->screen_ttl_ms = get_u32(p + 24);
  s->rgb_ttl_ms = get_u32(p + 28);
  s->beat_age_ms = get_u32(p + 32);
  s->gestures = get_u16(p + 36);
  s->n_lines = p[38];
  s->uptime_ms = get_u32(p + 40);
  s->text_len = (uint16_t)(len - BOARD_STATE_FIXED);
  memcpy(s->text, p + BOARD_STATE_FIXED, s->text_len);
  s->text[s->text_len] = 0;
  return true;
}

size_t encode(uint8_t type, uint8_t seq, const uint8_t* payload, uint16_t len, uint8_t* out) {
  out[0] = SYNC0;
  out[1] = SYNC1;
  out[2] = type;
  out[3] = seq;
  put_u16(out + 4, len);
  if (len) memcpy(out + HEADER_LEN, payload, len);
  out[HEADER_LEN + len] = checksum(type, seq, len, payload);
  return HEADER_LEN + len + 1;
}

Parser::Parser() : n_(0) { memset(&st_, 0, sizeof(st_)); }

void Parser::reset() { n_ = 0; }

void Parser::feed(const uint8_t* data, size_t n, FrameCallback cb, void* ctx) {
  while (n) {
    size_t room = sizeof(buf_) - n_;
    size_t k = n < room ? n : room;
    memcpy(buf_ + n_, data, k);
    n_ += k;
    data += k;
    n -= k;
    process(cb, ctx);
  }
}

void Parser::drop_stale(FrameCallback cb, void* ctx) {
  if (!n_) return;
  memmove(buf_, buf_ + 1, n_ - 1);
  --n_;
  ++st_.bytes_skipped;
  ++st_.stale_drops;
  process(cb, ctx);
}

// Consume as many complete frames as possible from buf_[0..n_).
void Parser::process(FrameCallback cb, void* ctx) {
  size_t pos = 0;
  for (;;) {
    // 1) hunt for sync
    while (pos < n_ && !(buf_[pos] == SYNC0 && (pos + 1 >= n_ || buf_[pos + 1] == SYNC1))) {
      ++pos;
      ++st_.bytes_skipped;
    }
    if (pos + HEADER_LEN > n_) break;  // need more bytes (possibly a lone trailing A5)
    const uint8_t type = buf_[pos + 2];
    const uint16_t len = get_u16(buf_ + pos + 4);
    uint16_t lo = 0, hi = 0;
    const bool header_ok = len_range(type, &lo, &hi) && len >= lo && len <= hi;
    if (!header_ok) {
      ++st_.bad_header;
      ++pos;  // drop one byte and rescan
      ++st_.bytes_skipped;
      continue;
    }
    const size_t flen = HEADER_LEN + len + 1;
    if (pos + flen > n_) break;  // wait for the rest
    const uint8_t* p = buf_ + pos;
    if (checksum(type, p[3], len, p + HEADER_LEN) != p[HEADER_LEN + len]) {
      ++st_.bad_checksum;
      ++pos;
      ++st_.bytes_skipped;
      continue;
    }
    ++st_.frames_ok;
    Frame f;
    f.type = type;
    f.seq = p[3];
    f.len = len;
    f.payload = p + HEADER_LEN;
    if (cb) cb(f, ctx);
    pos += flen;
  }
  if (pos) {
    memmove(buf_, buf_ + pos, n_ - pos);
    n_ -= pos;
  }
}

}  // namespace duet
