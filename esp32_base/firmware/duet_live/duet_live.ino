// =====================================================================================
// Duet live: the whole duet on the board. She sings into the microphone, the board finds her notes, the
// harmony plug-in picks Duet's note, and the board sings it on its speaker. Every note goes to the Mac.
// Board: ESP32-S3 N16R8 dev board (16 MB flash, 8 MB octal PSRAM), native USB port (USB-Serial/JTAG).
// Wiring: the team's (Christine / Xinrui), see the pin constants below. Nothing else is touched (0.6.0: plus the
// OLED's I2C on GPIO 8 / 9, see STATUS SCREEN).
//
//   I2S MEMS mic --I2S RX 16 kHz--> [mic task] --hop of 256--> LiveChain (DuetCore duet_live.h):
//      (or the built-in fake melody,                  PitchTracker (the team's YIN + note decision)
//       one hop per 16 ms on the tick clock)          -> HEARD_ON / HEARD_OFF
//                                                     -> the plug-in chosen by CONFIG (Engine::plugin_step)
//                                                     -> SUNG_ON / SUNG_OFF -> synth commands
//   synth commands --lock-free ring--> [spk task] Synth (the team's wavetable) --I2S TX 22050 Hz--> amplifier
//   LIVE_NOTE / LIVE_STATE / MIC_HOP and every Engine reply --message buffer--> [USB TX task] --USB--> Mac
//   Mac --USB--> [USB RX task] --> Engine: PING, HELLO, CONFIG, NOTE_IN answered as in sketch 1;
//                                  LIVE_CTRL, SYNTH_NOTE --> LiveChain; LED --> the RGB LED
//
// Tasks and cores:
//   core 0: spk task (prio 19, paced by its blocking I2S write), mic task (prio 18, paced by its blocking I2S
//           read, or by vTaskDelayUntil for the fake melody). Both I2S drivers are started inside these tasks,
//           so their interrupts land on core 0 and each I2S object is used by one task only.
//   core 1: USB RX task (prio 12), USB TX task (prio 11, the only task that writes to Serial, whole frames
//           only), Arduino loop (LED, button, every 10 ms), and (0.6.0, only if a screen answered at boot) the
//           screen task (prio 1, every 120 ms).
// One lock (g_lock, a FreeRTOS mutex) serialises every call into the Engine and the LiveChain: the USB RX task
// holds it around Engine::feed / idle (CONFIG swaps the plug-in, LIVE_CTRL changes the chain), the mic task
// around each hop (the plug-in call, the frames it sends), the audio tasks around their error LOG. Nothing
// waits for anything else while holding it. The synth commands cross from the lock holder to the speaker task
// through LiveVoice::q, a single-producer single-consumer ring (single producer because of the lock).
//
// NO AUDIO PIN IS DRIVEN AT BOOT (0.6.0: the only pins touched at boot are the OLED's I2C, GPIO 8 / 9, for the
// screen probe; see STATUS SCREEN). No I2S driver is installed and no audio pin is configured until the host asks with
// LIVE_CTRL: the microphone I2S starts only when LISTEN is on with the real microphone selected (LC_FAKE clear)
// and stops when that ends; the speaker I2S starts only when SING is on and stops (after the team's short fade)
// when SING goes off. With LC_FAKE the chain runs on a melody generated on the board (DuetCore duet_fake16.h;
// host/duet_host/fake_audio.py makes the same samples), so a bare board with nothing wired runs the whole loop.
// The answer to LIVE_CTRL shows the gates at once; the I2S drivers come up a moment later in their tasks
// (LS_MIC_UP / LS_SPK_UP). The host sends the same LIVE_CTRL again to see them (link.live_ctrl does that).
// If an I2S begin fails: LS_ERROR is set, a LOG frame says which one, the link keeps running; the next request
// (the gate off and on again) retries.
//
// TAKE MODE (0.4.0): record a take, then hear it back with harmony. The board's button (GPIO21 to GND, INPUT_PULLUP,
// the team's wiring; configured at boot as an input, it drives nothing) or TAKE_CTRL from the Mac: (until 0.6.1; 0.7.0
// changed the gestures on purpose, see THE BOARD JOINS IN below) long press
// (>= 800 ms) starts recording with the real microphone (speaker off); a short press stops, cleans the take, runs
// the plug-in and plays her melody with Duet's harmony (microphone off, speaker I2S on only for the playback);
// any press during playback stops it; a double click when idle plays the last take again. A take and LIVE_CTRL
// listening / singing never run together (see duet_live.h). The logic is DuetCore's LiveChain; this file samples
// the button every 10 ms in loop() and lets the speaker task render the playback (LiveChain::play_block).
// 0.5.0: TAKE_CTRL START / PLAY may carry the playback settings transpose (-12..+12 semitones) and tempo (50..200 %);
// they apply only when a take is played, to melody and harmony, and stay in force for the button's replays (boot:
// 0 and 100). INFO take=2 says so. The logic is all in LiveChain's playback path; nothing in this file changed.
//
// STATUS SCREEN (0.6.0): the team's 128 x 64 SSD1306 OLED on I2C (SDA GPIO 8, SCL GPIO 9, as in the teammate's
// sketch; that sketch's own comment says the SDA pin still has to be checked on the board). At boot Wire starts on
// 8 / 9 at 400 kHz and addresses 0x3C and 0x3D are probed (an empty write, which core 3.3.12's I2C layer turns into
// i2c_master_probe: does anything ACK?). This is the one thing
// driven at boot: a few I2C clocks on GPIO 8 / 9 (open-drain), nothing on any other pin.
//   * Nothing answers: Wire.end() (the I2C driver on GPIO 8 / 9 is deleted again), no display call at all, no screen task; everything
//     else runs exactly as in 0.5.0. INFO says oled=0.
//   * One answers: the library's begin() at that address (it never checks for an ACK itself: it only fails when
//     its 1 KB frame buffer cannot be allocated, so the probe is the presence test), then the screen task. INFO
//     says oled=1;oled_addr=<address in decimal> (60 = 0x3C).
// The screen task (core 1, prio 1, below USB RX / TX; same as loop) every 120 ms: takes g_lock only to copy a
// ScreenState (DuetCore duet_screen.h: field copies), lets go, builds the ScreenDraw (a few text lines and the
// recording dot) and draws it over I2C (about 25 ms for the 1 KB frame at 400 kHz) only when it differs from the
// last one drawn. No I2C call is ever made inside loop() or while holding g_lock; Wire is used by this task only.
// What it shows: duet_screen.h. Libraries: Adafruit SSD1306 2.5.17, Adafruit GFX 1.12.6, Adafruit BusIO 1.17.4.
//
// THE BOARD JOINS IN (0.7.0, VERIFY_CONTRACT.md; stage 1 = 0.7.0-s1: no audio change). The button is debounced and
// turned into gestures (single / double / triple / long / many) by DuetCore (duet_gesture.h); LiveChain::button
// acts on them (duet_live.h) and sends each one to the Mac as a GESTURE frame. A Mac is "present" while HOST_BEAT
// frames arrive (one within 3 s). Without a Mac: single records then plays back with harmony (as 0.6.1's long press
// then short press), double replays, triple says "M3 needs Mac", long shows the quiet CAT screen. With a Mac,
// double / triple / long are only reported. The Mac may put 4 lines of text on the screen (OLED_TEXT) and a colour
// on the RGB LED (RGB), each with a time-to-live; BOARD_STATE answers with what is on the screen now (its text and
// CRC-32, and the CRC of the frame the screen task last drew) and the colour last written to the LED. The LED's
// colour is decided by LiveChain::led_update (portable, so the simulator reports the same) under g_lock; the
// rgbLedWrite happens after the lock is let go. The microphone and speaker tasks are unchanged from 0.6.1.
//
// Nothing here prints text on Serial: the port carries binary frames only (text goes in LOG frames).
//
// Credits: the pitch tracker is by Christine (GitHub cchristinem: quantization_code_3, branch Christine of
// github.com/oldkingzz/music, commit bde720a); the synth is by Xinrui Gao (GitHub XinruiGao: quantization_code_4,
// branch SIgrid, commit ff33e2d). Both are lifted into DuetCore unchanged in their constants and arithmetic
// (duet_pitch.h, duet_synth.h list the mechanical changes); the I2S settings below are theirs.
//
// Build (no upload):   sh tools/build_firmware.sh duet_live
// Upload (only after the owner says so):  sh tools/upload_firmware.sh duet_live --yes-upload
// Check (simulator):   .venv/bin/python host/checks/check_live.py --target sim-live
// Board options used:  esp32:esp32:esp32s3  FlashSize=16M  PSRAM=opi  CDCOnBoot=cdc  USBMode=hwcdc
//                      PartitionScheme=app3M_fat9M_16MB
// =====================================================================================
#include <Arduino.h>
#include <ESP_I2S.h>

#include <DuetCore.h>

// The only Adafruit / Wire includes of the project (the status screen, 0.6.0).
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Wire.h>

#include <atomic>

#include "freertos/message_buffer.h"

#if !ARDUINO_USB_CDC_ON_BOOT
#error "Duet needs Serial on the native USB port: set USB CDC On Boot = Enabled (CDCOnBoot=cdc)"
#endif
#if !ARDUINO_USB_MODE
#error "Duet uses the USB-Serial/JTAG controller: set USB Mode = Hardware CDC and JTAG (USBMode=hwcdc)"
#endif
#if ((configTICK_RATE_HZ * 16) % 1000) != 0
#error "the fake microphone needs 16 ms (one hop) to be a whole number of FreeRTOS ticks"
#endif

#define FW_NAME "duet_live"
#define FW_VERSION DUET_LIVE_VERSION  // "0.7.0-s1" (duet_live.h; the simulator reports the same)

// ------------------------------------------------------------------ the team's wiring (the only pins used)
// Microphone: I2S MEMS, L/R tied to GND = left slot. Pins of the team PCB (Akshaya's KiCad schematic, verified on
// the board 2026-12-04: SCK 13, WS 12, SD 11). The earlier hand-wired board had SCK 11 and SD 13.
static const int MIC_PIN_BCLK = 13;  // BCLK / SCK
static const int MIC_PIN_WS = 12;    // WS
static const int MIC_PIN_SD = 11;    // SD, data into the ESP32
// Speaker amplifier: I2S (MAX98357A or similar).
static const int SPK_PIN_BCLK = 4;   // BCLK
static const int SPK_PIN_LRC = 5;    // LRC / WS
static const int SPK_PIN_DIN = 6;    // DIN, data out of the ESP32
static const uint32_t MIC_RATE = 16000;  // the pitch tracker's SAMPLE_RATE
static const uint32_t SPK_RATE = 22050;  // the synth's PLAY_RATE
// The Arduino I2S library fixes the transmit buffer at 6 x 240 = 1440 frames and offers no setter. At 22050 Hz that
// is 65 ms of delay behind every note (measured 85..97 ms from SUNG_ON to the tone in the microphone). The buffer is
// counted in frames, so the I2S runs SPK_OS times faster and every frame is written SPK_OS times: 1440 frames at
// 88200 Hz are 16 ms. The synth, the take and the Mac's stream still produce 22050 Hz and notice nothing.
static const int SPK_OS = 4;
// Button: to GND, pressed = LOW. GPIO 1 on the team PCB (verified 2026-12-04); the hand-wired board used GPIO 21.
static const int BUTTON_PIN = 1;

// Status screen (0.6.0): the teammate's I2C pins and size; the addresses an SSD1306 module can have.
static const int OLED_PIN_SDA = 8;
static const int OLED_PIN_SCL = 9;
static const uint32_t OLED_I2C_HZ = 400000;  // the teammate's Wire.setClock(400000)
static const uint8_t OLED_ADDRS[] = {0x3C, 0x3D};

// On-board RGB LED, as in sketch 1. GPIO48 on the generic ESP32-S3 dev module; -1 = no LED.
#ifndef DUET_RGB_GPIO
#define DUET_RGB_GPIO 48
#endif

using namespace duet;

static_assert(MIC_RATE == PT_SAMPLE_RATE, "the microphone runs at the tracker's rate");
static_assert(SPK_RATE == SY_PLAY_RATE, "the speaker runs at the synth's rate");
static_assert(LIVE_HOP_MS == 16, "the #error guard above assumes a 16 ms hop");

// ------------------------------------------------------------------ sizes, priorities
// 0.7.0 stage 2: 16 KB (was 4096). The HWCDC driver's receive ISR DROPS bytes that do not fit (core 3.3.12,
// HWCDC.cpp: no flow control), and the Mac writes up to 100 ms of stream (about 4.6 KB with framing) per call.
#define USB_RX_BUF_BYTES 16384
#define USB_TX_BUF_BYTES 8192
#define TX_MB_BYTES 16384  // frames waiting for the USB TX task (about 0.4 s of MIC_HOP + events)
#define TX_FRAME_MAX (HEADER_LEN + MAX_DEVICE_PAYLOAD + 1)  // 519 bytes (MIC_HOP)
#define TX_ROOM_WAIT_MS 10  // the TX task waits this long for room in the USB buffer before it drops a frame
#define AUDIO_CORE 0
#define USB_CORE 1
#define PRIO_SPK 19
#define PRIO_MIC 18
#define PRIO_USB_RX 12
#define PRIO_USB_TX 11
#define PRIO_SCREEN 1   // below USB RX / TX; the same as the Arduino loop task
#define TASK_STACK_MIC 8192
#define TASK_STACK_SPK 8192  // I2SClass::begin / end run here (the team gives that task 8192)
#define TASK_STACK_RX 8192
#define TASK_STACK_TX 4096
#define TASK_STACK_SCREEN 6144  // GFX text drawing + Wire / the I2C driver; the ScreenDraw copies live in statics
#define SCREEN_PERIOD_MS 120

// ------------------------------------------------------------------ shared state
static Engine g_engine;    // under g_lock
static LiveChain g_chain;  // under g_lock (its gate getters are atomic)
static LiveVoice g_voice;  // speaker task; its ring is filled by the g_lock holder
static I2SClass g_mic;     // mic task only
static I2SClass g_spk;     // spk task only
static SemaphoreHandle_t g_lock;
static MessageBufferHandle_t g_tx_mb;
static TaskHandle_t g_mic_task = nullptr, g_spk_task = nullptr;

static std::atomic<bool> g_mic_up{false}, g_spk_up{false};    // I2S running (written by its own task)
static std::atomic<bool> g_mic_err{false}, g_spk_err{false};  // the last begin failed (cleared when the gate goes off)
static std::atomic<uint32_t> g_tx_dropped{0};   // frames not sent: message buffer full or USB buffer full
static std::atomic<uint32_t> g_mic_short{0};    // microphone reads that came back short (I2S error / timeout)
static std::atomic<uint32_t> g_spk_short{0};    // speaker writes that came back short
static std::atomic<uint32_t> g_last_rx_ms{0};
static std::atomic<bool> g_host_seen{false};
// Status screen: constructing it touches no hardware (fields only; begin() allocates). clkAfter = 400 kHz too, so
// the library does not drop the bus to 100 kHz after every transfer.
static Adafruit_SSD1306 g_oled(128, 64, &Wire, -1, OLED_I2C_HZ, OLED_I2C_HZ);
static int g_oled_addr = 0;  // the address that answered at boot, 0 = none; written in setup() before any task

static inline void lock() { xSemaphoreTake(g_lock, portMAX_DELAY); }
static inline void unlock() { xSemaphoreGive(g_lock); }

// The engine's writer (every frame the device sends goes through it, always under g_lock): one whole frame
// into the message buffer, or nothing. Never waits.
static void engine_write(const uint8_t* data, size_t n, void*) {
  if (xMessageBufferSend(g_tx_mb, data, n, 0) != n) g_tx_dropped++;
}

static uint32_t now_us() { return (uint32_t)micros(); }

// INFO: the engine puts fw, ver, proto, plugins first; live_info appends whole fields in order of need
// (flash, psram, the live keys, then sketch 1's chip facts) and leaves out what does not fit in 240 bytes.
static size_t chip_info(char* buf, size_t cap, void*) {
  LiveInfoFacts f;
  f.chip = ESP.getChipModel();
  f.rev = (unsigned)ESP.getChipRevision();
  f.cpu_mhz = (unsigned)getCpuFrequencyMhz();
  f.flash = (uint32_t)ESP.getFlashChipSize();
  f.psram = (uint32_t)ESP.getPsramSize();
  f.psram_free = (uint32_t)ESP.getFreePsram();
  f.heap_free = (uint32_t)ESP.getFreeHeap();
  f.rgb_gpio = DUET_RGB_GPIO;
  f.tx_dropped = g_tx_dropped.load();
  f.uptime_ms = (uint32_t)millis();
  f.mic_rate = MIC_RATE;
  f.spk_rate = SPK_RATE;
  f.mic_pins[0] = MIC_PIN_BCLK;
  f.mic_pins[1] = MIC_PIN_WS;
  f.mic_pins[2] = MIC_PIN_SD;
  f.spk_pins[0] = SPK_PIN_BCLK;
  f.spk_pins[1] = SPK_PIN_LRC;
  f.spk_pins[2] = SPK_PIN_DIN;
  f.oled_addr = g_oled_addr;
  f.cap = DUET_LIVE_CAP;
  f.spk_fs = STREAM_FS;  // stage 2: the speaker stream plays at the synth's I2S rate
  return live_info(buf, cap, f);
}

// Hardware facts for LIVE_STATE.
static void live_hw(LiveHw* hw, void*) {
  hw->mic_up = g_mic_up.load();
  hw->spk_up = g_spk_up.load();
  hw->error = g_mic_err.load() || g_spk_err.load();
  const int pend = Serial.available();  // the stream bytes not yet in the ring (SPK_STATE rx_pending)
  hw->rx_pending = (uint16_t)(pend < 0 ? 0 : pend > 65535 ? 65535 : pend);
  const uint32_t sh = g_spk_short.load();
  hw->spk_short = (uint16_t)(sh > 65535 ? 65535 : sh);
}

// A LOG frame from an audio task (not holding the lock).
static void log_text(const char* text) {
  lock();
  g_engine.log(text);
  unlock();
}

// Frames the engine does not answer itself. Runs in the USB RX task, under g_lock.
static void on_other_frame(const Frame& f, void*) {
  if (g_chain.on_frame(f)) {  // LIVE_CTRL, SYNTH_NOTE, TAKE_CTRL; 0.7.0 also LED, HOST_BEAT, OLED_TEXT, RGB, BOARD_QUERY
    if (g_mic_task) xTaskNotifyGive(g_mic_task);  // react to the new gates now, not at the next timeout
    if (g_spk_task) xTaskNotifyGive(g_spk_task);
    return;
  }
  // MIC_AUDIO, SPK_AUDIO, SERVO, AUDIO_CTRL, AUDIO_QUERY, SIM_BUTTON: not part of this sketch, ignored.
}

// ------------------------------------------------------------------ core 0: microphone
static bool mic_begin() {
  g_mic.setPins(MIC_PIN_BCLK, MIC_PIN_WS, -1, MIC_PIN_SD);  // PCB: BCLK 13, WS 12, SD 11
  return g_mic.begin(I2S_MODE_STD, MIC_RATE, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT);
}

// Microphone task: the source of the chain. Real microphone: blocking reads of one hop (256 32-bit words), as
// the team's audioTask does. Fake melody: one hop every 16 ms on an absolute tick schedule (vTaskDelayUntil,
// restarted at every restart of the source). Each hop goes through the chain under g_lock.
static void mic_task(void*) {
  static int32_t raw[PT_HOP];
  bool fake_running = false;
  uint32_t epoch_seen = 0;
  TickType_t wake = 0;
  for (;;) {
    const bool want_mic = g_chain.want_mic();
    // the real microphone's I2S follows its gate
    if (want_mic && !g_mic_up.load() && !g_mic_err.load()) {
      if (mic_begin()) {
        g_mic_up.store(true);
      } else {
        g_mic.end();
        g_mic_err.store(true);
        log_text("duet_live: microphone I2S begin failed (BCLK 13, WS 12, SD 11, 16 kHz, 32-bit, left slot)");
        lock();
        g_chain.take_mic_failed();  // a take that was recording ends with TR_MIC_FAILED
        unlock();
      }
    } else if (!want_mic && g_mic_up.load()) {
      g_mic.end();
      g_mic_up.store(false);
    }
    if (!want_mic) g_mic_err.store(false);

    if (want_mic && g_mic_up.load()) {
      fake_running = false;
      const size_t got = g_mic.readBytes((char*)raw, sizeof(raw));  // blocks about 16 ms
      if (got < sizeof(raw)) {  // their: continue. Here also a pause, so an I2S error cannot spin the core.
        g_mic_short++;
        vTaskDelay(1);
        continue;
      }
      lock();
      if (g_chain.want_mic()) g_chain.hop_raw(raw);
      unlock();
      continue;
    }
    if (g_chain.source_on() && g_chain.source_fake()) {
      if (!fake_running || g_chain.epoch() != epoch_seen) {
        fake_running = true;
        epoch_seen = g_chain.epoch();
        wake = xTaskGetTickCount();
      }
      vTaskDelayUntil(&wake, pdMS_TO_TICKS(LIVE_HOP_MS));
      lock();
      if (g_chain.source_on() && g_chain.source_fake() && g_chain.epoch() == epoch_seen) g_chain.hop_fake();
      unlock();
      continue;
    }
    fake_running = false;
    ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(20));  // nothing to listen to: wait for LIVE_CTRL
  }
}

// ------------------------------------------------------------------ core 0: speaker
static bool spk_begin() {
  g_spk.setPins(SPK_PIN_BCLK, SPK_PIN_LRC, SPK_PIN_DIN);  // the team's: spk.setPins(4, 5, 6)
  return g_spk.begin(I2S_MODE_STD, SPK_RATE * SPK_OS, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO, I2S_STD_SLOT_BOTH);
}

// their writeBlock: 16-bit stereo, 4 bytes per frame, the whole block or false
static bool write_block(const int16_t* buf, size_t frames) {
  static int16_t os[2 * SY_PLAY_BLOCK * SPK_OS];  // speaker task only
  if (frames > (size_t)SY_PLAY_BLOCK) frames = SY_PLAY_BLOCK;
  for (size_t i = 0, o = 0; i < frames; ++i)
    for (int k = 0; k < SPK_OS; ++k) {
      os[o++] = buf[2 * i];
      os[o++] = buf[2 * i + 1];
    }
  const uint8_t* b = (const uint8_t*)os;
  size_t total = frames * 4 * SPK_OS, off = 0;
  while (off < total) {
    size_t n = g_spk.write(b + off, total - off);
    if (n == 0) return false;
    off += n;
  }
  return true;
}

// Speaker task: while SING is on (or a take plays), renders SY_PLAY_BLOCK frames of the synth and writes them; the
// blocking write paces it at 22050 Hz. Otherwise the speaker I2S is not running and nothing is rendered.
static void spk_task(void*) {
  static int16_t lr[2 * SY_PLAY_BLOCK];
  for (;;) {
    const bool want = g_chain.speaker_wanted();
    const bool up = g_spk_up.load();
    if (want && !up) {
      if (!g_spk_err.load()) {
        if (spk_begin()) {
          g_voice.start();
          memset(lr, 0, sizeof(lr));
          write_block(lr, SY_PLAY_BLOCK);  // their "a little silence first"
          write_block(lr, SY_PLAY_BLOCK);
          g_spk_up.store(true);
        } else {
          g_spk.end();
          g_spk_err.store(true);
          log_text("duet_live: speaker I2S begin failed (BCLK 4, LRC 5, DIN 6, 22050 Hz, 16-bit stereo)");
          lock();
          g_chain.take_speaker_failed();  // a take that was to play ends with TR_SPK_FAILED
          unlock();
        }
      } else {
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(20));
      }
      continue;
    }
    if (want && up) {
      bool have = false;
      if (g_chain.take_state() == TS_PLAYING) {
        lock();
        const bool ok = g_chain.play_block(lr);  // the take: emits its LIVE_NOTEs, so under the lock
        unlock();
        if (!ok) continue;  // it ended meanwhile: the stop path below runs next
        have = true;
      } else if (g_chain.singing()) {
        g_voice.block(lr, g_chain.gain());
        have = true;
      } else if (g_voice.tail_block(lr, g_chain.out_gain())) {  // the synth's stop fade under the stream
        have = true;
      }
      // 0.7.0 stage 2: the Mac's stream, added after the synth at its own gain (duet_stream.h; no lock: its ring
      // has its own short spin lock). Muted (nothing taken from the ring) while a take records.
      const bool muted = g_chain.stream_muted();
      if (g_voice.stream.wants_output(muted)) {
        if (!have) memset(lr, 0, sizeof(lr));
        g_voice.stream.mix(lr, SY_PLAY_BLOCK, muted);
        have = true;
      }
      if (!have) {  // nothing to render this pass (a gate just changed): look again shortly, never spin
        vTaskDelay(1);
        continue;
      }
      if (!write_block(lr, SY_PLAY_BLOCK)) {  // an I2S error: count it and pause, so it cannot spin the core
        g_spk_short++;
        vTaskDelay(1);
      }
      continue;
    }
    if (!want && up) {  // their stop: quick fade so stopping does not click, trailing silence, release the port
      g_voice.begin_stop();
      while (g_voice.stop_block(lr, g_chain.out_gain())) write_block(lr, SY_PLAY_BLOCK);
      memset(lr, 0, sizeof(lr));
      write_block(lr, SY_PLAY_BLOCK);
      write_block(lr, SY_PLAY_BLOCK);
      g_spk.end();
      g_spk_up.store(false);
      continue;
    }
    g_spk_err.store(false);  // SING is off: the next SING retries a failed begin
    g_voice.drop_pending();
    ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(20));
  }
}

// ------------------------------------------------------------------ core 1: USB
// USB RX task: reads the port and feeds the engine under the lock. Sleeps 1 tick when there is nothing to read
// (or it would starve the TX task on the same core).
static void usb_rx_task(void*) {
  static uint8_t buf[512];
  for (;;) {
    int n = Serial.available();
    if (n > 0) {
      if (n > (int)sizeof(buf)) n = sizeof(buf);
      const size_t got = Serial.read(buf, n);
      g_last_rx_ms.store(millis());
      g_host_seen.store(true);
      lock();
      g_engine.feed(buf, got);
      unlock();
    } else {
      lock();
      g_engine.idle();
      unlock();
      vTaskDelay(1);
    }
  }
}

// USB TX task: the only place that writes to Serial. Whole frame or nothing: a partial frame would desynchronise
// the host. Waits up to TX_ROOM_WAIT_MS for room in the USB buffer, then drops the frame (host not reading).
static void usb_tx_task(void*) {
  static uint8_t out[TX_FRAME_MAX];
  for (;;) {
    const size_t n = xMessageBufferReceive(g_tx_mb, out, sizeof(out), pdMS_TO_TICKS(20));
    if (!n) continue;
    int waited = 0;
    while (Serial.availableForWrite() < (int)n && waited < TX_ROOM_WAIT_MS) {
      vTaskDelay(1);
      ++waited;
    }
    if (Serial.availableForWrite() < (int)n || Serial.write(out, n) != n) g_tx_dropped++;
  }
}

// ------------------------------------------------------------------ the RGB LED (Arduino loop task)
static void led_rgb(uint8_t r, uint8_t g, uint8_t b) {
#if DUET_RGB_GPIO >= 0
  static uint32_t last = 0xFFFFFFFF;
  const uint32_t v = ((uint32_t)r << 16) | ((uint32_t)g << 8) | b;
  if (v == last) return;  // rgbLedWrite sends a pulse train; only send it when the colour changes
  last = v;
  rgbLedWrite(DUET_RGB_GPIO, r, g, b);
#else
  (void)r; (void)g; (void)b;
#endif
}

// The colour is LiveChain::led_update's (0.6.1's table plus the Mac's RGB, duet_live.h), decided under the lock;
// the pulse train to the LED goes out after the lock is let go.
static void led_tick() {
  const uint32_t now = millis();
  const bool host_alive = g_host_seen.load() && (now - g_last_rx_ms.load() < 1000);
  const bool err = g_mic_err.load() || g_spk_err.load();
  lock();
  const LedOut o = g_chain.led_update(now, host_alive, err);
  unlock();
  led_rgb(o.r, o.g, o.b);
}

// ------------------------------------------------------------------ core 1: the status screen (0.6.0)
// Boot only, before any task: is a screen there? Returns the address that ACKed, 0 = none (Wire is ended then).
static int oled_probe() {
  if (!Wire.begin(OLED_PIN_SDA, OLED_PIN_SCL, OLED_I2C_HZ)) return 0;
  Wire.setClock(OLED_I2C_HZ);  // the teammate's sequence: Wire.begin(8, 9); Wire.setClock(400000)
  for (uint8_t a : OLED_ADDRS) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) return a;  // 0 = ACK
  }
  Wire.end();
  return 0;
}

static void oled_draw(const ScreenDraw& d) {
  g_oled.clearDisplay();  // also wipes the splash begin() leaves in the buffer
  g_oled.setTextWrap(false);
  g_oled.setTextColor(SSD1306_WHITE);
  if (d.dot) g_oled.fillCircle(d.dot_x, d.dot_y, d.dot_r, SSD1306_WHITE);
  for (int i = 0; i < d.n; ++i) {
    g_oled.setTextSize(d.line[i].size);
    g_oled.setCursor(d.line[i].x, d.line[i].y);
    g_oled.print(d.line[i].text);
  }
  g_oled.display();  // the I2C transfer: no lock held
}

static void screen_task(void*) {
  static ScreenDraw shown, next;  // statics: off the task stack
  bool have = false;
  TickType_t wake = xTaskGetTickCount();
  for (;;) {
    static ScreenState s;  // static like shown / next: 0.7.0 made it ~100 bytes bigger (the Mac's 4 lines)
    lock();
    screen_snapshot(g_chain, &s);  // field copies only
    unlock();
    screen_describe(s, &next);
    if (!have || !screen_equal(next, shown)) {
      oled_draw(next);
      shown = next;
      have = true;
      const uint32_t crc = screen_text_crc(next);  // what was just sent over I2C, for BOARD_STATE drawn_crc
      lock();
      g_chain.screen_drawn(crc);
      unlock();
    }
    vTaskDelayUntil(&wake, pdMS_TO_TICKS(SCREEN_PERIOD_MS));
  }
}

// ------------------------------------------------------------------ Arduino entry points
void setup() {
  esp_log_level_set("*", ESP_LOG_NONE);  // keep the USB stream binary-only
  Serial.setRxBufferSize(USB_RX_BUF_BYTES);
  Serial.setTxBufferSize(USB_TX_BUF_BYTES);
  Serial.setTxTimeoutMs(0);  // never block a task on a host that is not reading
  Serial.begin();
  Serial.setDebugOutput(false);

  g_lock = xSemaphoreCreateMutex();
  g_tx_mb = xMessageBufferCreate(TX_MB_BYTES);
  g_engine.begin(engine_write, now_us, chip_info, nullptr, FW_NAME, FW_VERSION);
  g_engine.set_passthrough(on_other_frame, nullptr);
  g_engine.configure_local(H_THIRD_BELOW, 0, 4);  // boot default: a third below, key of C; the Mac's CONFIG replaces it
  g_chain.begin(&g_engine, &g_voice, live_hw, nullptr);
  pinMode(BUTTON_PIN, INPUT_PULLUP);  // an input with pull-up: drives nothing
  g_chain.button_begin(digitalRead(BUTTON_PIN) == LOW);  // a button held at boot is ignored (theirs too)
  led_rgb(0, 0, 0);

  // The status screen: probe, and begin() only for an address that answered (periphBegin = false: Wire is already
  // up on 8 / 9). No answer, or no RAM for the frame buffer: no display call, no task, INFO oled=0.
  const int oled = oled_probe();
  if (oled && g_oled.begin(SSD1306_SWITCHCAPVCC, (uint8_t)oled, true, false)) {
    g_oled_addr = oled;
  } else if (oled) {
    Wire.end();
  }
  g_chain.set_oled_hw(g_oled_addr != 0);  // before any task: BOARD_STATE says whether a screen draws

  // Order matters: the audio task handles exist before the RX task can notify them. Neither audio task starts
  // an I2S driver until LIVE_CTRL asks for it.
  xTaskCreatePinnedToCore(spk_task, "spk", TASK_STACK_SPK, nullptr, PRIO_SPK, &g_spk_task, AUDIO_CORE);
  xTaskCreatePinnedToCore(mic_task, "mic", TASK_STACK_MIC, nullptr, PRIO_MIC, &g_mic_task, AUDIO_CORE);
  xTaskCreatePinnedToCore(usb_tx_task, "usb_tx", TASK_STACK_TX, nullptr, PRIO_USB_TX, nullptr, USB_CORE);
  xTaskCreatePinnedToCore(usb_rx_task, "usb_rx", TASK_STACK_RX, nullptr, PRIO_USB_RX, nullptr, USB_CORE);
  if (g_oled_addr)
    xTaskCreatePinnedToCore(screen_task, "screen", TASK_STACK_SCREEN, nullptr, PRIO_SCREEN, nullptr, USB_CORE);
}

// The button, every 10 ms (their uiTask period): debounce and gestures in LiveChain::button (0.7.0), which is also
// the chain's clock for the Mac's presence and time-to-live. A gesture that changes the take wakes the audio tasks.
static void button_tick() {
  const bool pressed = digitalRead(BUTTON_PIN) == LOW;
  lock();
  const uint8_t before = g_chain.take_state();
  g_chain.button((uint32_t)millis(), pressed);
  const bool changed = g_chain.take_state() != before;
  unlock();
  if (changed) {
    if (g_mic_task) xTaskNotifyGive(g_mic_task);
    if (g_spk_task) xTaskNotifyGive(g_spk_task);
  }
}

void loop() {
  button_tick();
  led_tick();
  vTaskDelay(pdMS_TO_TICKS(10));
}
