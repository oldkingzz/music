# Duet: set it up on your own computer

This is the version shown at the final demo on 2026-12-07 (firmware `duet_live` 0.7.1, the team PCB).
It works on macOS and Windows with the same commands. Read "What was tested" at the end before you rely on it.

You do not need everything. Pick the level you want:

| Level | What you get | What you need |
|---|---|---|
| 1. Power only | Press once, sing, press again: the board plays your tune back with harmony on its own synth | The board and any USB power |
| 2. Board + panel | The same, plus the page that shows what the board hears, the volumes, and your earlier songs | Level 1 + Python on your computer (parts 1 to 3) |
| 3. Cloud features | Your real voice with a harmony voice and piano; your voice singing another song | Level 2 + a Google account with Colab (part 4) |

The boards from the demo already have the firmware. You only need part 5 (flashing) for a new board.

---

## Part 1. Install Python and get the code

**1.1 Python 3.11, 3.12 or 3.13**

- macOS: install from <https://www.python.org/downloads/>, or `brew install python@3.11`.
- Windows: install from <https://www.python.org/downloads/>. In the installer, tick **"Add python.exe to PATH"**.

Check it. Open Terminal (macOS) or PowerShell (Windows) and type:

```
python --version
```

On macOS the command may be `python3`; on Windows `py` also works. Use that word wherever this guide says `python`.

**1.2 Get the code** (branch `esp32-base` of the team repository)

With git (downloads only the folder you need, about 140 MB):

```
git clone --depth 1 --filter=blob:none --sparse --branch esp32-base https://github.com/oldkingzz/music.git
cd music
git sparse-checkout set esp32_base
cd esp32_base
```

Without git: on GitHub choose the branch `esp32-base`, then Code → Download ZIP, unzip it, and open a terminal in
the folder `esp32_base`. The ZIP is much larger (more than 1 GB) because the branch also holds older experiments;
you only use the folder `esp32_base`, which is about 5 MB.

Your recordings and the songs you make stay on your computer: `songs/` and `runs/duo/` are not put into git.

**1.3 Install the packages** (once, about 170 MB, a few minutes)

```
python duet.py setup
```

This makes a folder `.venv` inside `esp32_base` and installs five packages into it. Nothing is installed
system-wide. To undo it, move the `.venv` folder to the trash.

**1.4 Check**

```
python duet.py check
```

You should see `packages ok`. The line `board` says whether a board is plugged in.

---

## Part 2. Plug in the board

Use the USB-C port of the ESP32-S3 and a cable that carries data (some cables only charge).

- macOS: the board appears by itself as `/dev/cu.usbmodem...`.
- Windows 10 / 11: it appears as a `COM` port ("USB Serial Device"). No driver is needed.

Run `python duet.py check` again. `board ok: ...` means the computer sees it.
Plug in **one** Duet board at a time: with two, the panel refuses to choose.

---

## Part 3. Start the panel

```
python duet.py panel
```

Leave this window open. It prints what happens, for example:

```
[duet] the page: http://127.0.0.1:8765/verify   (Ctrl-C here stops everything)
[duet] board connected: firmware duet_live 0.7.1 on COM5
[duet]   song volume 60, the board's own volume 40, sound out of the board speaker
```

Open <http://127.0.0.1:8765/verify> in a browser if you want to watch; you do not have to. The page switches
between Chinese and English at the top. Stop with Ctrl-C in the terminal.

The launcher connects the board for you, connects it again if the cable was loose, and sets both volumes after
every connection. Other volumes: `python duet.py panel --spk 80 --take-volume 30`.

### The button

A long press is 0.8 seconds or more. Presses that belong together must follow each other quickly.

| Press | Board connected to the panel | Board on power only |
|---|---|---|
| Once | Start singing: the board adds harmony while you sing. Once more: stop. With the cloud worker up, your recording is then redone with a real harmony voice | Record; once more: stop and play it back with harmony |
| Twice | Next backing for the current song (harmony only / harmony + piano / piano ...) | Play the last take again |
| Three times | Next voice for the current song | Nothing (the screen says it needs the computer) |
| Long | Voice swap, see below | A quiet screen |
| Four or more | Voice swap with the second song (only when the one-take flow is on) | Nothing |

### Voice swap (needs part 4)

Two ways, and the launcher tells you at start which one is on.

- **Two-take flow** (default): long press, play or sing song 1 (the tune), long press. Long press, speak or sing
  with the voice you want, long press. Four long presses in total. The result is song 1 sung in the second voice.
- **One-take flow**: song 1 comes from a file, so you only record the voice. Long press, speak or sing, long press.
  It is on when the file `songs/fixed_s1/long_press.wav` exists. A second file `four_presses.wav` is started with
  four quick presses instead of the long press (at the demo: a song by a male singer on the long press for
  women to record, a song by a female singer on four presses for men).

Make these files from any song you have (wav, flac, ogg or mp3), using the Python inside `.venv`:

```
macOS:    .venv/bin/python tools/make_fixed_song.py my_song.mp3 long_press
Windows:  .venv\Scripts\python tools\make_fixed_song.py my_song.mp3 long_press
```

It cuts the loudest 30 seconds (`--start 42` picks the place yourself). Audio files are never put into git, so
every computer needs its own. Then restart the panel.

Every recording must be between 5 and 40 seconds. Shorter ones are dropped and you record again.

### Two volumes, two different sounds

| Slider on the page | What it changes | When it acts |
|---|---|---|
| Board speaker volume (top) | A finished song played through the board | At once. It goes back to 0 on every new connection (the launcher sets it again) |
| The board's own volume for takes (Module 1) | The harmony the board plays while you sing | At your next single press, not while you are singing |

The top slider is not linear to the ear: 60 and 76 sound almost the same. Compare 20 with 90 to hear it work.
Keep the board's own volume at 40 or lower, otherwise the microphone records the speaker.
The page may show an older number under "the board itself reports"; the board does take the new value.

---

## Part 4. Cloud features (Colab)

The heavy models (Demucs, Seed-VC, the harmony voice) run on a Google Colab machine that you start and stop.
Each person uses their **own** Google account. Do not log into someone else's account on your computer.

**4.1 Install the `colab` command** (it needs Python 3.12 or newer of its own; `uv` takes care of that)

```
macOS:    curl -LsSf https://astral.sh/uv/install.sh | sh
Windows:  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
then:     uv tool install google-colab-cli
```

The demo ran with version 0.7.4 of this tool. If a newer one behaves differently, install that one:
`uv tool install google-colab-cli==0.7.4`.

Open a new terminal, then log in once (a browser window opens):

```
colab usage
```

It prints your compute-unit balance when the login worked.

**4.2 Start the worker** (4 to 5 minutes the first time)

```
python duet.py cloud up
```

It asks Colab for the best GPU it can get (H100, A100, L4, then T4), installs the models and waits until the
worker says READY. Then start or keep running `python duet.py panel`.

**4.3 Stop it when you are done. This matters: the machine uses compute units for as long as it exists.**

```
python duet.py cloud down
colab sessions          (must say: No active sessions)
```

Numbers from the demo day, on a T4 (1.32 compute units per hour): harmony afterwards 15 to 21 seconds,
voice swap 33 to 39 seconds. Colab takes an idle machine back after a while; the panel keeps it awake only while
a board is connected. If the cloud step fails after a pause, run `python duet.py cloud status`, and `cloud up`
again if it says the worker is down.

---

## Part 5. Flash a new board (Arduino IDE)

Only for a board that does not have `duet_live` 0.7.1 yet. The panel prints the firmware version when it connects.

1. Arduino IDE 2. Boards Manager: install **esp32 by Espressif Systems**, version 3.3.x (the demo used 3.3.12).
2. Library Manager: install **Adafruit SSD1306** (2.5.17), **Adafruit GFX Library** (1.12.6), **Adafruit BusIO** (1.17.4).
3. Copy the folder `firmware/libraries/DuetCore` into your Arduino `libraries` folder
   (`Documents/Arduino/libraries/DuetCore`).
4. Open `firmware/duet_live/duet_live.ino`.
5. Tools menu:

   | Setting | Value |
   |---|---|
   | Board | ESP32S3 Dev Module |
   | USB CDC On Boot | Enabled |
   | USB Mode | Hardware CDC and JTAG |
   | Flash Size | 16MB (128Mb) |
   | Partition Scheme | 16M Flash (3MB APP/9.9MB FATFS) |
   | PSRAM | OPI PSRAM |

6. Stop the panel first (it holds the port), choose the port, press Upload.

**Pins.** The sketch is set for the team PCB:

| Part | Pins |
|---|---|
| Microphone (I2S) | SCK 13, WS 12, SD 11 |
| Speaker amplifier (I2S) | BCLK 4, LRC 5, DIN 6 |
| Screen (I2C) | SDA 8, SCL 9 |
| Button | GPIO 1 to GND |

The earlier hand-wired board had the microphone on SCK 11 / SD 13 and the button on GPIO 21. For that board change
`MIC_PIN_BCLK`, `MIC_PIN_SD` and `BUTTON_PIN` near the top of `duet_live.ino`. With the wrong microphone pins the
board runs but hears nothing (level stays at silence).

---

## When something is wrong

| What you see | What to do |
|---|---|
| Pressing the button does nothing on the page | The cable was loose. With `duet.py panel` it reconnects within a few seconds; watch the terminal for `board connected` |
| A song plays on the page but the board is silent | Top volume is 0, or the output is the computer. Restart `duet.py panel`, or set the top slider and choose the board speaker |
| `board not plugged in` in `duet.py check` | Another cable (data, not charge-only), another USB port. On Windows look in Device Manager under Ports |
| `more than one board` | Unplug all but one |
| The port is busy | Another program holds it: Arduino Serial Monitor, a second panel. Close it |
| "too short" | Record at least 5 seconds |
| Cloud step fails or waits forever | `python duet.py cloud status`. If down: `python duet.py cloud up` |
| Chinese text shows as question marks in the Windows terminal | Harmless. `chcp 65001` before starting fixes the display |

---

## What was tested, and what was not

Tested on macOS, with the team PCB, on 2026-12-07 and 12-08:

- The firmware, the panel, the button gestures, both cloud features and the one-take flow, at the demo.
- `duet.py setup`, `check` and `panel` in a fresh copy of this branch with a fresh `.venv` and no songs.

**Not tested:**

- **Anything on Windows.** The code was changed so that it should run there (the serial port code no longer
  needs a Unix-only module, text is forced to UTF-8, the launcher has no shell scripts), but nobody has run it on
  a Windows machine. If the board resets or does not answer when the panel connects on Windows, post the lines the
  terminal printed in the team chat.
- `python duet.py cloud up` from a fresh copy with another Google account. The worker needs no Google Drive and
  no extra login, and it was started many times from the developer's computer, but never from a second one.
- The "power only" column of the button table on the PCB: it is what the firmware is written to do; on the PCB
  only the connected case was tried.
- The `colab` command on Windows, and Colab with a free account (the demo used a paid plan; a free account may get
  no GPU or a short session).
- `duet.py`'s automatic connection with a real board (it was written after the demo; the same three requests were
  sent by hand during the demo).
- The firmware source in this branch was compiled but the demo boards were flashed from an earlier build with the
  same pins and the same version number.
- Some older automatic tests still expect the 0.7.0 behaviour and fail (`test_verify_api`, `test_verify_state`,
  `test_verify_sim`, `verify_style_test`). They were not updated.

The simulator and the tools `build_firmware.sh` / `upload_firmware.sh` / `run_all_checks.sh` are macOS-only
developer tools; you do not need them to use Duet.
