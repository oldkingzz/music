#!/bin/sh
# Compile DuetCore for the Mac and run it: unit tests (with sanitizers) and the board simulator.
#   sh firmware/host_tests/build_and_test.sh [note_vectors.txt ...]
# Writes firmware/host_tests/build/{test_core,test_live,test_take,test_screen,test_board,test_stream,board_sim} (about 0.6 MB together).
# The speaker jitter buffer is the sketch's own file (firmware/duet_base_audio/jitter_buffer.cpp, with its
# config.h), compiled unchanged, so the simulator and the tests run the code the board runs.
# test_live covers the live chain of sketch duet_live (pitch tracker, synth, 16 kHz fake microphone, LiveChain,
# the new frames); it is a separate binary so test_core's check count stays what it was. test_take covers the take
# mode of duet_live (record, clean, harmonize, play back; the button), again separate so test_live's count stays.
# test_screen covers what the status screen of duet_live 0.6.0 shows (duet_screen.h; the drawing itself is the sketch's).
# test_stream covers the speaker stream of 0.7.0 stage 2 (duet_stream.h and its frames).
# test_board covers firmware 0.7.0: the button's gestures, the no-Mac safety net, HOST_BEAT, OLED_TEXT, RGB, BOARD_STATE.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/../libraries/DuetCore/src"
AUD="$HERE/../duet_base_audio"
mkdir -p "$HERE/build"
CORE="$SRC/duet_protocol.cpp $SRC/duet_engine.cpp $SRC/duet_harmonizer.cpp $SRC/duet_standin.cpp"
LIVE="$SRC/duet_pitch.cpp $SRC/duet_synth.cpp $SRC/duet_fake16.cpp $SRC/duet_live.cpp $SRC/duet_take.cpp $SRC/duet_screen.cpp $SRC/duet_gesture.cpp $SRC/duet_stream.cpp"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -I"$SRC" -I"$AUD" \
  "$HERE/test_core.cpp" $CORE $LIVE "$AUD/jitter_buffer.cpp" -o "$HERE/build/test_core"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -I"$SRC" \
  "$HERE/test_live.cpp" $CORE $LIVE -o "$HERE/build/test_live"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -I"$SRC" \
  "$HERE/test_take.cpp" $CORE $LIVE -o "$HERE/build/test_take"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -I"$SRC" \
  "$HERE/test_screen.cpp" $CORE $LIVE -o "$HERE/build/test_screen"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -I"$SRC" \
  "$HERE/test_board.cpp" $CORE $LIVE -o "$HERE/build/test_board"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -I"$SRC" \
  "$HERE/test_stream.cpp" $CORE $LIVE -o "$HERE/build/test_stream"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$SRC" -I"$AUD" "$HERE/board_sim.cpp" $CORE $LIVE "$AUD/jitter_buffer.cpp" \
  -o "$HERE/build/board_sim"
"$HERE/build/test_core" "$@"
"$HERE/build/test_live"
"$HERE/build/test_take"
"$HERE/build/test_screen"
"$HERE/build/test_board"
"$HERE/build/test_stream"
