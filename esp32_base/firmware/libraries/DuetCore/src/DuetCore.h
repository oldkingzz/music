// Umbrella header of the Duet portable core. See esp32_base/README.md for the contract.
#pragma once
#include "duet_engine.h"
#include "duet_harmonizer.h"
#include "duet_notes.h"
#include "duet_protocol.h"
#include "duet_standin.h"
// the live chain (sketch duet_live)
#include "duet_fake16.h"
#include "duet_live.h"
#include "duet_pitch.h"
#include "duet_synth.h"
#include "duet_take.h"
// the status screen of duet_live (0.6.0): what to draw, no drawing
#include "duet_screen.h"
// the button gestures of duet_live (0.7.0)
#include "duet_gesture.h"
