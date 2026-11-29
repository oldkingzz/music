/* Node tests for web/product/p_core.js (pure helpers).
 * Run: node host/tests/product_core_test.js   (prints OK, exit 0; non-zero on failure). No packages.
 */
"use strict";
var path = require("path");
var assert = require("assert");
var core = require(path.join(__dirname, "..", "duet_host", "web", "product", "p_core.js"));

var tests = [];
function test(name, fn) { tests.push({ name: name, fn: fn }); }
function near(a, b, eps, msg) { assert.ok(Math.abs(a - b) <= (eps || 1e-9), (msg || "") + " expected " + b + " got " + a); }

function song(opts) {
  opts = opts || {};
  var vocals = [{ id: "orig", kind: "original", label_zh: "原唱", label_en: "Original singer", file: "audio/s/orig/vocal_orig.flac" }];
  (opts.voices || []).forEach(function (v) { vocals.push({ id: v, kind: "converted", label_zh: "转换声线 " + v, label_en: "Converted " + v, url: "/u/" + v }); });
  var accs = [{ id: "orig", kind: "original", aligned: true, label_zh: "原曲伴奏", label_en: "Original backing", url: "/u/acc" }];
  if (opts.unaligned) accs.push({ id: "ambient_musicgen", kind: "generated", aligned: false, duration_s: 30, label_zh: "氛围重编", label_en: "Ambient", url: "/u/amb" });
  var tbs = [{ id: "orig", label_zh: "原速原调", label_en: "Original tempo and key", tempo_ratio: 1, semitones: 0, frames: 3528000, duration_s: 80,
    vocals: vocals, accompaniments: accs, layers: [{ id: "rain", label_zh: "雨声", label_en: "Rain", url: "/u/rain" }] }];
  if (opts.night) tbs.push({ id: "night", label_zh: "深夜慢版", label_en: "Night", tempo_ratio: 0.88, semitones: -2, frames: 4009091,
    vocals: [vocals[0]], accompaniments: [accs[0]] });
  return { id: "s1", title: "T", timebases: tbs };
}

test("switch model builds from whatever lists exist: one voice, three voices, no night, unaligned", function () {
  var b1 = core.normBundle({ stamp: "ST", songs: [song()] });
  var m1 = core.switchModel(b1.songs[0].timebases[0]);
  assert.strictEqual(m1.voices.length, 1);
  assert.strictEqual(m1.backings.length, 1);
  assert.strictEqual(b1.songs[0].timebases.length, 1, "no night version");
  // a raw `file` becomes an audio url under the stamp
  assert.strictEqual(b1.songs[0].timebases[0].vocals[0].url, "/product/audio/ST/audio/s/orig/vocal_orig.flac");
  var b3 = core.normBundle({ stamp: "ST", songs: [song({ voices: ["voice_a", "voice_b"], unaligned: true, night: true })] });
  var m3 = core.switchModel(b3.songs[0].timebases[0]);
  assert.deepStrictEqual(m3.voices.map(function (v) { return v.id; }), ["orig", "voice_a", "voice_b"]);
  assert.deepStrictEqual(m3.backings.map(function (a) { return a.aligned; }), [true, false]);
  assert.strictEqual(b3.songs[0].timebases.length, 2);
  // missing lists and keys are tolerated
  var bx = core.normBundle({ songs: [{ id: "x", timebases: [{ id: "orig", vocals: [{ id: "orig", url: "/v" }], accompaniments: [{ id: "a", url: "/a" }] }] }] });
  var tb = bx.songs[0].timebases[0];
  assert.deepStrictEqual([tb.layers.length, tb.stems_extra.length, tb.tempo_ratio], [0, 0, 1]);
  assert.strictEqual(core.recipeWords(tb, "orig", "a", "en", true).indexOf("rain"), -1, "no rain word without a rain layer");
  assert.strictEqual(core.normBundle(null).songs.length, 0);
  assert.strictEqual(core.normBundle({ source: "local-fallback", songs: [] }).isFallback, true);
});

test("pickInTimebase keeps choices that exist and reports fallbacks", function () {
  var b = core.normBundle({ songs: [song({ voices: ["voice_a"], night: true })] });
  var night = b.songs[0].timebases[1];
  var p = core.pickInTimebase(night, { vocal: "voice_a", accompaniment: "orig" });
  assert.strictEqual(p.vocal, "orig");
  assert.strictEqual(p.vocalFellBack, true);
  assert.strictEqual(p.accFellBack, false);
});

test("timebase position maps by tempo_ratio both ways", function () {
  var b = core.normBundle({ songs: [song({ night: true })] });
  var o = b.songs[0].timebases[0], n = b.songs[0].timebases[1];
  near(core.mapPosition(44, o, n), 50);
  near(core.mapPosition(50, n, o), 44);
  near(core.toOrigTime(50, n), 44);
  near(core.fromOrigTime(44, n), 50);
});

test("chord lookup and transposition for a lower timebase", function () {
  var a = { chords: [{ t: 0, dur: 2, name: "G" }, { t: 2, dur: 2, name: "Em7" }, { t: 4, dur: 2, name: "D/F#" }] };
  assert.strictEqual(core.chordAt(a, 2.5).name, "Em7");
  assert.strictEqual(core.chordAt(a, 9), null);
  assert.strictEqual(core.transposeChord("G", -2), "F");
  assert.strictEqual(core.transposeChord("D/F#", -2), "C/E");
  assert.strictEqual(core.transposeChord("Em7", 0), "Em7");
  assert.deepStrictEqual(core.chorus({ chorus: [38, 62] }), [38, 62]);
  assert.strictEqual(core.chorus({ chorus: [] }), null);
  assert.strictEqual(core.chorus({}), null);
});

test("recipe words", function () {
  var b = core.normBundle({ songs: [song({ voices: ["voice_a"], unaligned: true })] });
  var tb = b.songs[0].timebases[0];
  assert.strictEqual(core.recipeWords(tb, "voice_a", "orig", "zh"), "转换声线 voice_a · 原曲伴奏 · 原速原调");
  assert.strictEqual(core.recipeWords(tb, "orig", "orig", "en", true), "Original singer · Original backing · Original tempo and key · Rain");
  assert.strictEqual(core.recipeWords(tb, "orig", "ambient_musicgen", "zh"), "氛围重编 · 原速原调", "unaligned: no voice");
});

test("hourly chime fires once per hour, misses when locked or late, and not on page open", function () {
  var c = core.makeChime({});
  var base = new Date(2026, 10, 28, 14, 59, 30).getTime();
  assert.strictEqual(c.check(base, { enabled: true, audioRunning: true }), null, "page opened");
  var t1 = new Date(2026, 10, 28, 15, 0, 1).getTime();
  var r = c.check(t1, { enabled: true, audioRunning: true });
  assert.deepStrictEqual(r, { kind: "fire", hour: 15 });
  assert.strictEqual(c.check(t1 + 1000, { enabled: true, audioRunning: true }), null, "once");
  assert.strictEqual(c.check(t1 + 59 * 60000, { enabled: true, audioRunning: true }), null);
  // 16:00 with audio still locked
  var r2 = c.check(new Date(2026, 10, 28, 16, 0, 2).getTime(), { enabled: true, audioRunning: false });
  assert.deepStrictEqual(r2, { kind: "missed", reason: "locked", hour: 16 });
  // tab asleep: first tick at 17:12
  var r3 = c.check(new Date(2026, 10, 28, 17, 12, 0).getTime(), { enabled: true, audioRunning: true });
  assert.deepStrictEqual(r3, { kind: "missed", reason: "late", hour: 17 });
  // disabled: silent, but still only once per hour
  assert.strictEqual(c.check(new Date(2026, 10, 28, 18, 0, 0).getTime(), { enabled: false, audioRunning: true }), null);
  assert.strictEqual(c.check(new Date(2026, 10, 28, 18, 0, 5).getTime(), { enabled: true, audioRunning: true }), null);
});

function fakeTimers() {
  var T = { now: 0, q: [] };
  T.setTimeout = function (f, ms) { var id = T.q.length + 1; T.q.push({ id: id, at: T.now + ms, f: f, done: false }); return id; };
  T.clearTimeout = function (id) { T.q.forEach(function (x) { if (x.id === id) x.done = true; }); };
  T.advance = function (ms) {
    T.now += ms;
    T.q.forEach(function (x) { if (!x.done && x.at <= T.now) { x.done = true; x.f(); } });
  };
  return T;
}

test("hold: short and long presses for mouse, touch and keyboard; cancel gives nothing", function () {
  var T = fakeTimers(), got = [];
  var h = core.makeHold({ longMs: 650, setTimeout: T.setTimeout, clearTimeout: T.clearTimeout, onPress: function (k, s) { got.push(k + ":" + s); } });
  ["mouse", "touch", "key"].forEach(function (src) {
    h.down(src); T.advance(200); assert.strictEqual(h.up(src), "short");
    h.down(src); T.advance(700); assert.strictEqual(h.up(src), "long");
  });
  assert.deepStrictEqual(got, ["short:mouse", "long:mouse", "short:touch", "long:touch", "short:key", "long:key"]);
  // the long press fires while still held, not on release
  got = [];
  h.down("touch"); T.advance(651);
  assert.deepStrictEqual(got, ["long:touch"]);
  h.up(); assert.deepStrictEqual(got, ["long:touch"]);
  // pointer left / context menu / cancel before the threshold: nothing, and no late long press
  got = [];
  h.down("mouse"); T.advance(300); h.cancel(); T.advance(1000);
  assert.deepStrictEqual(got, []);
  // a second down while one is active is ignored (mouse + key at once)
  h.down("mouse"); assert.strictEqual(h.down("key"), false); h.up("key"); assert.strictEqual(h.isDown(), true); h.up("mouse");
  assert.deepStrictEqual(got, ["short:mouse"]);
});

test("tempo ramp follows the plan: defaults from the contract, server numbers win", function () {
  var s = core.normPlan(null, "start", false);
  near(core.rampAt(s, 0).rate, 0.84);
  near(core.rampAt(s, 300).rate, 0.92);
  near(core.rampAt(s, 600).rate, 1.0);
  assert.strictEqual(core.rampAt(s, 600).done, true);
  assert.strictEqual(s.fade_after_active_s, 45);
  var sd = core.normPlan({}, "start", true);
  near(core.rampAt(sd, 30).rate, 0.92);
  assert.strictEqual(sd.fade_after_active_s, 10);
  var l = core.normPlan(null, "low", false);
  var a0 = core.rampAt(l, 100);
  near(a0.rate, 0.94); assert.strictEqual(a0.lowpass_hz, 2500); assert.strictEqual(a0.phase, "match");
  var a1 = core.rampAt(l, 180 + 180);
  near(a1.rate, 0.97); assert.ok(a1.lowpass_hz > 2500 && a1.lowpass_hz < 18000);
  var a2 = core.rampAt(l, 180 + 360);
  near(a2.rate, 1.0); assert.strictEqual(a2.lowpass_hz, null);
  var ld = core.normPlan({}, "low", true);
  assert.strictEqual(ld.hold_s, 20); assert.strictEqual(ld.open_s, 40);
  // server plan numbers
  var sp = core.normPlan({ start_rate: 0.8, end_rate: 1.0, ramp_s: 100, fade_after_active_s: 30 }, "start", false);
  near(core.rampAt(sp, 50).rate, 0.9); assert.strictEqual(sp.fade_after_active_s, 30);
  // a plan keyed by mode, and an explicit point list
  var kp = core.normPlan({ low: { hold_s: 5, open_s: 5, rate0: 0.9 } }, "low", false);
  near(core.rampAt(kp, 1).rate, 0.9); near(core.rampAt(kp, 10).rate, 1.0);
  var pp = core.normPlan({ points: [[0, 0.84], [10, 0.92], [20, 1.0]] }, "start", true);
  near(core.rampAt(pp, 5).rate, 0.88); near(core.rampAt(pp, 15).rate, 0.96); near(core.rampAt(pp, 99).rate, 1.0);
  // the server's own shape (agent B): segments, rate_start / rate_end, fade_out_after_active_s
  var bs = core.normPlan({ kind: "start", rate_start: 0.84, rate_end: 1.0, ramp_s: 60, fade_out_after_active_s: 10, fade_s: 4,
    segments: [{ t0: 0, t1: 60, rate0: 0.84, rate1: 1.0, lowpass_hz: null }] }, "start", true);
  near(core.rampAt(bs, 30).rate, 0.92); assert.strictEqual(bs.fade_after_active_s, 10); assert.strictEqual(bs.fade_s, 4);
  assert.strictEqual(core.rampAt(bs, 61).done, true); near(core.rampAt(bs, 61).rate, 1.0);
  var bl = core.normPlan({ kind: "low", timebase: "night", hold_s: 20, open_s: 40, lowpass_hz: 2500,
    segments: [{ t0: 0, t1: 20, rate0: 0.94, rate1: 0.94, lowpass_hz: 2500 }, { t0: 20, t1: 60, rate0: 0.94, rate1: 1.0, lowpass_hz: [2500, null] }] }, "low", true);
  var q0 = core.rampAt(bl, 10), q1 = core.rampAt(bl, 40), q2 = core.rampAt(bl, 70);
  near(q0.rate, 0.94); assert.strictEqual(q0.lowpass_hz, 2500);
  near(q1.rate, 0.97); assert.ok(q1.lowpass_hz > 2500 && q1.lowpass_hz < 18000, String(q1.lowpass_hz));
  near(q2.rate, 1.0); assert.strictEqual(q2.lowpass_hz, null);
  assert.strictEqual(bl.timebase, "night");
  // rates move in steps of 0.01
  var r = core.rampAt(s, 123).rate;
  near(Math.round(r * 100) / 100, r, 1e-9);
});

test("phrases and register follow the hour; notes cycle through the melody", function () {
  var a = { melody: [{ t: 10, dur: 0.5, midi: 67 }, { t: 10.5, dur: 0.5, midi: 69 }, { t: 11, dur: 1, midi: 71 }, { t: 14, dur: 0.5, midi: 72 }],
    phrases: [{ t0: 10, t1: 12, n0: 0, n1: 2 }, { t0: 14, t1: 15, n0: 3, n1: 3 }] };
  var p0 = core.phraseNotes(a, 0);
  assert.deepStrictEqual(p0.map(function (n) { return n.midi; }), [67, 69, 71]);
  near(p0[0].t, 0); near(p0[2].t, 1);
  assert.deepStrictEqual(core.phraseNotes(a, 3).map(function (n) { return n.midi; }), [72], "cycles");
  assert.strictEqual(core.registerShift(8), 12);
  assert.strictEqual(core.registerShift(14), 0);
  assert.strictEqual(core.registerShift(23), -12);
  assert.strictEqual(core.registerShift(3), -12);
  assert.strictEqual(core.melodyNote(a, 5), 69);
  assert.strictEqual(core.melodyNote({}, 1), null);
  assert.deepStrictEqual(core.phraseNotes({}, 0), []);
});

test("R duration from frames uses the bundle's sr (the local fallback is 22050 Hz)", function () {
  var b = core.normBundle({ stamp: "local_r1", sr: 22050, songs: [{ id: "pop", timebases: [{ id: "orig", frames: 705600, vocals: [], accompaniments: [{ id: "a", file: "x.flac" }] }] }] });
  assert.strictEqual(b.songs[0].timebases[0].duration_s, 32);
});

(function run() {
  var failed = 0;
  tests.forEach(function (tc) {
    try { tc.fn(); console.log("  ok  " + tc.name); } catch (e) { failed++; console.log("  FAIL " + tc.name + "\n       " + (e && e.stack || e)); }
  });
  if (failed) { console.log(failed + " FAILED"); process.exit(1); }
  console.log("OK (" + tests.length + " tests)");
})();
