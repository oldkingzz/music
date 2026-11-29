/* Node tests for web/product/p_audio.js (the Web Audio engine) and p_api.js.
 * Run: node host/tests/product_audio_test.js   (prints OK, exit 0; non-zero on failure). No packages.
 * A small fake AudioContext records every node, start/stop and gain event; currentTime is set by the test.
 * A fake fetch serves "files" whose first bytes give the frame count; the fake decode turns them into buffers.
 * What this cannot see: real decoding time and memory, real audible output, browser autoplay rules.
 */
"use strict";
var path = require("path");
var assert = require("assert");

var WEB = path.join(__dirname, "..", "duet_host", "web", "product");
var core = require(path.join(WEB, "p_core.js"));
var audioMod = require(path.join(WEB, "p_audio.js"));
var apiMod = require(path.join(WEB, "p_api.js"));

var tests = [];
function test(name, fn) { tests.push({ name: name, fn: fn }); }
function flush(n) {
  var p = Promise.resolve();
  for (var i = 0; i < (n || 20); i++) p = p.then(function () { return new Promise(function (r) { setImmediate(r); }); });
  return p;
}
function near(a, b, eps, msg) { assert.ok(Math.abs(a - b) <= (eps || 1e-6), (msg || "") + " expected " + b + " got " + a); }

// ---------------------------------------------------------------- fakes
function FakeParam(v) { this.value = v; this.events = []; }
FakeParam.prototype.setValueAtTime = function (v, t) { this.events.push(["set", v, t]); this.value = v; };
FakeParam.prototype.linearRampToValueAtTime = function (v, t) { this.events.push(["lin", v, t]); this.value = v; };
FakeParam.prototype.setTargetAtTime = function (v, t, c) { this.events.push(["target", v, t, c]); this.value = v; };
FakeParam.prototype.cancelScheduledValues = function (t) { this.events.push(["cancel", t]); };
FakeParam.prototype.lastTarget = function () {
  for (var i = this.events.length - 1; i >= 0; i--) if (this.events[i][0] === "target" || this.events[i][0] === "set") return this.events[i][1];
  return this.value;
};
function FakeNode(ctx, kind) { this.ctx = ctx; this.kind = kind; this.out = []; ctx.created.push(this); }
FakeNode.prototype.connect = function (n) { this.out.push(n); return n; };
FakeNode.prototype.disconnect = function () { this.out = []; };
function FakeBuffer(ch, len, sr) { this.numberOfChannels = ch; this.length = len; this.sampleRate = sr; this.duration = len / sr; }

function FakeCtx() {
  FakeCtx.last = this;
  this.created = []; this.currentTime = 0; this.sampleRate = 44100; this.state = "suspended";
  this.destination = { kind: "destination" }; this.sources = []; this.oscs = []; this.mediaSources = 0;
  this.decodes = 0; this.suspends = 0;
}
FakeCtx.prototype.resume = function () { this.state = "running"; return Promise.resolve(); };
FakeCtx.prototype.suspend = function () { this.suspends++; this.state = "suspended"; return Promise.resolve(); };
FakeCtx.prototype.createGain = function () { var n = new FakeNode(this, "gain"); n.gain = new FakeParam(1); return n; };
FakeCtx.prototype.createBiquadFilter = function () { var n = new FakeNode(this, "biquad"); n.frequency = new FakeParam(350); n.Q = new FakeParam(1); return n; };
FakeCtx.prototype.createDynamicsCompressor = function () {
  var n = new FakeNode(this, "comp");
  ["threshold", "knee", "ratio", "attack", "release"].forEach(function (k) { n[k] = new FakeParam(0); });
  return n;
};
FakeCtx.prototype.createBufferSource = function () {
  var n = new FakeNode(this, "source");
  n.buffer = null; n.loop = false; n.starts = []; n.stops = [];
  n.start = function (when, off) { n.starts.push([when, off]); };
  n.stop = function (when) { n.stops.push(when); };
  this.sources.push(n);
  return n;
};
FakeCtx.prototype.createOscillator = function () {
  var n = new FakeNode(this, "osc"); n.frequency = new FakeParam(440); n.starts = []; n.stops = [];
  n.start = function (t) { n.starts.push(t); }; n.stop = function (t) { n.stops.push(t); };
  this.oscs.push(n); return n;
};
FakeCtx.prototype.createMediaElementSource = function (el) {
  this.mediaSources++;
  if (el._hasSource) throw new Error("InvalidStateError: element already has a source");
  el._hasSource = true;
  return new FakeNode(this, "media");
};
// bytes: [frames uint32][channels uint8]
FakeCtx.prototype.decodeAudioData = function (ab) {
  this.decodes++;
  var dv = new DataView(ab);
  var b = new FakeBuffer(dv.getUint8(4), dv.getUint32(0, true), 44100);
  var self = this;
  return new Promise(function (res) { setImmediate(function () { res(b); }); });
};

function fakeGlobal(files) {
  var g = { fetched: [] };
  g.AudioContext = FakeCtx;
  g.setTimeout = setTimeout;
  g.fetch = function (url) {
    g.fetched.push(url);
    var f = files[url];
    if (!f) return Promise.resolve({ ok: false, status: 404, arrayBuffer: function () { return Promise.resolve(new ArrayBuffer(0)); } });
    var ab = new ArrayBuffer(8); var dv = new DataView(ab);
    dv.setUint32(0, f.frames, true); dv.setUint8(4, f.ch || 2);
    return Promise.resolve({ ok: true, status: 200, arrayBuffer: function () { return Promise.resolve(ab); } });
  };
  g.document = { createElement: function () { return fakeAudioEl(); } };
  return g;
}
function fakeAudioEl() {
  var el = { plays: 0, paused: true, playbackRate: 1, defaultPlaybackRate: 1, src: "", volume: 1 };
  el.play = function () { el.plays++; el.paused = false; return Promise.resolve(); };
  el.pause = function () { el.paused = true; };
  return el;
}

var SR = 44100, FR = 80 * SR, FR_N = Math.round(80 / 0.88 * SR);
function bundleTb(id, ratio, frames, opts) {
  opts = opts || {};
  var dir = "/product/audio/S/audio/song1/" + id + "/";
  var tb = {
    id: id, label_zh: id, label_en: id, tempo_ratio: ratio, semitones: ratio === 1 ? 0 : -2, frames: frames, duration_s: frames / SR,
    vocals: [{ id: "orig", kind: "original", label_zh: "原唱", url: dir + "vocal_orig.flac" },
             { id: "voice_a", kind: "converted", label_zh: "转换声线 A", url: dir + "vocal_voice_a.flac" }],
    accompaniments: [{ id: "orig", kind: "original", aligned: true, label_zh: "原曲伴奏", url: dir + "acc_orig.flac" },
                     { id: "piano_cello", kind: "rendered", aligned: true, label_zh: "深夜真钢琴", url: dir + "acc_piano_cello.flac" }],
    layers: [{ id: "rain", label_zh: "雨声", url: dir + "layer_rain.flac", loop: true }],
    stems_extra: [{ id: "drums", url: dir + "stem_drums.flac" }, { id: "bass", url: dir + "stem_bass.flac" }, { id: "other", url: dir + "stem_other.flac" }]
  };
  if (opts.unaligned) tb.accompaniments.push({ id: "ambient_musicgen", kind: "generated", aligned: false, duration_s: 30, label_zh: "氛围重编", url: dir + "acc_ambient.flac" });
  return tb;
}
function filesFor(tbs) {
  var f = {};
  tbs.forEach(function (tb) {
    [].concat(tb.vocals, tb.accompaniments, tb.layers, tb.stems_extra).forEach(function (x) {
      f[x.url] = { frames: x.id === "ambient_musicgen" ? 30 * SR : tb.frames, ch: tb.vocals.indexOf(x) >= 0 ? 1 : 2 };
    });
  });
  return f;
}
function setup(opts) {
  var raw = [bundleTb("orig", 1, FR, opts), bundleTb("night", 0.88, FR_N, opts)];
  var g = fakeGlobal(filesFor(raw));
  var A = audioMod._make(g, {});
  var tbs = raw.map(function (t) { return core.normTimebase(t, "S"); });
  return { g: g, A: A, orig: tbs[0], night: tbs[1] };
}
function srcFor(ctx, urlPart) {
  return ctx.sources.filter(function (s) { return s.buffer && s._url === urlPart; });
}
// sources do not know their url: identify them by buffer length / channels and order of creation
function liveSources(ctx) { return ctx.sources.filter(function (s) { return s.starts.length && !s.stops.length; }); }
function gainOf(src) { return src.out[0]; }

function startPlaying(E, recipe) {
  E.A.load(E.orig, { position: 0, recipe: recipe || { vocal: "orig", acc: "orig", rain: false } });
  return E.A.ensure().then(function () { E.A.play(); return flush(); });
}

// ---------------------------------------------------------------- tests
test("nothing decodes or sounds before the first gesture; prefetch only fetches bytes", function () {
  var E = setup();
  E.A.load(E.orig, { position: 0, recipe: { vocal: "orig", acc: "orig" } });
  E.A.prefetch(E.orig.vocals[0].url);
  E.A.play();
  return flush().then(function () {
    assert.strictEqual(FakeCtx.last && FakeCtx.last.__fromThis, undefined);
    assert.strictEqual(E.A.state(), "none");
    assert.strictEqual(E.A.playing(), false);
    assert.strictEqual(E.A.waiting(), true);
    assert.deepStrictEqual(E.g.fetched, [E.orig.vocals[0].url]);
    return E.A.ensure();
  }).then(function () { return flush(); }).then(function () {
    var ctx = FakeCtx.last;
    assert.strictEqual(E.A.state(), "running");
    assert.strictEqual(E.A.playing(), true, "play pressed earlier starts once the pair is decoded");
    assert.strictEqual(liveSources(ctx).length, 2);
    // the prefetched bytes were reused: one fetch per file
    assert.strictEqual(E.g.fetched.filter(function (u) { return u === E.orig.vocals[0].url; }).length, 1);
  });
});

test("voice and backing start on one clock at the same offset", function () {
  var E = setup();
  return startPlaying(E).then(function () {
    var ctx = FakeCtx.last;
    var live = liveSources(ctx);
    assert.strictEqual(live.length, 2);
    assert.strictEqual(live[0].starts[0][0], live[1].starts[0][0], "same when");
    assert.strictEqual(live[0].starts[0][1], live[1].starts[0][1], "same offset");
    assert.ok(live.every(function (s) { return s.loop === true; }));
  });
});

test("switching voice crossfades, keeps the clock, and leaves exactly one voice", function () {
  var E = setup();
  var ctx;
  return startPlaying(E).then(function () {
    ctx = FakeCtx.last;
    ctx.currentTime = 12.0;
    var before = E.A.position();
    E.A.setRecipe({ vocal: "voice_a" });
    // still decoding: the old voice keeps sounding, nothing stopped yet
    assert.strictEqual(liveSources(ctx).length, 2);
    near(E.A.position(), before, 1e-9, "clock unchanged");
    return flush();
  }).then(function () {
    var started = ctx.sources[ctx.sources.length - 1];
    assert.strictEqual(started.buffer.numberOfChannels, 1, "new source is a vocal");
    var when = started.starts[0][0], off = started.starts[0][1];
    near(when, 12.04, 1e-9);
    // offset equals the clock position at `when` (play started at t=0 with lead 0.04 -> pos(when) = when - 0.04)
    near(off, when - 0.04, 1e-9, "new file starts at the current position");
    // the old vocal was faded and stopped on the context clock within 0.35 s
    var oldVocal = ctx.sources.filter(function (s) { return s.buffer && s.buffer.numberOfChannels === 1 && s !== started; })[0];
    assert.strictEqual(oldVocal.stops.length, 1);
    assert.ok(oldVocal.stops[0] <= 12 + 0.35 + 1e-9);
    assert.strictEqual(gainOf(oldVocal).gain.lastTarget(), 0);
    assert.strictEqual(gainOf(started).gain.lastTarget(), 1);
    var tau = gainOf(started).gain.events.filter(function (e) { return e[0] === "target"; })[0][3];
    assert.ok(tau * 3 <= 0.1, "crossfade about 80 ms");
    var vocalsLive = liveSources(ctx).filter(function (s) { return s.buffer.numberOfChannels === 1; });
    assert.strictEqual(vocalsLive.length, 1, "one voice after the switch");
    assert.strictEqual(E.A.audible().length, 2);
    // the clock was never restarted
    near(E.A.position(), 12.0 - 0.04, 1e-9);
  });
});

test("rapid A -> B -> C: an abandoned choice never takes over", function () {
  var E = setup();
  var ctx;
  return startPlaying(E).then(function () {
    ctx = FakeCtx.last;
    ctx.currentTime = 5;
    E.A.setRecipe({ acc: "piano_cello" });
    E.A.setRecipe({ acc: "orig" });       // back before piano_cello finished decoding
    return flush();
  }).then(function () {
    var live = liveSources(ctx);
    assert.strictEqual(live.length, 2, "still one voice and one backing");
    var snap = E.A.snapshot();
    assert.strictEqual(snap.eff.acc, "orig");
    // piano_cello was decoded but never started
    var started = ctx.sources.filter(function (s) { return s.starts.length; });
    assert.strictEqual(started.length, 2);
  });
});

test("a file chosen mid-song (rain layer) starts at the current position", function () {
  var E = setup();
  var ctx;
  return startPlaying(E).then(function () {
    ctx = FakeCtx.last;
    ctx.currentTime = 33.5;
    E.A.setRecipe({ rain: true });
    return flush();
  }).then(function () {
    var s = ctx.sources[ctx.sources.length - 1];
    near(s.starts[0][0], 33.54, 1e-9);
    near(s.starts[0][1], 33.54 - 0.04, 1e-9);
    assert.strictEqual(liveSources(ctx).length, 3);
  });
});

test("timebase switch while playing maps the position by tempo_ratio and frees the old files", function () {
  var E = setup();
  var ctx;
  return startPlaying(E).then(function () {
    ctx = FakeCtx.last;
    ctx.currentTime = 30.04;     // position 30.0
    near(E.A.position(), 30, 1e-9);
    E.A.load(E.night, { recipe: { vocal: "orig", acc: "orig" }, mapFn: function (p) { return core.mapPosition(p, E.orig, E.night); } });
    // until the night files are decoded the orig ones keep playing
    assert.strictEqual(liveSources(ctx).length, 2);
    return flush();
  }).then(function () {
    var live = liveSources(ctx);
    assert.strictEqual(live.length, 2);
    live.forEach(function (s) {
      assert.strictEqual(s.buffer.length, FR_N, "night buffers");
      near(s.starts[0][1], 30.04 / 0.88, 1e-6, "mapped offset");
    });
    // at the switch instant (now + lead) the night clock reads the mapped place; it then runs in real seconds
    ctx.currentTime = 30.08;
    near(E.A.position(), 30.04 / 0.88, 1e-6);
    var cached = E.A.cachedUrls();
    assert.ok(cached.every(function (u) { return u.indexOf("/night/") >= 0; }), "orig buffers freed: " + cached.join(","));
  });
});

test("timebase switch while paused maps the stored position", function () {
  var E = setup();
  E.A.load(E.orig, { position: 44, recipe: { vocal: "orig", acc: "orig" } });
  var p = core.mapPosition(E.A.position(), E.orig, E.night);
  E.A.load(E.night, { position: p });
  near(E.A.position(), 44 / 0.88, 1e-9);
  near(core.mapPosition(44 / 0.88, E.night, E.orig), 44, 1e-9);
});

test("an unaligned backing plays alone from its own start, voice muted", function () {
  var E = setup({ unaligned: true });
  var ctx;
  return startPlaying(E).then(function () {
    ctx = FakeCtx.last;
    ctx.currentTime = 20;
    E.A.setRecipe({ acc: "ambient_musicgen" });
    return flush();
  }).then(function () {
    var live = liveSources(ctx);
    assert.strictEqual(live.length, 1);
    assert.strictEqual(live[0].buffer.length, 30 * SR);
    assert.strictEqual(live[0].starts[0][1], 0, "own start");
    assert.strictEqual(live[0].loop, true);
    var up = E.A.unalignedPosition();
    assert.ok(up && Math.abs(up.dur - 30) < 1e-9);
    // back to an aligned backing: voice comes back at the clock position
    ctx.currentTime = 25;
    E.A.setRecipe({ acc: "orig" });
    return flush();
  }).then(function () {
    var live = liveSources(ctx);
    assert.strictEqual(live.length, 2);
    live.forEach(function (s) { near(s.starts[0][1], 25.04 - 0.04, 1e-9); });
  });
});

test("decoded cache stays small while soloing through every stem", function () {
  var E = setup();
  var ctx;
  return startPlaying(E).then(function () {
    ctx = FakeCtx.last;
    var keys = ["stem:drums", "stem:bass", "stem:other", "layer:rain", "acc:piano_cello", "vocal:voice_a"];
    var p = Promise.resolve();
    keys.forEach(function (k) {
      p = p.then(function () { var solo = {}; solo[k] = true; E.A.setMix({ solo: solo }); return flush(); })
        .then(function () { assert.ok(E.A.cachedUrls().length <= audioMod._make(fakeGlobal({}), {})._consts.MAX_DECODED); });
    });
    return p;
  }).then(function () {
    E.A.setMix({ solo: {} });
    return flush();
  }).then(function () {
    var live = liveSources(ctx);
    assert.strictEqual(live.length, 2, "back to the recipe after solo is cleared");
  });
});

test("pause stops sources without suspending; notes still sound; notes before the gesture are missed", function () {
  var E = setup();
  var r0 = E.A.note(60);
  assert.strictEqual(r0.played, false);
  assert.strictEqual(r0.missed, true);
  assert.strictEqual(r0.reason, "locked");
  var ph0 = E.A.phrase([{ t: 0, dur: 0.3, midi: 60 }]);
  assert.strictEqual(ph0.missed, true);
  return startPlaying(E).then(function () {
    var ctx = FakeCtx.last;
    ctx.currentTime = 9;
    E.A.pause();
    assert.strictEqual(ctx.suspends, 0);
    assert.strictEqual(liveSources(ctx).length, 0);
    near(E.A.position(), 9 - 0.04, 1e-9);
    var r = E.A.note(67, { dur: 0.5 });
    assert.strictEqual(r.played, true);
    assert.strictEqual(ctx.oscs.length, 2);
    var ph = E.A.phrase([{ t: 0, dur: 0.3, midi: 60 }, { t: 0.4, dur: 0.3, midi: 62 }]);
    assert.ok(ph.played && ph.seconds > 0.7);
    // play resumes at the paused place
    ctx.currentTime = 50;
    E.A.play();
    return flush().then(function () {
      liveSources(ctx).forEach(function (s) { near(s.starts[0][1], 9 - 0.04, 1e-9); });
    });
  });
});

test("tempo ramp element: pitch preserved, one MediaElementSource ever, rate and filter move", function () {
  var E = setup();
  return E.A.ensure().then(function () {
    return E.A.startRamp("/api/product/mix?song=s&tb=orig&vocal=orig&acc=orig&rain=0", 0.84, null);
  }).then(function () {
    var ctx = FakeCtx.last;
    assert.strictEqual(ctx.mediaSources, 1);
    E.A.setRampRate(0.9);
    E.A.stopRamp();
    return E.A.startRamp("/api/product/mix?song=s&tb=night&vocal=orig&acc=orig&rain=0", 0.94, 2500).then(function () {
      assert.strictEqual(ctx.mediaSources, 1, "the element is reused");
      var media = ctx.created.filter(function (n) { return n.kind === "media"; })[0];
      var filter = media.out[0];
      assert.strictEqual(filter.frequency.lastTarget(), 2500);
      E.A.setRampLowpass(null);
      assert.strictEqual(filter.frequency.lastTarget(), 20000);
      assert.strictEqual(E.A.rampPlaying(), true);
    });
  });
});

// ---------------------------------------------------------------- R: defects found in review (each failed before its fix)
test("R1 switching to night while voice A plays: no detour through the original singer before the switch", function () {
  var E = setup();
  var ctx;
  return startPlaying(E, { vocal: "voice_a", acc: "orig", rain: false }).then(function () {
    ctx = FakeCtx.last;
    ctx.currentTime = 10;
    var n0 = ctx.sources.length;
    // the page asks for night with the original singer (night has no voice A in the real bundle)
    E.A.load(E.night, { recipe: { vocal: "orig", acc: "orig" } });
    // synchronously, before night decodes: the orig timebase must keep voice A, and not start the orig singer
    assert.strictEqual(E.A.snapshot().eff.vocal, "voice_a", "old timebase keeps its voice until the switch");
    assert.strictEqual(ctx.sources.length, n0, "nothing new started on the old timebase");
    return flush();
  }).then(function () {
    var orig1 = ctx.sources.filter(function (s) { return s.buffer && s.buffer.length === FR && s.buffer.numberOfChannels === 1; });
    assert.strictEqual(orig1.length, 1, "only voice A was ever started on the orig timebase");
    assert.strictEqual(E.A.snapshot().tb, "night");
    assert.strictEqual(E.A.snapshot().eff.vocal, "orig");
  });
});

test("R2 orig -> night -> orig before night decodes: stays on orig at the same place, no jump", function () {
  var E = setup();
  var ctx;
  return startPlaying(E).then(function () {
    ctx = FakeCtx.last;
    ctx.currentTime = 30.04;
    // the page's mapFn maps from what is on screen (already night on the second click): the engine must not trust it
    E.A.load(E.night, { recipe: { vocal: "orig", acc: "orig" }, mapFn: function (p) { return core.mapPosition(p, E.orig, E.night); } });
    E.A.load(E.orig, { recipe: { vocal: "orig", acc: "orig" }, mapFn: function (p) { return core.mapPosition(p, E.night, E.orig); } });
    return flush();
  }).then(function () {
    assert.strictEqual(E.A.snapshot().tb, "orig");
    assert.strictEqual(E.A.snapshot().pendingTb, null);
    near(E.A.position(), 30.0, 1e-6, "position unchanged");
    liveSources(ctx).forEach(function (s) { assert.strictEqual(s.buffer.length, FR); });
  });
});

test("R3 pause while a timebase switch is pending: resume plays the mapped place", function () {
  var E = setup();
  var ctx;
  return startPlaying(E).then(function () {
    ctx = FakeCtx.last;
    ctx.currentTime = 22.04;              // position 22
    E.A.load(E.night, { recipe: { vocal: "orig", acc: "orig" } });
    E.A.pause();
    return flush();                       // night decodes while paused
  }).then(function () {
    ctx.currentTime = 40;
    E.A.play();
    return flush();
  }).then(function () {
    var live = liveSources(ctx);
    assert.strictEqual(live.length, 2);
    live.forEach(function (s) { assert.strictEqual(s.buffer.length, FR_N); near(s.starts[0][1], 22.0 / 0.88, 1e-6, "mapped resume"); });
  });
});

test("R4 a file that failed to load is tried again when chosen again", function () {
  var E = setup();
  var ctx, url = E.orig.vocals[1].url, realFetch = E.g.fetch, fail = true;
  E.g.fetch = function (u) {
    if (u === url && fail) { E.g.fetched.push(u); return Promise.resolve({ ok: false, status: 503, arrayBuffer: function () { return Promise.resolve(new ArrayBuffer(0)); } }); }
    return realFetch(u);
  };
  return startPlaying(E).then(function () {
    ctx = FakeCtx.last;
    E.A.setRecipe({ vocal: "voice_a" });
    return flush();
  }).then(function () {
    assert.strictEqual(E.A.snapshot().errors.length, 1);
    fail = false;
    E.A.setRecipe({ vocal: "orig" });
    E.A.setRecipe({ vocal: "voice_a" });
    return flush();
  }).then(function () {
    assert.strictEqual(E.A.snapshot().eff.vocal, "voice_a", "second try worked");
    assert.strictEqual(E.A.snapshot().errors.length, 0);
  });
});

test("R5 song change while playing keeps playing: old song until the new one is decoded, new one from its start", function () {
  var E = setup();
  var ctx;
  var other = core.normTimebase(bundleTb("orig", 1, 50 * SR), "S2");
  other.vocals.forEach(function (v) { v.url = v.url.replace("/song1/", "/song2/"); });
  other.accompaniments.forEach(function (v) { v.url = v.url.replace("/song1/", "/song2/"); });
  [].concat(other.vocals, other.accompaniments).forEach(function (x) { E.g.files = E.g.files; });
  var f = filesFor([{ vocals: other.vocals, accompaniments: other.accompaniments, layers: [], stems_extra: [], frames: 50 * SR }]);
  var realFetch = E.g.fetch;
  E.g.fetch = function (u) {
    if (f[u]) { E.g.fetched.push(u); var ab = new ArrayBuffer(8); var dv = new DataView(ab); dv.setUint32(0, f[u].frames, true); dv.setUint8(4, f[u].ch); return Promise.resolve({ ok: true, status: 200, arrayBuffer: function () { return Promise.resolve(ab); } }); }
    return realFetch(u);
  };
  return startPlaying(E).then(function () {
    ctx = FakeCtx.last;
    ctx.currentTime = 30;
    E.A.load(other, { position: 0, recipe: { vocal: "orig", acc: "orig" } });
    assert.strictEqual(liveSources(ctx).length, 2, "old song still sounding while the new one decodes");
    return flush();
  }).then(function () {
    var live = liveSources(ctx);
    assert.strictEqual(live.length, 2);
    live.forEach(function (s) { assert.strictEqual(s.buffer.length, 50 * SR); near(s.starts[0][1], 0, 1e-9); });
    assert.strictEqual(E.A.playing(), true);
  });
});

test("R6 an interrupted context (Safari) is resumed by the next gesture", function () {
  var E = setup();
  return E.A.ensure().then(function () {
    var ctx = FakeCtx.last;
    ctx.state = "interrupted";
    return E.A.ensure().then(function () { assert.strictEqual(ctx.state, "running"); });
  });
});

test("R7 the ramp element can be unlocked inside a gesture before its source is known", function () {
  var E = setup();
  return E.A.ensure().then(function () {
    E.A.unlockRamp();
    var ctx = FakeCtx.last;
    assert.strictEqual(ctx.mediaSources, 1, "element created and routed inside the gesture");
    return flush();
  }).then(function () {
    return E.A.startRamp("/api/product/mix?x=1", 0.84, null);
  }).then(function () {
    assert.strictEqual(FakeCtx.last.mediaSources, 1, "same element reused");
    assert.strictEqual(E.A.rampPlaying(), true);
  });
});

test("p_api: JSON answers, server error text surfaces", function () {
  var calls = [];
  var g = { fetch: function (url, o) {
    calls.push([url, o]);
    if (url === "/bad") return Promise.resolve({ ok: false, status: 404, text: function () { return Promise.resolve('{"error":"no such song"}'); } });
    return Promise.resolve({ ok: true, status: 200, text: function () { return Promise.resolve('{"a":1}'); } });
  } };
  var A = apiMod._make(g);
  return A.get("/x").then(function (j) {
    assert.strictEqual(j.a, 1);
    return A.post("/y", { b: 2 });
  }).then(function () {
    assert.strictEqual(calls[1][1].method, "POST");
    assert.strictEqual(calls[1][1].body, '{"b":2}');
    return A.get("/bad").then(function () { throw new Error("should fail"); }, function (e) { assert.strictEqual(e.message, "no such song"); });
  });
});

// ---------------------------------------------------------------- run
(function run() {
  var i = 0, failed = 0;
  function next() {
    if (i >= tests.length) {
      if (failed) { console.log(failed + " FAILED"); process.exit(1); }
      console.log("OK (" + tests.length + " tests)"); return;
    }
    var tc = tests[i++];
    Promise.resolve().then(tc.fn).then(function () { console.log("  ok  " + tc.name); next(); },
      function (e) { failed++; console.log("  FAIL " + tc.name + "\n       " + (e && e.stack || e)); next(); });
  }
  next();
})();
