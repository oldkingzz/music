/* Node tests for web/v1/v1_api.js and web/v1/v1_audio.js.
 * Run: node host/tests/v1_audio_test.js   (prints OK, exit 0; non-zero on failure)
 * Uses a small fake AudioContext / nodes / fetch that record calls; currentTime is set by the test.
 */
"use strict";
var path = require("path");
var cp = require("child_process");
var assert = require("assert");

var WEB = path.join(__dirname, "..", "duet_host", "web", "v1");
var API_JS = path.join(WEB, "v1_api.js");
var AUDIO_JS = path.join(WEB, "v1_audio.js");
var STEMS = ["melody", "harmony", "chords", "bass", "source", "air"];

var tests = [];
function test(name, fn) { tests.push({ name: name, fn: fn }); }

// ---------------- fakes ----------------

function FakeParam(v) {
  this.value = v; this.events = [];
}
FakeParam.prototype.setValueAtTime = function (v, t) { this.events.push(["set", v, t]); this.value = v; };
FakeParam.prototype.linearRampToValueAtTime = function (v, t) { this.events.push(["lin", v, t]); this.value = v; };
FakeParam.prototype.exponentialRampToValueAtTime = function (v, t) { this.events.push(["exp", v, t]); this.value = v; };
FakeParam.prototype.setTargetAtTime = function (v, t, c) { this.events.push(["target", v, t, c]); this.value = v; };
FakeParam.prototype.cancelScheduledValues = function (t) { this.events.push(["cancel", t]); };
FakeParam.prototype.last = function () {
  for (var i = this.events.length - 1; i >= 0; i--) if (this.events[i][0] !== "cancel") return this.events[i];
  return null;
};

function FakeNode(ctx, kind) {
  this.ctx = ctx; this.kind = kind; this.out = []; this.disconnected = false;
  ctx.created.push(this);
}
FakeNode.prototype.connect = function (n) { this.out.push(n); return n; };
FakeNode.prototype.disconnect = function () { this.disconnected = true; this.out = []; };

function FakeBuffer(ch, len, sr) {
  this.numberOfChannels = ch; this.length = len; this.sampleRate = sr; this.duration = len / sr;
  this._d = []; for (var i = 0; i < ch; i++) this._d.push(new Float32Array(len));
}
FakeBuffer.prototype.getChannelData = function (i) { return this._d[i]; };

function FakeCtx(opts) {
  FakeCtx.instances.push(this);
  this.created = []; this.currentTime = 0; this.sampleRate = 48000; this.state = "suspended";
  this.destination = { kind: "destination" };
  this.sources = []; this.oscs = [];
}
FakeCtx.instances = [];
FakeCtx.prototype.resume = function () { this.state = "running"; return Promise.resolve(); };
FakeCtx.prototype.createGain = function () { var n = new FakeNode(this, "gain"); n.gain = new FakeParam(1); return n; };
FakeCtx.prototype.createBiquadFilter = function () {
  var n = new FakeNode(this, "biquad"); n.type = "lowpass"; n.frequency = new FakeParam(350); n.Q = new FakeParam(1); return n;
};
FakeCtx.prototype.createDynamicsCompressor = function () {
  var n = new FakeNode(this, "comp");
  ["threshold", "knee", "ratio", "attack", "release"].forEach(function (k) { n[k] = new FakeParam(0); });
  return n;
};
FakeCtx.prototype.createConvolver = function () { var n = new FakeNode(this, "conv"); n.buffer = null; return n; };
FakeCtx.prototype.createAnalyser = function () {
  var n = new FakeNode(this, "analyser"); n.fftSize = 2048; n.smoothingTimeConstant = 0.8;
  Object.defineProperty(n, "frequencyBinCount", { get: function () { return n.fftSize / 2; } });
  n.getByteFrequencyData = function (a) { for (var i = 0; i < a.length; i++) a[i] = i % 256; };
  n.getFloatTimeDomainData = function (a) { for (var i = 0; i < a.length; i++) a[i] = (i % 2 ? 0.5 : -0.5); };
  return n;
};
FakeCtx.prototype.createBuffer = function (ch, len, sr) { return new FakeBuffer(ch, len, sr); };
FakeCtx.prototype.createBufferSource = function () {
  var n = new FakeNode(this, "source"); var self = this;
  n.buffer = null; n.loop = false; n.loopStart = 0; n.loopEnd = 0; n.starts = []; n.stops = [];
  n.start = function (when, off) { n.starts.push([when, off]); };
  n.stop = function (when) { n.stops.push(when); };
  self.sources.push(n);
  return n;
};
FakeCtx.prototype.createOscillator = function () {
  var n = new FakeNode(this, "osc");
  n.frequency = new FakeParam(440); n.detune = new FakeParam(0); n.type = "sine"; n.starts = []; n.stops = [];
  n.start = function (t) { n.starts.push(t); };
  n.stop = function (t) { n.stops.push(t); };
  n.setPeriodicWave = function (w) { n.wave = w; n.type = "custom"; };
  this.oscs.push(n);
  return n;
};
FakeCtx.prototype.createPeriodicWave = function (re, im) { return { real: re, imag: im }; };
// Decode the WAVs our fake server serves: length from the data chunk.
FakeCtx.prototype.decodeAudioData = function (ab) {
  var dv = new DataView(ab);
  var sr = dv.getUint32(24, true);
  var n = dv.getUint32(40, true) / 2;
  var b = new FakeBuffer(1, n, sr);
  for (var i = 0; i < n; i++) b._d[0][i] = dv.getInt16(44 + 2 * i, true) / 32768;
  return Promise.resolve(b);
};

function makeEnv(opts) {
  opts = opts || {};
  var requests = [];
  var g = {
    console: { error: function () {} },
    AudioContext: function (o) { return new FakeCtx(o); },
    fetch: function (url, init) {
      requests.push({ url: url, init: init });
      if (opts.fetch) return opts.fetch(url, init);
      return Promise.reject(new Error("no fake fetch route"));
    }
  };
  g._requests = requests;
  return g;
}

function resp(status, bodyText, ab) {
  return Promise.resolve({
    ok: status >= 200 && status < 300, status: status, statusText: "",
    text: function () { return Promise.resolve(bodyText || ""); },
    arrayBuffer: function () { return Promise.resolve(ab); }
  });
}

var api0 = require(API_JS);
var audio0 = require(AUDIO_JS);
var encodeWav = audio0.encodeWav;

// Stem server: WAV of `seconds` at 8000 Hz (a ramp, to check padding / decode), optionally per-stem length.
function stemServer(seconds, perStem) {
  return function (url) {
    var m = /stem=([a-z]+)/.exec(url);
    var stem = m ? m[1] : "?";
    var sec = perStem && perStem[stem] !== undefined ? perStem[stem] : seconds;
    var n = Math.round(sec * 8000);
    var f = new Float32Array(n);
    for (var i = 0; i < n; i++) f[i] = 0.1;
    return resp(200, "", encodeWav(f, 8000));
  };
}

function setup(seconds, perStem) {
  FakeCtx.instances = [];
  var g = makeEnv({ fetch: stemServer(seconds, perStem) });
  var api = api0._make(g);
  var audio = audio0._make(g, api);
  return { g: g, api: api, audio: audio };
}

function render(id, dur) { return { render_id: id, duration: dur, stems: STEMS.slice() }; }

// ---------------- tests ----------------

test("node --check on both files", function () {
  [API_JS, AUDIO_JS].forEach(function (f) {
    cp.execFileSync(process.execPath, ["--check", f], { stdio: "pipe" });
  });
});

test("browser-style globals are installed", function () {
  assert.ok(globalThis.DuetV1 && globalThis.DuetV1.api && globalThis.DuetV1.audio);
  ["get", "post", "upload", "stemUrl", "fail", "onError"].forEach(function (k) {
    assert.strictEqual(typeof globalThis.DuetV1.api[k], "function", k);
  });
  ["ensure", "ready", "load", "play", "stop", "isPlaying", "position", "duration", "setLoop", "queueNext",
    "setMute", "setSolo", "getMix", "setGain", "setLive", "spectrum", "level", "stemLevel", "keyDown", "keyUp",
    "recordStart", "recordStop", "on"].forEach(function (k) {
    assert.strictEqual(typeof globalThis.DuetV1.audio[k], "function", k);
  });
});

test("encodeWav header fields, samples and round trip", function () {
  var x = new Float32Array([0, 0.5, -0.5, 1, -1, 2, -2, 0.25]);
  var ab = encodeWav(x, 22050);
  var dv = new DataView(ab);
  function s(o, n) { var r = ""; for (var i = 0; i < n; i++) r += String.fromCharCode(dv.getUint8(o + i)); return r; }
  assert.strictEqual(ab.byteLength, 44 + 2 * x.length);
  assert.strictEqual(s(0, 4), "RIFF");
  assert.strictEqual(dv.getUint32(4, true), 36 + 2 * x.length);
  assert.strictEqual(s(8, 4), "WAVE");
  assert.strictEqual(s(12, 4), "fmt ");
  assert.strictEqual(dv.getUint32(16, true), 16);
  assert.strictEqual(dv.getUint16(20, true), 1);
  assert.strictEqual(dv.getUint16(22, true), 1);
  assert.strictEqual(dv.getUint32(24, true), 22050);
  assert.strictEqual(dv.getUint32(28, true), 44100);
  assert.strictEqual(dv.getUint16(32, true), 2);
  assert.strictEqual(dv.getUint16(34, true), 16);
  assert.strictEqual(s(36, 4), "data");
  assert.strictEqual(dv.getUint32(40, true), 2 * x.length);
  var want = [0, 16384, -16384, 32767, -32768, 32767, -32768, 8192];
  for (var i = 0; i < x.length; i++) assert.strictEqual(dv.getInt16(44 + 2 * i, true), want[i], "sample " + i);
  // round trip through the fake decoder (which parses the same format)
  return new FakeCtx().decodeAudioData(ab).then(function (b) {
    assert.strictEqual(b.sampleRate, 22050);
    assert.strictEqual(b.length, x.length);
    for (var i = 0; i < 5; i++) assert.ok(Math.abs(b.getChannelData(0)[i] - x[i]) < 1e-4, "rt " + i);
  });
});

test("nothing touches AudioContext before ensure()", function () {
  FakeCtx.instances = [];
  var touched = 0;
  var g = makeEnv({ fetch: stemServer(1) });
  var AC = g.AudioContext;
  g.AudioContext = function (o) { touched++; return AC(o); };
  var api = api0._make(g);
  var audio = audio0._make(g, api);
  audio.setMute("bass", true); audio.setSolo("melody"); audio.setSolo(null); audio.setGain("air", 0.5);
  audio.setLive({ warmth: 0.7, space: 0.4 }); audio.setLoop(true);
  assert.strictEqual(audio.ready(), false);
  assert.strictEqual(audio.position(), 0);
  assert.strictEqual(audio.level(), 0);
  assert.strictEqual(audio.spectrum().length, 64);
  audio.keyUp(60);
  return audio.load(render("r0", 1)).then(function () {
    assert.strictEqual(touched, 0, "AudioContext constructed before ensure()");
    assert.strictEqual(FakeCtx.instances.length, 0);
    return audio.ensure();
  }).then(function () {
    assert.strictEqual(touched, 1);
    assert.strictEqual(audio.ready(), true);
    assert.strictEqual(audio.duration(), 1, "decoded on ensure()");
    var ctx = audio._.ctx();
    // pre-ensure mix and live settings were applied at graph build
    var gains = ctx.created.filter(function (n) { return n.kind === "gain"; });
    assert.ok(gains.length >= 6);
  });
});

test("load requests the six stem URLs", function () {
  var e = setup(2);
  return e.audio.ensure().then(function () { return e.audio.load(render("abc123", 2)); }).then(function () {
    var urls = e.g._requests.map(function (r) { return r.url; });
    assert.deepStrictEqual(urls, STEMS.map(function (s) { return "/api/v1/stem?render=abc123&stem=" + s; }));
    assert.strictEqual(e.audio.duration(), 2);
  });
});

test("play starts six sources with the identical start time", function () {
  var e = setup(2);
  return e.audio.ensure().then(function () { return e.audio.load(render("r1", 2)); }).then(function () {
    var ctx = e.audio._.ctx();
    ctx.currentTime = 3.21;
    e.audio.play(0);
    assert.strictEqual(ctx.sources.length, 6);
    var t = ctx.sources[0].starts[0][0];
    assert.ok(Math.abs(t - 3.26) < 1e-9);
    ctx.sources.forEach(function (s, i) {
      assert.strictEqual(s.starts.length, 1);
      assert.strictEqual(s.starts[0][0], t, "start time of " + STEMS[i]);
      assert.strictEqual(s.starts[0][1], 0);
    });
    // each source feeds its own stem gain
    var outs = ctx.sources.map(function (s) { return s.out[0]; });
    assert.strictEqual(new Set(outs).size, 6);
    assert.ok(e.audio.isPlaying());
    e.audio.stop();
    assert.ok(!e.audio.isPlaying());
    ctx.sources.forEach(function (s) { assert.ok(s.stops.length >= 1); });
  });
});

test("mute / solo / un-solo set the right gains with 15 ms ramps", function () {
  var e = setup(1);
  return e.audio.ensure().then(function () {
    var ctx = e.audio._.ctx();
    // the six stem gains are the gains the analysers hang off
    var an = ctx.created.filter(function (n) { return n.kind === "analyser" && n.fftSize === 256; });
    assert.strictEqual(an.length, 6);
    var stemGains = ctx.created.filter(function (n) { return n.kind === "gain" && n.out.some(function (o) { return an.indexOf(o) >= 0; }); });
    assert.strictEqual(stemGains.length, 6);
    function vals() { return stemGains.map(function (gn) { var l = gn.gain.last(); return l ? l[1] : gn.gain.value; }); }
    ctx.currentTime = 1;
    e.audio.setMute("bass", true);
    assert.deepStrictEqual(vals(), [1, 1, 1, 0, 1, 1]);
    var l = stemGains[3].gain.last();
    assert.strictEqual(l[0], "lin"); assert.ok(Math.abs(l[2] - 1.015) < 1e-9, "15 ms ramp");
    e.audio.setSolo("harmony");
    assert.deepStrictEqual(vals(), [0, 1, 0, 0, 0, 0]);
    assert.strictEqual(e.audio.getMix().harmony.solo, true);
    e.audio.setSolo(null);
    assert.deepStrictEqual(vals(), [1, 1, 1, 0, 1, 1], "un-solo restores previous mutes");
    e.audio.setGain("air", 0.4);
    assert.ok(Math.abs(vals()[5] - 0.4) < 1e-9);
    var m = e.audio.getMix();
    assert.strictEqual(m.bass.mute, true); assert.strictEqual(m.melody.solo, false);
    assert.ok(Math.abs(m.air.gain - 0.4) < 1e-9);
  });
});

test("position advances with the clock and wraps in loop mode; ended fires without loop", function () {
  var e = setup(2);
  var ev = [];
  e.audio.on("loop", function () { ev.push("loop"); });
  e.audio.on("ended", function () { ev.push("ended"); });
  return e.audio.ensure().then(function () { return e.audio.load(render("r2", 2)); }).then(function () {
    var ctx = e.audio._.ctx();
    ctx.currentTime = 10;
    e.audio.play(0);                         // starts at 10.05
    ctx.currentTime = 10.55;
    assert.ok(Math.abs(e.audio.position() - 0.5) < 1e-9);
    ctx.currentTime = 11.55;
    assert.ok(Math.abs(e.audio.position() - 1.5) < 1e-9);
    e.audio.setLoop(true);
    ctx.sources.forEach(function (s) { assert.strictEqual(s.loop, true); assert.strictEqual(s.loopEnd, 2); assert.strictEqual(s.loopStart, 0); });
    ctx.currentTime = 12.55;                 // 2.5 s in -> 0.5 into pass 2
    assert.ok(Math.abs(e.audio.position() - 0.5) < 1e-9, "wrapped: " + e.audio.position());
    assert.deepStrictEqual(ev, ["loop"]);
    e.audio.setLoop(false);
    ctx.currentTime = 14.2;
    assert.strictEqual(e.audio.position(), 0);
    assert.deepStrictEqual(ev, ["loop", "ended"]);
    assert.ok(!e.audio.isPlaying());
    // play with an offset
    ctx.currentTime = 20;
    e.audio.play(1.25);
    ctx.sources.slice(-6).forEach(function (s) { assert.deepStrictEqual(s.starts[0], [20.05, 1.25]); });
    ctx.currentTime = 20.30;
    assert.ok(Math.abs(e.audio.position() - 1.5) < 1e-9);
  });
});

test("padding: shorter stems are padded so loop points are identical", function () {
  var e = setup(2, { air: 1.5 });
  return e.audio.ensure().then(function () { return e.audio.load(render("rp", 2)); }).then(function () {
    var ctx = e.audio._.ctx();
    e.audio.setLoop(true);
    e.audio.play(0);
    var lens = ctx.sources.map(function (s) { return s.buffer.length; });
    assert.deepStrictEqual(lens, [16000, 16000, 16000, 16000, 16000, 16000]);
  });
});

test("queueNext schedules the next six at current start + duration and fires swap", function () {
  var e = setup(2);
  var swaps = [];
  e.audio.on("swap", function (r) { swaps.push(r.render_id); });
  var ctx;
  return e.audio.ensure().then(function () { return e.audio.load(render("A", 2)); }).then(function () {
    ctx = e.audio._.ctx();
    ctx.currentTime = 5;
    e.audio.setLoop(true);
    e.audio.play(0);                          // start 5.05, boundary 7.05
    ctx.currentTime = 5.5;
    return e.audio.queueNext(render("B", 2));
  }).then(function () {
    var cur = ctx.sources.slice(0, 6), nxt = ctx.sources.slice(6, 12);
    assert.strictEqual(nxt.length, 6);
    var at = cur[0].starts[0][0] + 2;
    nxt.forEach(function (s) { assert.strictEqual(s.starts[0][0], at); assert.strictEqual(s.starts[0][1], 0); assert.strictEqual(s.loop, true); });
    cur.forEach(function (s) { assert.strictEqual(s.stops[s.stops.length - 1], at, "current stops at boundary"); });
    assert.deepStrictEqual(swaps, []);
    ctx.currentTime = 7.0;
    e.audio.position();
    assert.deepStrictEqual(swaps, []);
    ctx.currentTime = 7.15;
    assert.ok(Math.abs(e.audio.position() - 0.1) < 1e-9);
    assert.deepStrictEqual(swaps, ["B"]);
    // late load: boundary too close -> keep looping one more pass
    ctx.currentTime = 9.0;                    // pass of B started 7.05, boundary 9.05 is < margin away
    return e.audio.queueNext(render("C", 2)).then(function () {
      var c = ctx.sources.slice(12, 18);
      c.forEach(function (s) { assert.ok(Math.abs(s.starts[0][0] - 11.05) < 1e-9, "one more pass: " + s.starts[0][0]); });
      ctx.currentTime = 9.2;
      e.audio.position();
      assert.deepStrictEqual(swaps, ["B"]);
      ctx.currentTime = 11.1;
      e.audio.position();
      assert.deepStrictEqual(swaps, ["B", "C"]);
    });
  });
});

test("queueNext: swap still fires when the clock jumps past the boundary (no intermediate tick)", function () {
  var e = setup(2);
  var swaps = [];
  e.audio.on("swap", function (r) { swaps.push(r.render_id); });
  var ctx;
  return e.audio.ensure().then(function () { return e.audio.load(render("A", 2)); }).then(function () {
    ctx = e.audio._.ctx();
    ctx.currentTime = 7.0;
    e.audio.setLoop(true);
    e.audio.play(0);                          // start 7.05, boundaries 9.05, 11.05
    ctx.currentTime = 9.0;                    // too late for 9.05 -> scheduled at 11.05
    return e.audio.queueNext(render("C", 2));
  }).then(function () {
    assert.ok(Math.abs(e.audio._.queuedAt() - 11.05) < 1e-9);
    ctx.currentTime = 11.15;                  // jump straight past the boundary
    assert.ok(Math.abs(e.audio.position() - 0.1) < 1e-9, "pos " + e.audio.position());
    assert.deepStrictEqual(swaps, ["C"]);
    ctx.currentTime = 30.15;                  // long jump while looping C (tab asleep)
    assert.ok(Math.abs(e.audio.position() - 1.1) < 1e-6, "pos " + e.audio.position());   // (30.15 - 11.05) mod 2
  });
});

test("position subtracts the output latency (fallback baseLatency, then 0), never negative", function () {
  var e = setup(2);
  return e.audio.ensure().then(function () { return e.audio.load(render("lat", 2)); }).then(function () {
    var ctx = e.audio._.ctx();
    assert.strictEqual(e.audio._.latency(), 0, "no latency fields -> 0");
    ctx.currentTime = 10;
    e.audio.play(0);                         // starts at 10.05
    ctx.outputLatency = 0.2;
    ctx.currentTime = 10.10;                 // 50 ms in, but 200 ms are still on the way to the ears
    assert.strictEqual(e.audio.position(), 0, "clamped at 0");
    ctx.currentTime = 11.05;
    assert.ok(Math.abs(e.audio.position() - 0.8) < 1e-9, "1.0 s played, 0.8 s heard: " + e.audio.position());
    ctx.outputLatency = undefined; ctx.baseLatency = 0.01;
    assert.ok(Math.abs(e.audio.position() - 0.99) < 1e-9, "baseLatency fallback");
    ctx.baseLatency = NaN; ctx.outputLatency = NaN;
    assert.ok(Math.abs(e.audio.position() - 1.0) < 1e-9, "NaN -> 0");
    // looping: just after a boundary the ears still hear the end of the previous pass
    ctx.outputLatency = 0.2;
    e.audio.setLoop(true);
    ctx.currentTime = 12.10;                 // 0.05 s into pass 2 by the clock
    assert.ok(Math.abs(e.audio.position() - 1.85) < 1e-9, "previous pass end: " + e.audio.position());
    var inf = e.audio.info();
    assert.strictEqual(inf.state, "running"); assert.strictEqual(inf.sampleRate, 48000); assert.strictEqual(inf.outputLatency, 0.2);
  });
});

test("the recorder worklet module is added once per context, not once per recording", function () {
  var e = setup(1);
  var adds = 0;
  function Port() { this.onmessage = null; }
  e.g.AudioWorkletNode = function (ctx, name) { this.port = new Port(); this.connect = function () {}; this.disconnect = function () {}; };
  e.g.Blob = function () {}; e.g.URL = { createObjectURL: function () { return "blob:x"; } };
  e.g.navigator = { mediaDevices: { getUserMedia: function () { return Promise.resolve({ getTracks: function () { return [{ stop: function () {} }]; } }); } } };
  return e.audio.ensure().then(function () {
    var ctx = e.audio._.ctx();
    ctx.audioWorklet = { addModule: function () { adds++; return Promise.resolve(); } };
    ctx.createMediaStreamSource = function () { return new FakeNode(ctx, "micsrc"); };
    return e.audio.recordStart();
  }).then(function () { return e.audio.recordStop(); })
    .then(function () { return e.audio.recordStart(); })
    .then(function () { return e.audio.recordStop(); })
    .then(function () { assert.strictEqual(adds, 1, "addModule calls: " + adds); });
});

test("stale load does not override a newer one", function () {
  var e = setup(1);
  var slow = [];
  var base = stemServer(1);
  e.g.fetch = function (url) {
    if (url.indexOf("render=old") >= 0) {
      return new Promise(function (res) { slow.push(function () { res(base(url)); }); });
    }
    return base(url);
  };
  return e.audio.ensure().then(function () {
    var pOld = e.audio.load(render("old", 1));
    return e.audio.load(render("new", 1)).then(function () {
      var ctx = e.audio._.ctx();
      e.audio.play(0);
      var buf = ctx.sources[0].buffer;
      slow.forEach(function (f) { f(); });
      return pOld.then(function () {
        e.audio.play(0);
        assert.strictEqual(ctx.sources[ctx.sources.length - 1].buffer.length, buf.length);
        assert.ok(e.audio.isPlaying(), "old load finishing late did not stop the new one");
      });
    });
  });
});

test("keyDown without a context creates one itself (a key press is a user gesture)", function () {
  var e = setup(1);
  assert.strictEqual(FakeCtx.instances.length, 0);
  assert.ok(e.audio.keyDown(62, [], "v1"));
  assert.strictEqual(FakeCtx.instances.length, 1);
  assert.strictEqual(e.audio._.voiceCount(), 1);
  e.audio.keyUp(62);
  assert.strictEqual(e.audio._.voiceCount(), 0);
});

test("recordStop during the permission prompt still stops the stream", function () {
  var e = setup(1);
  var stopped = 0, grant = null;
  e.g.navigator = { mediaDevices: { getUserMedia: function () {
    return new Promise(function (res) { grant = res; });
  } } };
  return e.audio.ensure().then(function () {
    var ctx = e.audio._.ctx();
    ctx.createMediaStreamSource = function () { return new FakeNode(ctx, "micsrc"); };
    ctx.createScriptProcessor = function () { return new FakeNode(ctx, "sp"); };
    var p = e.audio.recordStart();
    return new Promise(function (r) { setTimeout(r, 0); }).then(function () {
      return e.audio.recordStop();
    }).then(function () {
      grant({ getTracks: function () { return [{ stop: function () { stopped++; } }]; } });
      return p.then(function () { throw new Error("should reject"); }, function (err) {
        assert.ok(/cancel/.test(err.message));
        assert.strictEqual(stopped, 1);
      });
    });
  });
});

test("keyDown / keyUp create and release voices; polyphony cap 16", function () {
  var e = setup(1);
  return e.audio.ensure().then(function () {
    var ctx = e.audio._.ctx();
    ctx.currentTime = 1;
    assert.ok(e.audio.keyDown(60, [57], "cdr061"));
    assert.strictEqual(e.audio._.voiceCount(), 2);
    assert.strictEqual(ctx.oscs.length, 2);
    assert.strictEqual(ctx.oscs[0].type, "custom");
    assert.ok(Math.abs(ctx.oscs[0].frequency.value - 261.6256) < 0.01);
    assert.ok(Math.abs(ctx.oscs[1].frequency.value - 220) < 1e-6);
    assert.strictEqual(e.audio.keyDown(60, [57], "cdr061"), false, "auto-repeat ignored");
    e.audio.keyUp(60);
    assert.strictEqual(e.audio._.voiceCount(), 0);
    ctx.oscs.forEach(function (o) { assert.strictEqual(o.stops.length, 1); });
    // warm voice: 3 oscillators per note, 400 ms release
    var before = ctx.oscs.length;
    e.audio.keyDown(64, [60, 55], "v1");
    assert.strictEqual(ctx.oscs.length - before, 9);
    assert.strictEqual(e.audio._.voiceCount(), 3);
    ctx.currentTime = 2;
    e.audio.keyUp(64);
    var last = ctx.oscs.slice(before);
    last.forEach(function (o) { assert.ok(Math.abs(o.stops[0] - 2.45) < 1e-9); });
    // cap
    for (var m = 40; m < 50; m++) e.audio.keyDown(m, [m - 3], "cdr061");   // 20 notes requested
    assert.strictEqual(e.audio._.voiceCount(), 16);
    // the oldest (40, 37, 41, 38) were stolen
    var stolen = ctx.oscs.filter(function (o) { return o.stops.length && o.stops[0] < 2.2 && o.starts[0] === 2; });
    assert.strictEqual(stolen.length, 4);
    e.audio.stop();
    assert.strictEqual(e.audio._.voiceCount(), 0);
  });
});

test("spectrum is 64 bands, level and stemLevel are 0..1", function () {
  var e = setup(1);
  return e.audio.ensure().then(function () {
    var s = e.audio.spectrum();
    assert.ok(s instanceof Uint8Array); assert.strictEqual(s.length, 64);
    assert.ok(s[63] > 0);
    assert.ok(Math.abs(e.audio.level() - 0.5) < 1e-6);
    assert.ok(Math.abs(e.audio.stemLevel("bass") - 0.5) < 1e-6);
    var edges = e.audio._.bandEdges(1024, 48000, 2048, 40, 16000);
    for (var i = 1; i < edges.length; i++) assert.ok(edges[i] > edges[i - 1]);
    e.audio.setLive({ warmth: 1, space: 0.5 });
    assert.ok(Math.abs(e.audio._.warmthToCutoff(0) - 20000) < 1e-6);
    assert.ok(e.audio._.warmthToCutoff(1) < 2000);
  });
});

test("recordStart / recordStop with a fake mic (ScriptProcessor path)", function () {
  var e = setup(1);
  var stopped = 0;
  var proc = null;
  e.g.navigator = { mediaDevices: { getUserMedia: function (c) {
    assert.strictEqual(c.video, false); assert.ok(c.audio);
    return Promise.resolve({ getTracks: function () { return [{ stop: function () { stopped++; } }]; } });
  } } };
  return e.audio.ensure().then(function () {
    var ctx = e.audio._.ctx();
    ctx.createMediaStreamSource = function () { return new FakeNode(ctx, "micsrc"); };
    ctx.createScriptProcessor = function () { proc = new FakeNode(ctx, "sp"); return proc; };
    return e.audio.recordStart();
  }).then(function () {
    var chunk = new Float32Array(4096).fill(0.25);
    for (var i = 0; i < 3; i++) proc.onaudioprocess({ inputBuffer: { getChannelData: function () { return chunk; } } });
    return e.audio.recordStop();
  }).then(function (r) {
    assert.ok(/^mic-.*\.wav$/.test(r.name));
    var dv = new DataView(r.bytes);
    assert.strictEqual(dv.getUint32(24, true), 48000);
    assert.strictEqual(dv.getUint32(40, true), 3 * 4096 * 2);
    assert.strictEqual(dv.getInt16(44, true), Math.round(0.25 * 32767));
    assert.strictEqual(stopped, 1, "tracks stopped");
    assert.ok(proc.disconnected);
  });
});

test("api.post rejects with the server error text on a 500", function () {
  var g = makeEnv({ fetch: function () { return resp(500, JSON.stringify({ error: "render exploded" })); } });
  var api = api0._make(g);
  return api.post("/api/v1/render", { a: 1 }).then(function () { throw new Error("should reject"); }, function (e) {
    assert.strictEqual(e.message, "render exploded");
    assert.strictEqual(e.status, 500);
    assert.strictEqual(g._requests[0].init.method, "POST");
    assert.strictEqual(g._requests[0].init.body, JSON.stringify({ a: 1 }));
  });
});

test("api.get / upload / stemUrl", function () {
  var g = makeEnv({ fetch: function () { return resp(200, JSON.stringify({ ok: 1 })); } });
  var api = api0._make(g);
  assert.strictEqual(api.stemUrl("r 1", "bass"), "/api/v1/stem?render=r%201&stem=bass");
  return api.get("/api/v1/info").then(function (j) {
    assert.deepStrictEqual(j, { ok: 1 });
    var bytes = new ArrayBuffer(8);
    return api.upload("my song.wav", bytes);
  }).then(function () {
    var r = g._requests[1];
    assert.strictEqual(r.url, "/api/v1/upload?name=my%20song.wav");
    assert.strictEqual(r.init.headers["Content-Type"], "application/octet-stream");
    var file = { name: "x.mp3" };
    return api.upload(file);
  }).then(function () {
    assert.strictEqual(g._requests[2].url, "/api/v1/upload?name=x.mp3");
    assert.strictEqual(g._requests[2].init.body.name, "x.mp3");
  });
});

test("fail shows a banner, posts clientlog, and does not recurse when clientlog fails", function () {
  var els = {};
  function el(tag) {
    return { tag: tag, style: {}, children: [], textContent: "", id: "",
      setAttribute: function () {}, appendChild: function (c) { this.children.push(c); if (c.id) els[c.id] = c; } };
  }
  var body = el("body");
  var calls = 0;
  var g = makeEnv({ fetch: function (url) { calls++; throw new Error("network down"); } });
  g.document = { body: body, createElement: el, getElementById: function (id) { return els[id] || null; } };
  var api = api0._make(g);
  var seen = [];
  // a listener that itself calls fail() must not recurse
  api.onError(function (err, where) { seen.push(where); api.fail("again", "nested"); });
  api.fail(new Error("boom"), "test");
  assert.strictEqual(calls, 1, "one clientlog attempt");
  assert.deepStrictEqual(seen, ["test"]);
  var b = els["v1-error"];
  assert.ok(b, "banner created");
  // the person reads a plain sentence; the [where] tag and the raw text only go to the client log
  assert.strictEqual(b.children[0].textContent, "出错了：页面这一步没做完。可以再试一次。");
  assert.ok(!/\[test\]|boom/.test(b.children[0].textContent), "no tag / raw text on screen");
  assert.strictEqual(b.children[1].tag, "button");
  assert.strictEqual(b.children[1].textContent, "关闭");
  api.setLang("en");
  var e500 = new Error("Traceback: KeyError 'render'"); e500.status = 500;
  api.fail(e500, "ui.render");
  assert.strictEqual(b.children[0].textContent, "Something went wrong: the local service could not finish this step. You can try again.");
  assert.strictEqual(b.children[1].textContent, "Dismiss");
  api.fail(new TypeError("Failed to fetch"), "ui.info");
  assert.ok(/cannot be reached/.test(b.children[0].textContent), b.children[0].textContent);
  var big = new Error("413"); big.status = 413; api.setLang("zh"); api.fail(big, "ui.open");
  assert.strictEqual(b.children[0].textContent, "出错了：文件太大。可以再试一次。");
  b.children[1].onclick();
  assert.strictEqual(b.style.display, "none");
  // async rejection of clientlog is swallowed too
  var g2 = makeEnv({ fetch: function () { return Promise.reject(new Error("500")); } });
  var api2 = api0._make(g2);
  api2.fail("x", "y");
  api2.fail("x2", "y2");
  assert.strictEqual(g2._requests.length, 2);
  assert.strictEqual(g2._requests[0].url, "/api/v1/clientlog");
  assert.ok(JSON.parse(g2._requests[0].init.body).msg.indexOf("x") >= 0);
  assert.strictEqual(JSON.parse(g2._requests[0].init.body).msg, "[y] x", "the log keeps the tag and the raw text");
  return new Promise(function (r) { setTimeout(r, 10); });
});

test("window error / unhandledrejection handlers call fail", function () {
  var handlers = {};
  var g = makeEnv({ fetch: function () { return resp(200, "{}"); } });
  g.addEventListener = function (n, fn) { handlers[n] = fn; };
  var api = api0._make(g);
  var seen = [];
  api.onError(function (e, where) { seen.push(where); });
  handlers.error({ error: new Error("E1") });
  handlers.unhandledrejection({ reason: new Error("E2") });
  assert.deepStrictEqual(seen, ["window.onerror", "unhandledrejection"]);
});

// ---------------- runner ----------------

process.exitCode = 1;   // an unfinished run (hung promise) must not look like a pass
process.on("beforeExit", function () { if (process.exitCode) console.log("FAIL: test run did not finish"); });
(async function () {
  var failed = 0;
  for (var i = 0; i < tests.length; i++) {
    try {
      await tests[i].fn();
      console.log("ok   " + tests[i].name);
    } catch (e) {
      failed++;
      console.log("FAIL " + tests[i].name + "\n     " + (e && e.stack || e));
    }
  }
  if (failed) { console.log(failed + " FAILED of " + tests.length); process.exit(1); }
  console.log("OK (" + tests.length + " tests)");
  process.exit(0);
})();
