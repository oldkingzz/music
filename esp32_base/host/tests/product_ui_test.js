/* Node tests for web/product.html + web/product/p_ui.js.
 * Run: node host/tests/product_ui_test.js   (prints OK, exit 0; non-zero on failure). No packages.
 *
 * p_ui.js runs against a small fake DOM built from the ids and data-t attributes of the REAL product.html, a
 * fake api that serves contract-shaped JSON (section 5) and records posts, a recording fake audio engine, and
 * fake timers / clock. Part of the file runs the UI against the REAL p_audio.js over a fake AudioContext.
 * What it cannot see: layout, CSS, real audio, real pointer geometry, real browser timing.
 */
"use strict";
var fs = require("fs");
var path = require("path");
var assert = require("assert");

var WEB = path.join(__dirname, "..", "duet_host", "web");
var HTML = fs.readFileSync(path.join(WEB, "product.html"), "utf8");
var core = require(path.join(WEB, "product", "p_core.js"));
var text = require(path.join(WEB, "product", "p_text.js"));
var uiMod = require(path.join(WEB, "product", "p_ui.js"));
var audioMod = require(path.join(WEB, "product", "p_audio.js"));

var tests = [];
function test(name, fn) { tests.push({ name: name, fn: fn }); }
function flush(n) {
  var p = Promise.resolve();
  for (var i = 0; i < (n || 20); i++) p = p.then(function () { return new Promise(function (r) { setImmediate(r); }); });
  return p;
}
function copy(o) { return JSON.parse(JSON.stringify(o)); }

// ---------------------------------------------------------------- fake DOM
function El(tag, doc) {
  this.tagName = String(tag).toUpperCase(); this.doc = doc; this.attrs = {}; this.children = []; this.parentNode = null;
  this._text = ""; this.hidden = false; this.className = ""; this.style = {}; this.disabled = false; this.checked = false;
  this.value = ""; this.listeners = {}; this.width = 300; this.height = 150; this.clientWidth = 600; this.clientHeight = 180;
  var self = this;
  this.classList = {
    add: function (c) { if (!self.classList.contains(c)) self.className = (self.className + " " + c).trim(); },
    remove: function (c) { self.className = self.className.split(/\s+/).filter(function (x) { return x && x !== c; }).join(" "); },
    toggle: function (c, on) { if (on === undefined) on = !self.classList.contains(c); if (on) self.classList.add(c); else self.classList.remove(c); },
    contains: function (c) { return self.className.split(/\s+/).indexOf(c) >= 0; }
  };
}
Object.defineProperty(El.prototype, "textContent", {
  get: function () { return this._text + this.children.map(function (c) { return c.textContent; }).join(""); },
  set: function (v) { this.children = []; this._text = String(v); }
});
Object.defineProperty(El.prototype, "firstChild", { get: function () { return this.children[0] || null; } });
El.prototype.appendChild = function (c) { c.parentNode = this; this.children.push(c); return c; };
El.prototype.removeChild = function (c) { var i = this.children.indexOf(c); if (i >= 0) this.children.splice(i, 1); c.parentNode = null; return c; };
El.prototype.setAttribute = function (k, v) { this.attrs[k] = String(v); if (k === "id") this.id = String(v); };
El.prototype.getAttribute = function (k) { return this.attrs[k] === undefined ? null : this.attrs[k]; };
El.prototype.addEventListener = function (t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); };
El.prototype.fire = function (t, ev) {
  ev = ev || {}; ev.type = t; ev.target = this; ev.defaultPrevented = false;
  ev.preventDefault = function () { ev.defaultPrevented = true; };
  // document-level capture listeners first (the first-gesture unlock)
  var dl = this.doc.listeners[t] || [];
  dl.forEach(function (f) { f(ev); });
  (this.listeners[t] || []).forEach(function (f) { f(ev); });
  return ev;
};
El.prototype.click = function () { return this.fire("click", {}); };
El.prototype.focus = function () { this.doc.activeElement = this; };
El.prototype.getBoundingClientRect = function () { return { left: 0, top: 0, width: 1000, height: 34 }; };
El.prototype.getContext = function () {
  var calls = []; var self = this;
  self._calls = calls;
  return new Proxy({}, {
    get: function (o, k) {
      if (k in o) return o[k];
      return function () { calls.push([k].concat([].slice.call(arguments))); };
    },
    set: function (o, k, v) { o[k] = v; calls.push(["set:" + String(k), v]); return true; }
  });
};
function findAll(el, pred, out) {
  out = out || [];
  el.children.forEach(function (c) { if (pred(c)) out.push(c); findAll(c, pred, out); });
  return out;
}

function parseTags(html) {
  var out = [];
  var body = html.slice(html.indexOf("<body"));
  var re = /<([a-zA-Z][a-zA-Z0-9]*)(\s[^<>]*)?>/g, m;
  while ((m = re.exec(body))) {
    var attrs = {}, are = /([a-zA-Z_:][-a-zA-Z0-9_:.]*)(?:\s*=\s*"([^"]*)")?/g, a;
    while ((a = are.exec(m[2] || ""))) attrs[a[1].toLowerCase()] = a[2] === undefined ? "" : a[2];
    out.push({ tag: m[1], attrs: attrs });
  }
  return out;
}
var TAGS = parseTags(HTML);

function fakeDoc() {
  var doc = { listeners: {}, hidden: false, title: "", documentElement: { lang: "" } };
  var byId = {}, dataT = [];
  TAGS.forEach(function (tg) {
    if (!tg.attrs.id && !tg.attrs["data-t"]) return;
    var e = new El(tg.tag, doc);
    Object.keys(tg.attrs).forEach(function (k) { e.attrs[k] = tg.attrs[k]; });
    if (tg.attrs.id) { e.id = tg.attrs.id; byId[e.id] = e; }
    if (tg.attrs["class"]) e.className = tg.attrs["class"];
    if (tg.attrs.hidden !== undefined) e.hidden = true;
    if (tg.attrs["data-t"] !== undefined) dataT.push(e);
  });
  doc.getElementById = function (id) { return byId[id] || null; };
  doc.createElement = function (t) { return new El(t, doc); };
  doc.createTextNode = function (s) { var e = new El("#text", doc); e._text = String(s); return e; };
  doc.querySelectorAll = function (sel) { assert.strictEqual(sel, "[data-t]"); return dataT; };
  doc.addEventListener = function (t, f) { (doc.listeners[t] = doc.listeners[t] || []).push(f); };
  doc.byId = byId;
  return doc;
}

// ---------------------------------------------------------------- fake timers / clock
function fakeTime(startMs) {
  var T = { now: startMs, q: [], seq: 0 };
  T.setTimeout = function (f, ms) { var id = ++T.seq; T.q.push({ id: id, at: T.now + (ms || 0), f: f, every: 0 }); return id; };
  T.setInterval = function (f, ms) { var id = ++T.seq; T.q.push({ id: id, at: T.now + ms, f: f, every: ms }); return id; };
  T.clear = function (id) { T.q = T.q.filter(function (x) { return x.id !== id; }); };
  T.advance = function (ms) {
    var end = T.now + ms;
    for (;;) {
      var due = T.q.filter(function (x) { return x.at <= end; }).sort(function (a, b) { return a.at - b.at; })[0];
      if (!due) break;
      T.now = due.at;
      if (due.every) due.at += due.every; else T.q = T.q.filter(function (x) { return x !== due; });
      due.f();
    }
    T.now = end;
  };
  return T;
}

// ---------------------------------------------------------------- fake server (contract section 5 shapes)
function songJson(opts) {
  opts = opts || {};
  var base = "/product/audio/ST/audio/s1/";
  var vocals = [{ id: "orig", kind: opts.synth ? "synth" : "original", label_zh: opts.synth ? "合成旋律" : "原唱", label_en: opts.synth ? "Synth melody" : "Original singer", url: base + "orig/vocal_orig.flac" }];
  (opts.voices || ["voice_a"]).forEach(function (v) {
    vocals.push({ id: v, kind: "converted", label_zh: "转换声线 " + v.slice(-1).toUpperCase(), label_en: "Converted voice " + v.slice(-1).toUpperCase(), url: base + "orig/vocal_" + v + ".flac" });
  });
  var accs = [{ id: "orig", kind: "original", aligned: true, label_zh: "原曲伴奏", label_en: "Original backing", url: base + "orig/acc_orig.flac" },
              { id: "piano_cello", kind: "rendered", aligned: true, label_zh: "深夜真钢琴", label_en: "Piano and cello", url: base + "orig/acc_piano_cello.flac" }];
  if (opts.unaligned) accs.push({ id: "ambient_musicgen", kind: "generated", aligned: false, duration_s: 30, label_zh: "氛围重编", label_en: "Ambient re-imagining", url: base + "orig/acc_ambient_musicgen.flac" });
  var tbs = [{ id: "orig", label_zh: "原速原调", label_en: "Original tempo and key", tempo_ratio: 1, semitones: 0, frames: 3528000, duration_s: 80, gain_db: 0,
    vocals: vocals, accompaniments: accs, layers: [{ id: "rain", label_zh: "雨声", label_en: "Rain", url: base + "orig/layer_rain.flac", loop: true }], stems_extra: [] }];
  if (opts.night !== false) tbs.push({ id: "night", label_zh: "深夜慢版", label_en: "Night, slower and lower", tempo_ratio: 0.88, semitones: -2, frames: 4009091, duration_s: 90.909,
    vocals: [copy(vocals[0])], accompaniments: [copy(accs[0])], layers: [], stems_extra: [] });
  return { id: "s1", title: "River Song", title_ascii: "River Song", artist: "A. Singer", origin: "cc", license: "CC BY 4.0", timebases: tbs };
}
function server(opts) {
  opts = opts || {};
  var S = {
    posts: [], gets: [],
    info: { version: 1, bundle: { source: opts.fallback ? "local-fallback" : "colab", revision: 3, created: "2026-11-28T19:40:00Z", stamp: "ST",
      songs: [songJson(opts)], refs: [], models: [], notes_zh: [], notes_en: [] }, config: {}, device: {} },
    analysis: { beats: [], chords: [{ t: 0, dur: 40, name: "G" }, { t: 40, dur: 40, name: "D" }], melody: [{ t: 1, dur: 0.5, midi: 67 }, { t: 1.5, dur: 0.5, midi: 69 }, { t: 2, dur: 1, midi: 71 }],
      phrases: [{ t0: 1, t1: 3, n0: 0, n1: 2 }], chorus: opts.noChorus ? [] : [38, 62], tension: [[0, 0.2], [40, 0.6]] },
    context: { now_iso: "", time_band: "night", is_dark: true, location_label_zh: "费城", location_label_en: "Philadelphia",
      weather: opts.offline ? { ok: false, reason: "offline" } : { ok: true, source: "open-meteo", temp_c: 4.2, label_zh: "小雨", label_en: "light rain", raining: !!opts.raining },
      suggestion: { timebase: "orig", vocal: "voice_a", accompaniment: "piano_cello", rain: false, reasons_zh: ["晚上"], reasons_en: ["evening"], learned: false } },
    day: { date: "2026-11-28", events: [], count: 0, threshold: 3, bloom_ready: false, settled: false },
    memory: { entries: [], echo: opts.echo ? { date: "2026-11-21", recipe: { timebase: "orig", vocal: "orig", accompaniment: "piano_cello" }, why_zh: "", why_en: "" } : null },
    device: { oled: ["River Song", "va pc orig", "21:40 rain", "idle"], rgb: [60, 30, 10], rgb_mode: "breathe", firmware: { oled_text: false, rgb: false, spk_audio: false, note_zh: "固件还不接受这些。", note_en: "Firmware does not accept these yet." } },
    activity: { ok: true, idle_s: 1, active_streak_s: 3, source: "ioreg" },
    momentumPlan: opts.plan || {}
  };
  var api = {
    get: function (p) {
      S.gets.push(p);
      if (p === "/api/product/info") return Promise.resolve(copy(S.info));
      if (p.indexOf("/api/product/analysis") === 0) return Promise.resolve(copy(S.analysis));
      if (p === "/api/product/context") return S.context ? Promise.resolve(copy(S.context)) : Promise.reject(new Error("down"));
      if (p === "/api/product/day") return Promise.resolve(copy(S.day));
      if (p === "/api/product/memory") return Promise.resolve(copy(S.memory));
      if (p === "/api/product/device") return Promise.resolve(copy(S.device));
      if (p === "/api/product/activity") return Promise.resolve(copy(S.activity));
      if (p === "/api/product/plugins") return Promise.resolve({ layers: [], api: [] });
      return Promise.reject(new Error("404 " + p));
    },
    post: function (p, body) {
      S.posts.push([p, copy(body)]);
      if (p === "/api/product/event") {
        var n = S.day.count;
        S.day.events.push({ t: "2026-11-28T21:40:00", label: body.label, note_index: n, simulated: !!body.simulated });
        S.day.count = n + 1; S.day.bloom_ready = S.day.count >= S.day.threshold;
        return Promise.resolve({ count: S.day.count, note_index: n, bloom_ready: S.day.bloom_ready, threshold: S.day.threshold });
      }
      if (p === "/api/product/settle") {
        S.day.settled = true;
        return Promise.resolve({ note_indices: S.day.events.map(function (e) { return e.note_index; }), bloom: S.day.count >= S.day.threshold, count: S.day.count });
      }
      if (p === "/api/product/momentum" || p === "/api/product/button") {
        var mode = body.action || (body.press === "long" ? "low" : "start");
        if (mode === "stop") mode = "idle";
        return Promise.resolve({ mode: mode, started_at: "", elapsed_s: 0, plan: S.momentumPlan, demo: !!body.demo });
      }
      if (p === "/api/product/feedback") {
        S.memory.entries.push(body);
        return Promise.resolve({ ok: true, memory_count: S.memory.entries.length, suggestion: { timebase: "orig", vocal: "orig", accompaniment: "orig", reasons_zh: [], reasons_en: [], learned: true } });
      }
      if (p === "/api/product/clientlog") return Promise.resolve({ ok: true });
      return Promise.reject(new Error("404 " + p));
    }
  };
  S.api = api;
  return S;
}

// ---------------------------------------------------------------- fake audio (records)
function fakeAudio() {
  var A = { calls: [], st: "none", pos: 0, isPlaying: false, rampRates: [], snap: { loading: [], errors: [] } };
  function rec(name) { return function () { A.calls.push([name].concat([].slice.call(arguments))); }; }
  A.ensure = function () { A.calls.push(["ensure"]); A.st = A.lockForever ? "suspended" : "running"; return Promise.resolve(); };
  A.state = function () { return A.st; };
  A.running = function () { return A.st === "running"; };
  A.load = function (tb, o) { A.calls.push(["load", tb.id, o]); if (o && o.position != null) A.pos = o.position; };
  A.setRecipe = rec("setRecipe"); A.setMix = rec("setMix"); A.prefetch = rec("prefetch");
  A.play = function () { A.calls.push(["play"]); A.isPlaying = true; };
  A.pause = function () { A.calls.push(["pause"]); A.isPlaying = false; };
  A.seek = function (p) { A.calls.push(["seek", p]); A.pos = p; };
  A.position = function () { return A.pos; };
  A.duration = function () { return 80; };
  A.playing = function () { return A.isPlaying; };
  A.waiting = function () { return false; };
  A.snapshot = function () { return A.snap; };
  A.unalignedPosition = function () { return null; };
  A.note = function (m, o) { A.calls.push(["note", m]); return A.running() ? { played: true } : { played: false, missed: true, reason: "locked" }; };
  A.phrase = function (n, o) { A.calls.push(["phrase", n]); return A.running() ? { played: true, seconds: 1.2 } : { played: false, missed: true }; };
  A.startRamp = function (url, rate, lp) { A.calls.push(["startRamp", url, rate, lp]); return Promise.resolve(); };
  A.setRampRate = function (r) { A.rampRates.push(r); };
  A.setRampLowpass = rec("setRampLowpass");
  A.fadeRamp = rec("fadeRamp"); A.stopRamp = rec("stopRamp");
  A.rampPlaying = function () { return false; };
  A.info = function () { return { state: A.st }; };
  A.onChange = function () {};
  A.named = function (n) { return A.calls.filter(function (c) { return c[0] === n; }); };
  return A;
}

function boot(opts) {
  opts = opts || {};
  var doc = fakeDoc();
  var srv = server(opts);
  var T = fakeTime(opts.start || new Date(2026, 10, 28, 21, 40, 0).getTime());
  var A = opts.audio || fakeAudio();
  var hist = [];
  var ui = uiMod.make({
    document: doc, window: { devicePixelRatio: 2, navigator: { userAgent: "node" }, innerWidth: 1440, innerHeight: 900 },
    api: srv.api, audio: A, core: core, text: text, now: function () { return T.now; },
    setTimeout: T.setTimeout, clearTimeout: T.clear, setInterval: T.setInterval, clearInterval: T.clear,
    location: { search: opts.lang === "en" ? "?lang=en" : "", pathname: "/product" },
    history: { replaceState: function (a, b, u) { hist.push(u); } }
  });
  if (opts.before) opts.before(srv);
  ui.init();
  return flush().then(function () { return { ui: ui, doc: doc, srv: srv, T: T, A: A, hist: hist, $: doc.byId }; });
}
function buttons(el) { return el.children.filter(function (c) { return c.tagName === "BUTTON"; }); }
function checkedId(el) { var b = buttons(el).filter(function (x) { return x.getAttribute("aria-checked") === "true"; }); return b.length === 1 ? b[0].getAttribute("data-id") : "n=" + b.length; }

// ---------------------------------------------------------------- tests
test("every element id the script uses exists in product.html, and init finds them all", function () {
  return boot().then(function (E) {
    assert.deepStrictEqual(E.ui.missing, []);
  });
});

test("switches build themselves from the bundle: three voices, unaligned backing, night", function () {
  return boot({ voices: ["voice_a", "voice_b"], unaligned: true }).then(function (E) {
    var vs = buttons(E.$["voice-sw"]), bs = buttons(E.$["backing-sw"]);
    assert.strictEqual(vs.length, 3);
    assert.strictEqual(bs.length, 3);
    assert.strictEqual(E.$["tb-wrap"].hidden, false);
    assert.strictEqual(buttons(E.$["tb-sw"]).length, 2);
    // the server's suggestion was applied once at load (no hand choice yet)
    assert.strictEqual(checkedId(E.$["voice-sw"]), "voice_a");
    assert.strictEqual(checkedId(E.$["backing-sw"]), "piano_cello");
    assert.ok(E.$["voice-note"].textContent.indexOf("Seed-VC") >= 0, "converted voice explained");
    // choosing the unaligned backing says so in plain words
    bs[2].click();
    assert.ok(E.$["backing-note"].textContent.indexOf("没有和歌声对齐") >= 0);
    assert.ok(E.$["voice-note"].textContent.indexOf("静音") >= 0);
  });
});

test("a night suggestion at load keeps the original version on screen and offers the night one in card 1", function () {
  return boot({ voices: ["voice_a", "voice_b"], before: function (srv) {
    srv.context.suggestion = { timebase: "night", vocal: "orig", accompaniment: "orig", reasons_zh: ["夜里"], reasons_en: ["night"], learned: false };
  } }).then(function (E) {
    assert.strictEqual(buttons(E.$["voice-sw"]).length, 3, "every singer one press away");
    assert.strictEqual(E.A.named("load").filter(function (c) { return c[1] === "night"; }).length, 0);
    assert.ok(E.$["c1-suggest"].textContent.indexOf("深夜慢版") >= 0);
    E.$["c1-use"].click();
    assert.strictEqual(E.A.named("load").slice(-1)[0][1], "night");
    assert.strictEqual(buttons(E.$["voice-sw"]).length, 1);
    assert.ok(E.$["voice-note"].textContent.indexOf("转换声线在「原速原调」里") >= 0, E.$["voice-note"].textContent);
  });
});

test("one voice, no night version: one button, no timebase switch, an honest line", function () {
  return boot({ voices: [], night: false }).then(function (E) {
    assert.strictEqual(buttons(E.$["voice-sw"]).length, 1);
    assert.strictEqual(E.$["tb-wrap"].hidden, true);
    assert.ok(E.$["voice-note"].textContent.indexOf("转换声线还没算好") >= 0);
  });
});

test("local fallback says so where the singer switch is, and in the source line", function () {
  return boot({ fallback: true, synth: true, voices: [] }).then(function (E) {
    assert.ok(E.$["voice-note"].textContent.indexOf("没有真人歌声") >= 0);
    assert.ok(E.$["now-source"].textContent.indexOf("备用曲子") >= 0);
    assert.ok(buttons(E.$["voice-sw"])[0].textContent.indexOf("合成器代唱") >= 0);
  });
});

test("switching voice or backing only crossfades: no load, seek or pause", function () {
  return boot().then(function (E) {
    var before = E.A.calls.length;
    buttons(E.$["voice-sw"])[0].click();
    buttons(E.$["backing-sw"])[0].click();
    var after = E.A.calls.slice(before).map(function (c) { return c[0]; });
    assert.deepStrictEqual(after.filter(function (n) { return n === "load" || n === "seek" || n === "pause"; }), []);
    var rs = E.A.named("setRecipe").slice(-2);
    assert.deepStrictEqual([rs[0][1].vocal, rs[1][1].acc], ["orig", "orig"]);
    assert.strictEqual(checkedId(E.$["voice-sw"]), "orig");
    // the 60 s context poll never overrides a hand choice
    E.T.advance(61000);
    return flush().then(function () { assert.strictEqual(checkedId(E.$["voice-sw"]), "orig"); });
  });
});

test("timebase switch maps the position (playing: mapFn; paused: position) and reports fallbacks", function () {
  return boot().then(function (E) {
    E.A.pos = 44;
    buttons(E.$["tb-sw"])[1].click();
    var ld = E.A.named("load").slice(-1)[0];
    assert.strictEqual(ld[1], "night");
    assert.ok(Math.abs(ld[2].position - 50) < 1e-9);
    // voice_a is not in the night version: falls back and says so
    assert.ok(E.$["tb-note"].textContent.indexOf("先换成了") >= 0);
    assert.strictEqual(ld[2].recipe.vocal, "orig");
    E.A.isPlaying = true; E.A.pos = 50;
    buttons(E.$["tb-sw"])[0].click();
    var ld2 = E.A.named("load").slice(-1)[0];
    assert.strictEqual(typeof ld2[2].mapFn, "function");
    assert.ok(Math.abs(ld2[2].mapFn(50) - 44) < 1e-9);
  });
});

test("hourly chime fires once per hour, and a locked page shows it as missed", function () {
  var start = new Date(2026, 10, 28, 21, 59, 0).getTime();
  return boot({ start: start }).then(function (E) {
    // no gesture yet: audio locked
    E.T.advance(61 * 1000);
    assert.strictEqual(E.A.named("phrase").length, 0, "no sound possible");
    assert.ok(E.$["c1-why"].textContent.indexOf("22:00 的整点没响") >= 0, E.$["c1-why"].textContent);
    E.T.advance(10 * 60 * 1000);
    assert.strictEqual(E.A.named("phrase").length, 0, "not again within the hour");
    assert.ok(E.$["c1-why"].textContent.indexOf("22:00") >= 0);
    // after a gesture the next hour plays, register an octave down at night
    E.$["play-btn"].click();
    return flush().then(function () {
      E.T.advance(50 * 60 * 1000);
      var ph = E.A.named("phrase");
      assert.strictEqual(ph.length, 1);
      assert.deepStrictEqual(ph[0][1].map(function (n) { return n.midi; }), [55, 57, 59]);
      assert.ok(E.$["c1-why"].textContent.indexOf("23:00 整点到了") >= 0);
    });
  });
});

test("manual line is labelled manual; rain follows real rain and a hand switch is labelled", function () {
  return boot({ raining: true }).then(function (E) {
    E.$["c1-now"].click();
    return flush().then(function () {
      assert.ok(E.$["c1-why"].textContent.indexOf("（手动）") >= 0);
      assert.strictEqual(E.$["c1-rain-why-wrap"].hidden, false);
      assert.ok(E.$["c1-rain-why"].textContent.indexOf("Open-Meteo") >= 0);
      var last = E.A.named("setRecipe").slice(-1)[0][1];
      assert.strictEqual(last.rain, true);
      E.$["c1-rain"].click();      // auto -> on by hand
      assert.ok(E.$["c1-rain-why"].textContent.indexOf("手动打开") >= 0);
      E.$["c1-rain"].click();      // on -> off by hand
      assert.strictEqual(E.A.named("setRecipe").slice(-1)[0][1].rain, false);
      assert.strictEqual(E.$["c1-rain-why-wrap"].hidden, true);
    });
  });
});

test("card 2 posts real events, plays the note, and blooms only at the threshold", function () {
  return boot().then(function (E) {
    E.$["c2-done"].click();
    return flush().then(function () {
      var ev = E.srv.posts.filter(function (p) { return p[0] === "/api/product/event"; });
      assert.strictEqual(ev.length, 1);
      assert.strictEqual(ev[0][1].type, "done");
      assert.strictEqual(ev[0][1].simulated, false);
      assert.deepStrictEqual(E.A.named("note").map(function (c) { return c[1]; }), [67]);
      assert.ok(E.$["c2-why"].textContent.indexOf("第 1 个音") >= 0);
      assert.strictEqual(E.$["c2-count"].textContent, "今天 1 / 3");
      assert.strictEqual(E.$["c2-marks"].children.filter(function (m) { return m.classList.contains("on"); }).length, 1);
      // below the threshold: settle plays the notes and does not bloom
      E.$["c2-settle"].click();
      return flush();
    }).then(function () {
      assert.strictEqual(E.A.named("phrase").length, 1);
      E.T.advance(5000);
      assert.strictEqual(E.A.named("seek").length, 0, "no bloom below threshold");
      assert.ok(E.$["c2-why"].textContent.indexOf("放了今天的 1 个音") >= 0);
      E.$["c2-done"].click(); return flush();
    }).then(function () { E.$["c2-done"].click(); return flush(); }).then(function () {
      E.$["c2-settle"].click(); return flush();
    }).then(function () {
      assert.ok(E.$["c2-why"].textContent.indexOf("接上副歌") >= 0);
      E.T.advance(2000);
      var sk = E.A.named("seek");
      assert.strictEqual(sk.length, 1);
      assert.strictEqual(sk[0][1], 38, "chorus start in the current timebase");
      assert.ok(E.A.named("play").length >= 1);
    });
  });
});

test("an event from elsewhere (the shell tool) plays its note with its own reason", function () {
  return boot().then(function (E) {
    return E.ui.loadDay().then(function () {
      E.srv.day.events.push({ t: "2026-11-28T21:45:00", label: "git commit", note_index: 1, simulated: false });
      E.srv.day.count = 1;
      return E.ui.loadDay();
    }).then(function () {
      assert.ok(E.$["c2-why"].textContent.indexOf("git commit") >= 0);
      // locked page: note shown as missed, not dropped
      assert.ok(E.$["c2-why"].textContent.indexOf("浏览器不让出声") >= 0);
    });
  });
});

test("tempo ramp follows the server's plan and steps back after sustained activity", function () {
  return boot({ plan: { start_rate: 0.8, end_rate: 1.0, ramp_s: 100, fade_after_active_s: 20 } }).then(function (E) {
    E.A.isPlaying = true;
    E.$["c3-btn"].fire("pointerdown", { button: 0, pointerType: "mouse", isPrimary: true });
    E.T.advance(100);
    E.$["c3-btn"].fire("pointerup", { button: 0, pointerType: "mouse" });
    E.$["c3-btn"].fire("click", {});      // the click after pointerup is ignored
    return flush().then(function () {
      var posts = E.srv.posts.filter(function (p) { return p[0] === "/api/product/momentum"; });
      assert.strictEqual(posts.length, 1);
      assert.strictEqual(posts[0][1].action, "start");
      assert.strictEqual(E.A.named("pause").length, 1, "main playback gave way");
      var sr = E.A.named("startRamp")[0];
      assert.ok(sr[1].indexOf("/api/product/mix?song=s1&tb=orig&vocal=") === 0, sr[1]);
      assert.ok(/&acc=[a-z_]+&rain=[01]$/.test(sr[1]));
      assert.strictEqual(sr[2], 0.8);
      E.T.advance(50000);
      var r = E.A.rampRates[E.A.rampRates.length - 1];
      assert.ok(Math.abs(r - 0.9) < 0.011, "rate after 50 s: " + r);
      assert.ok(E.$["c3-rate"].textContent.indexOf("0.9") >= 0);
      E.srv.activity = { ok: true, idle_s: 0, active_streak_s: 25, source: "ioreg" };
      E.T.advance(2000);
      return flush();
    }).then(function () {
      assert.strictEqual(E.A.named("fadeRamp").length, 1);
      assert.ok(E.$["c3-why"].textContent.indexOf("退下") >= 0);
      E.T.advance(5000);
      var stops = E.srv.posts.filter(function (p) { return p[0] === "/api/product/momentum" && p[1].action === "stop"; });
      assert.strictEqual(stops.length, 1);
      // activity is polled only while the ramp runs
      var n = E.srv.gets.filter(function (g) { return g === "/api/product/activity"; }).length;
      E.T.advance(20000);
      assert.strictEqual(E.srv.gets.filter(function (g) { return g === "/api/product/activity"; }).length, n);
    });
  });
});

test("hold button: long press by touch, keyboard short and long, leaving cancels, context menu blocked", function () {
  return boot({ plan: {} }).then(function (E) {
    var b = E.$["c3-btn"];
    function actions() { return E.srv.posts.filter(function (p) { return p[0] === "/api/product/momentum"; }).map(function (p) { return p[1].action; }); }
    b.fire("pointerdown", { button: 0, pointerType: "touch", isPrimary: true });
    var cm = b.fire("contextmenu", {});
    assert.strictEqual(cm.defaultPrevented, true);
    E.T.advance(700);
    b.fire("pointerup", { pointerType: "touch" });
    return flush().then(function () {
      assert.deepStrictEqual(actions(), ["low"]);
      var sr = E.A.named("startRamp").slice(-1)[0];
      assert.ok(sr[1].indexOf("tb=night") > 0, "low uses the night version");
      assert.strictEqual(sr[2], 0.94); assert.strictEqual(sr[3], 2500);
      // voice_a is not in the night version: the why line says the singer changed
      assert.ok(E.$["c3-why"].textContent.indexOf("先换成了") >= 0, E.$["c3-why"].textContent);
      // keyboard: Space short
      E.T.advance(2000);
      b.fire("keydown", { key: " " }); E.T.advance(100); b.fire("keyup", { key: " " }); b.fire("click", {});
      return flush();
    }).then(function () {
      assert.deepStrictEqual(actions().filter(function (a) { return a !== "stop"; }), ["low", "start"]);
      // keyboard: Enter held, with auto-repeat keydowns
      E.T.advance(2000);
      b.fire("keydown", { key: "Enter" }); b.fire("click", {});
      E.T.advance(300); b.fire("keydown", { key: "Enter", repeat: true });
      E.T.advance(400); b.fire("keyup", { key: "Enter" });
      return flush();
    }).then(function () {
      assert.deepStrictEqual(actions().filter(function (a) { return a !== "stop"; }), ["low", "start", "low"]);
      // mouse leaves the button before the threshold: nothing
      E.T.advance(2000);
      var n = actions().length;
      b.fire("pointerdown", { button: 0, pointerType: "mouse", isPrimary: true });
      E.T.advance(200); b.fire("pointerleave", {}); E.T.advance(1000); b.fire("pointerup", {});
      return flush().then(function () { assert.strictEqual(actions().length, n); });
    }).then(function () {
      // right button never presses
      var n = actions().length;
      b.fire("pointerdown", { button: 2, pointerType: "mouse", isPrimary: true }); E.T.advance(1000); b.fire("pointerup", {});
      return flush().then(function () { assert.strictEqual(actions().length, n); });
    });
  });
});

test("demo speed is labelled while running; a failed ramp tells the server to stop", function () {
  return boot().then(function (E) {
    E.$["c3-demo"].checked = true; E.$["c3-demo"].fire("change", {});
    E.ui.startMomentum("start", "mouse");
    return flush().then(function () {
      assert.ok(E.$["c3-mode"].textContent.indexOf("演示速度") >= 0);
      assert.ok(E.$["c3-why"].textContent.indexOf("演示速度") >= 0);
      E.A.startRamp = function () { return Promise.reject(new Error("play() refused")); };
      E.ui.startMomentum("start", "mouse");
      return flush();
    }).then(function () {
      assert.ok(E.$["c3-why"].textContent.indexOf("play() refused") >= 0);
      var last = E.srv.posts.filter(function (p) { return p[0] === "/api/product/momentum"; }).slice(-1)[0];
      assert.strictEqual(last[1].action, "stop");
      assert.strictEqual(E.$["c3-mode"].textContent, "没在放");
    });
  });
});

test("choosing a voice keeps the same button elements (keyboard focus survives)", function () {
  return boot().then(function (E) {
    var before = buttons(E.$["voice-sw"]);
    before[1].click();
    var after = buttons(E.$["voice-sw"]);
    assert.strictEqual(after[1], before[1]);
    assert.strictEqual(after[1].getAttribute("aria-checked"), "true");
    assert.strictEqual(after[0].getAttribute("aria-checked"), "false");
  });
});

test("the box preview's button is the same button, posted as simulated", function () {
  return boot().then(function (E) {
    var b = E.$["dev-btn"];
    b.fire("pointerdown", { button: 0, pointerType: "mouse", isPrimary: true }); E.T.advance(100); b.fire("pointerup", {});
    return flush().then(function () {
      var p = E.srv.posts.filter(function (x) { return x[0] === "/api/product/button"; });
      assert.strictEqual(p.length, 1);
      assert.deepStrictEqual([p[0][1].press, p[0][1].simulated], ["short", true]);
      assert.ok(E.$["c3-why"].textContent.indexOf("盒子预览上的按钮，模拟") >= 0, "simulated press is labelled");
    });
  });
});

test("empty states are plain statements: no echo, weather offline, no chorus", function () {
  return boot({ offline: true, noChorus: true }).then(function (E) {
    assert.strictEqual(E.$["c4-echo"].hidden, true);
    assert.strictEqual(E.$["c4-no-echo"].hidden, false);
    assert.ok(E.$["c4-no-echo"].textContent.indexOf("另一天") >= 0);
    assert.strictEqual(E.$["g-weather"].textContent, "天气未知（离线）");
    assert.strictEqual(E.$["bar-chorus"].hidden, true);
    assert.ok(E.$["c2-status"].textContent.indexOf("没标出副歌") >= 0);
    assert.strictEqual(E.$["c1-why"].textContent, "还没响过。");
  });
});

test("echo shows one date and brings that day's version back; feedback posts the recipe", function () {
  return boot({ echo: true }).then(function (E) {
    assert.strictEqual(E.$["c4-echo"].hidden, false);
    assert.strictEqual(E.$["c4-echo-date"].textContent, "2026-11-21");
    E.$["c4-bring"].click();
    assert.strictEqual(checkedId(E.$["backing-sw"]), "piano_cello");
    assert.strictEqual(checkedId(E.$["voice-sw"]), "orig");
    assert.ok(E.$["c4-why"].textContent.indexOf("2026-11-21") >= 0);
    E.$["c4-good"].click();
    return flush().then(function () {
      var fb = E.srv.posts.filter(function (p) { return p[0] === "/api/product/feedback"; })[0][1];
      assert.deepStrictEqual(fb.recipe, { timebase: "orig", vocal: "orig", accompaniment: "piano_cello", rain: false });
      assert.strictEqual(fb.verdict, "good");
      assert.ok(E.$["c4-count"].textContent.indexOf("1") >= 0);
    });
  });
});

test("English with ?lang=en, and the language switch keeps the URL in step", function () {
  return boot({ lang: "en" }).then(function (E) {
    assert.strictEqual(E.$["insp-btn"].textContent, "Look inside");
    assert.ok(E.$["c4-no-echo"].textContent.indexOf("another day") >= 0);
    assert.ok(/Philadelphia/.test(E.$["g-place"].textContent));
    E.$["lang-zh"].click();
    assert.strictEqual(E.$["insp-btn"].textContent, "拆开看");
    assert.deepStrictEqual(E.hist, ["/product"]);
    E.$["lang-en"].click();
    assert.deepStrictEqual(E.hist, ["/product", "/product?lang=en"]);
  });
});

test("device preview draws four lines on a high-DPI canvas and says the board is not connected", function () {
  return boot().then(function (E) {
    var c = E.$["oled-canvas"];
    assert.strictEqual(c.width, 768); assert.strictEqual(c.height, 384);
    var texts = c._calls.filter(function (x) { return x[0] === "fillText"; }).map(function (x) { return x[1]; });
    assert.deepStrictEqual(texts.slice(-4), ["River Song", "va pc orig", "21:40 rain", "idle"]);
    assert.ok(E.$["dev-caption"].textContent.indexOf("还没接到") >= 0);
    assert.ok(E.$["rgb-light"].classList.contains("breathe"));
    // polled about once a second, not while hidden
    var n = E.srv.gets.filter(function (g) { return g === "/api/product/device"; }).length;
    E.T.advance(3000);
    var n2 = E.srv.gets.filter(function (g) { return g === "/api/product/device"; }).length;
    assert.strictEqual(n2 - n, 3);
    E.doc.hidden = true; E.T.advance(5000);
    assert.strictEqual(E.srv.gets.filter(function (g) { return g === "/api/product/device"; }).length, n2);
  });
});

test("self-check line goes to the client log once", function () {
  return boot().then(function (E) {
    E.T.advance(5000);
    var p = E.srv.posts.filter(function (x) { return x[0] === "/api/product/clientlog"; });
    assert.strictEqual(p.length, 1);
    assert.ok(p[0][1].msg.indexOf("selfcheck product ") === 0);
    var j = JSON.parse(p[0][1].msg.slice("selfcheck product ".length));
    assert.deepStrictEqual(j.missing_ids, []);
    assert.strictEqual(j.bundle.revision, 3);
  });
});

// ---------------------------------------------------------------- with the real engine over a fake AudioContext
function FP(v) { this.value = v; this.ev = []; }
FP.prototype.setValueAtTime = function (v, t) { this.ev.push(["set", v, t]); };
FP.prototype.linearRampToValueAtTime = function (v, t) { this.ev.push(["lin", v, t]); };
FP.prototype.setTargetAtTime = function (v, t) { this.ev.push(["target", v, t]); };
FP.prototype.cancelScheduledValues = function () {};
function FN(ctx) { this.out = []; ctx.nodes.push(this); }
FN.prototype.connect = function (n) { this.out.push(n); }; FN.prototype.disconnect = function () {};
function FC() { FC.last = this; this.nodes = []; this.sources = []; this.currentTime = 0; this.state = "suspended"; this.sampleRate = 44100; this.destination = {}; }
FC.prototype.resume = function () { this.state = "running"; return Promise.resolve(); };
FC.prototype.createGain = function () { var n = new FN(this); n.gain = new FP(1); return n; };
FC.prototype.createBiquadFilter = function () { var n = new FN(this); n.frequency = new FP(1); return n; };
FC.prototype.createDynamicsCompressor = function () { var n = new FN(this); ["threshold", "knee", "ratio", "attack", "release"].forEach(function (k) { n[k] = new FP(0); }); return n; };
FC.prototype.createOscillator = function () { var n = new FN(this); n.frequency = new FP(1); n.start = function () {}; n.stop = function () {}; return n; };
FC.prototype.createBufferSource = function () { var n = new FN(this); n.starts = []; n.stops = []; n.start = function (w, o) { n.starts.push([w, o]); }; n.stop = function (w) { n.stops.push(w); }; this.sources.push(n); return n; };
FC.prototype.decodeAudioData = function (ab) { return Promise.resolve({ length: 3528000, duration: 80, numberOfChannels: 2 }); };

test("real engine: play, switch voice mid-song, the clock keeps going", function () {
  var g = { AudioContext: FC, setTimeout: setTimeout, fetch: function () { return Promise.resolve({ ok: true, arrayBuffer: function () { return Promise.resolve(new ArrayBuffer(8)); } }); } };
  var A = audioMod._make(g, {});
  return boot({ audio: A }).then(function (E) {
    E.$["play-btn"].click();
    return flush().then(function () {
      var ctx = FC.last;
      assert.strictEqual(A.playing(), true);
      assert.strictEqual(E.$["play-btn"].textContent, "暂停");
      assert.strictEqual(E.$["gesture-hint"].hidden, true);
      var live0 = ctx.sources.filter(function (s) { return !s.stops.length; });
      assert.strictEqual(live0.length, 2);
      ctx.currentTime = 20;
      var p = A.position();
      buttons(E.$["voice-sw"])[0].click();
      return flush().then(function () {
        var live = ctx.sources.filter(function (s) { return !s.stops.length; });
        assert.strictEqual(live.length, 2, "one voice + one backing after the switch");
        assert.ok(Math.abs(A.position() - p) < 1e-9, "clock not restarted");
        var newest = ctx.sources[ctx.sources.length - 1];
        assert.ok(Math.abs(newest.starts[0][1] - (20.04 - 0.04)) < 1e-9, "starts at the current position");
      });
    });
  });
});

// ---------------------------------------------------------------- R: review defects (each failed before its fix)
function twoSongs(srv) {
  var s2 = copy(srv.info.bundle.songs[0]);
  s2.id = "s2"; s2.title = "Unaccompanied";
  // an unaccompanied singer: no orig / nodrums backing, no stems, only piano_cello
  s2.timebases.forEach(function (tb) {
    tb.accompaniments = [{ id: "piano_cello", kind: "rendered", aligned: true, label_zh: "深夜真钢琴", label_en: "Piano and cello", url: "/product/audio/ST/audio/s2/" + tb.id + "/acc_piano_cello.flac" }];
    tb.stems_extra = [];
  });
  srv.info.bundle.songs.push(s2);
}

test("R the box button pressed again while a ramp runs stops it (server answers idle)", function () {
  return boot().then(function (E) {
    var b = E.$["dev-btn"];
    b.fire("pointerdown", { button: 0, pointerType: "mouse", isPrimary: true }); E.T.advance(100); b.fire("pointerup", {});
    return flush().then(function () {
      assert.strictEqual(E.$["c3-mode"].textContent.indexOf("起步中"), 0);
      E.srv.api.post = (function (orig) { return function (p, body) {
        if (p === "/api/product/button") { E.srv.posts.push([p, copy(body)]); return Promise.resolve({ mode: "idle", plan: null, elapsed_s: null, demo: false, action: "stop" }); }
        return orig(p, body);
      }; })(E.srv.api.post);
      E.T.advance(2000);
      b.fire("pointerdown", { button: 0, pointerType: "mouse", isPrimary: true }); E.T.advance(100); b.fire("pointerup", {});
      return flush();
    }).then(function () {
      assert.strictEqual(E.$["c3-mode"].textContent, "没在放");
      assert.ok(E.A.named("stopRamp").length >= 1);
    });
  });
});

test("R switching song while playing keeps playing, clears solo / mute, copes with a song without orig backing", function () {
  return boot({ before: twoSongs }).then(function (E) {
    E.A.isPlaying = true;
    E.ui.S.mix = { solo: { "acc:orig": true }, mute: {} };
    E.$["song-pick"].value = "s2"; E.$["song-pick"].fire("change", {});
    assert.strictEqual(E.A.named("pause").length, 0, "no pause on song change");
    var ld = E.A.named("load").slice(-1)[0];
    assert.strictEqual(ld[2].position, 0);
    assert.strictEqual(ld[2].recipe.acc, "piano_cello", "falls back to a backing that exists");
    var mixes = E.A.named("setMix");
    assert.deepStrictEqual(mixes.slice(-1)[0][1], { solo: {}, mute: {} });
    assert.strictEqual(buttons(E.$["backing-sw"]).length, 1);
    E.ui.S.context.suggestion = { timebase: "orig", vocal: "voice_a", accompaniment: "nodrums", reasons_zh: [], reasons_en: [] };
    E.$["c1-use"].click();
    assert.strictEqual(checkedId(E.$["backing-sw"]), "piano_cello");
    assert.strictEqual(checkedId(E.$["voice-sw"]), "voice_a");
  });
});

test("R the suggestion arriving after play was pressed does not change the singer mid-song", function () {
  var held = null;
  return boot({ before: function (srv) {
    var g = srv.api.get;
    srv.api.get = function (p) { if (p === "/api/product/context" && !held) { return new Promise(function (r) { held = function () { r(copy(srv.context)); }; }); } return g(p); };
  } }).then(function (E) {
    assert.strictEqual(checkedId(E.$["voice-sw"]), "orig");
    E.A.isPlaying = true;
    held();
    return flush().then(function () { assert.strictEqual(checkedId(E.$["voice-sw"]), "orig", "kept while playing"); });
  });
});

test("R the page reports what it plays to /api/product/now (change, every 30 s while playing)", function () {
  return boot().then(function (E) {
    var nows = function () { return E.srv.posts.filter(function (p) { return p[0] === "/api/product/now"; }); };
    E.T.advance(1000);
    var n0 = nows().length;
    assert.ok(n0 >= 1, "first report after load");
    var last = nows().slice(-1)[0][1];
    assert.deepStrictEqual([last.song, last.recipe.vocal, last.recipe.accompaniment, last.state], ["s1", "voice_a", "piano_cello", "idle"]);
    E.T.advance(5000);
    assert.strictEqual(nows().length, n0, "no repeat while nothing changes");
    buttons(E.$["voice-sw"])[0].click();
    E.T.advance(1000);
    assert.strictEqual(nows().slice(-1)[0][1].recipe.vocal, "orig");
    E.A.isPlaying = true;
    E.T.advance(1000);
    assert.strictEqual(nows().slice(-1)[0][1].state, "playing");
    var n1 = nows().length;
    E.T.advance(31000);
    assert.ok(nows().length > n1, "re-sent about every 30 s while playing");
  });
});

test("R a newer bundle appearing mid-session is announced, not silently mixed in", function () {
  return boot().then(function (E) {
    E.srv.info.bundle.stamp = "ST2"; E.srv.info.bundle.revision = 4;
    E.T.advance(61000);
    return flush().then(function () {
      assert.ok(E.$["now-source"].textContent.indexOf("第 4 版") >= 0, E.$["now-source"].textContent);
      assert.ok(E.$["now-source"].textContent.indexOf("刷新") >= 0);
    });
  });
});

test("R a server ramp left over from a reloaded page is stopped at load", function () {
  return boot({ before: function (srv) {
    var g = srv.api.get;
    srv.api.get = function (p) { if (p === "/api/product/momentum") return Promise.resolve({ mode: "start", elapsed_s: 30, plan: {} }); return g(p); };
  } }).then(function (E) {
    var stops = E.srv.posts.filter(function (p) { return p[0] === "/api/product/momentum" && p[1].action === "stop"; });
    assert.strictEqual(stops.length, 1);
  });
});

test("R the ramp's rain flag follows the ramp's own timebase; the memory count is the server's total", function () {
  return boot({ raining: true, before: function (srv) { srv.memory.count = 140; srv.memory.entries = new Array(100).fill({}); } }).then(function (E) {
    E.ui.startMomentum("low", "mouse");
    return flush().then(function () {
      var url = E.A.named("startRamp").slice(-1)[0][1];
      assert.ok(url.indexOf("tb=night") >= 0 && url.indexOf("rain=0") >= 0, url);
      assert.ok(E.$["c4-count"].textContent.indexOf("140") >= 0, E.$["c4-count"].textContent);
    });
  });
});

test("R a failed manual line is not called an hourly chime", function () {
  return boot({ audio: (function () { var A = fakeAudio(); A.lockForever = true; return A; })() }).then(function (E) {
    E.$["c1-now"].click();
    return flush().then(function () {
      assert.ok(E.$["c1-why"].textContent.indexOf("整点") < 0, E.$["c1-why"].textContent);
    });
  });
});

test("R an idle page keeps its report fresh (every 30 s), so the box frame does not fall back after 2 minutes", function () {
  return boot().then(function (E) {
    var nows = function () { return E.srv.posts.filter(function (p) { return p[0] === "/api/product/now"; }).length; };
    E.T.advance(1000);
    var n0 = nows();
    E.T.advance(31000);
    assert.ok(nows() > n0);
  });
});

test("R the context (suggestion) is asked for the song on screen, again after a song change", function () {
  return boot({ before: function (srv) {
    twoSongs(srv);
    var g = srv.api.get;
    srv.ctxAsked = [];
    srv.api.get = function (p) { if (p.indexOf("/api/product/context") === 0) { srv.ctxAsked.push(p); return g("/api/product/context"); } return g(p); };
  } }).then(function (E) {
    var ctxGets = function () { return E.srv.ctxAsked; };
    E.$["song-pick"].value = "s2"; E.$["song-pick"].fire("change", {});
    return flush().then(function () {
      assert.ok(ctxGets().slice(-1)[0].indexOf("song=s2") >= 0, ctxGets().join(" "));
    });
  });
});

test("R keyboard focus stays on the same choice when the version switch rebuilds the buttons", function () {
  return boot().then(function (E) {
    var tb = buttons(E.$["tb-sw"])[1];
    E.doc.activeElement = tb;
    tb.focus = function () { E.doc.activeElement = tb; };
    E.ui.chooseTimebase("night", true);
    E.T.advance(10);
    var now = buttons(E.$["tb-sw"]);
    assert.notStrictEqual(now[1], tb, "rebuilt");
    assert.strictEqual(E.doc.activeElement, now[1], "focus moved to the new button for the same choice");
  });
});

test("R a cover timebase with only a converted voice (no orig) and one backing", function () {
  return boot({ voices: ["voice_a", "voice_b"], before: function (srv) {
    var s = srv.info.bundle.songs[0];
    s.timebases.push({ id: "cover_b", label_zh: "B 的调", label_en: "In B's key", tempo_ratio: 1, semitones: -5, frames: 3528000, duration_s: 80,
      vocals: [{ id: "voice_b", kind: "converted", label_zh: "转换声线 B", label_en: "Converted voice B", url: "/product/audio/ST/audio/s1/cover_b/vocal_voice_b.flac" }],
      accompaniments: [{ id: "piano_cello", kind: "rendered", aligned: true, label_zh: "深夜真钢琴", label_en: "Piano and cello", url: "/product/audio/ST/audio/s1/cover_b/acc_piano_cello.flac" }],
      layers: [], stems_extra: [] });
    srv.context.suggestion = { timebase: "cover_b", vocal: "orig", accompaniment: "orig", reasons_zh: [], reasons_en: [] };
  } }).then(function (E) {
    buttons(E.$["voice-sw"])[0].click();          // the original singer, on orig
    E.ui.chooseTimebase("cover_b", true);
    var ld = E.A.named("load").slice(-1)[0];
    assert.deepStrictEqual([ld[1], ld[2].recipe.vocal, ld[2].recipe.acc], ["cover_b", "voice_b", "piano_cello"]);
    assert.strictEqual(buttons(E.$["voice-sw"]).length, 1);
    assert.ok(E.$["tb-note"].textContent.indexOf("转换声线 B") >= 0, E.$["tb-note"].textContent);
    assert.ok(E.$["now-recipe"].textContent.indexOf("转换声线 B") >= 0);
    E.ui.renderAll();
    E.T.advance(1000);
    var rep = E.srv.posts.filter(function (p) { return p[0] === "/api/product/now"; }).slice(-1)[0][1];
    assert.deepStrictEqual([rep.recipe.timebase, rep.recipe.vocal], ["cover_b", "voice_b"]);
    // the suggestion names a vocal / backing the cover lacks: applying it keeps what exists
    E.$["c1-use"].click();
    assert.strictEqual(checkedId(E.$["voice-sw"]), "voice_b");
    assert.strictEqual(checkedId(E.$["backing-sw"]), "piano_cello");
    // back to the original version: voice B exists there and is kept
    E.ui.chooseTimebase("orig", true);
    assert.strictEqual(checkedId(E.$["voice-sw"]), "voice_b");
    // the hold ramp never uses the cover
    E.ui.startMomentum("low", "mouse");
    return flush().then(function () {
      var url = E.A.named("startRamp").slice(-1)[0][1];
      assert.ok(url.indexOf("tb=night") >= 0 && url.indexOf("vocal=orig") >= 0, url);
    });
  });
});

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
