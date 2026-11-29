/* Node tests for web/v1.html + web/v1/v1_ui.js.
 * Run: node host/tests/v1_ui_test.js   (prints OK, exit 0; non-zero on failure). No packages.
 *
 * Part 1 runs v1_ui.js in a vm against a small fake DOM built from the ids in the real v1.html, plus recording
 * fakes of DuetV1.api / audio / scene (the api fake serves realistic /api/v1/* JSON).
 * Part 2 runs v1_ui.js against the REAL v1_api.js and v1_audio.js (built with their `_make(fakeGlobal)`) and the
 * real v1_scene.js, over a fake fetch and a fake AudioContext.
 * What it cannot see: layout, CSS, colours, real audio, real pointer geometry, real timing.
 */
"use strict";
var fs = require("fs");
var path = require("path");
var vm = require("vm");
var cp = require("child_process");
var assert = require("assert");

var WEB = path.join(__dirname, "..", "duet_host", "web");
var HTML_PATH = path.join(WEB, "v1.html");
var UI_JS = path.join(WEB, "v1", "v1_ui.js");
var API_JS = path.join(WEB, "v1", "v1_api.js");
var AUDIO_JS = path.join(WEB, "v1", "v1_audio.js");
var SCENE_JS = path.join(WEB, "v1", "v1_scene.js");
var HTML = fs.readFileSync(HTML_PATH, "utf8");
var UI_SRC = fs.readFileSync(UI_JS, "utf8");
var STEMS = ["melody", "harmony", "chords", "bass", "source", "air"];

// values made inside the vm have another realm's Array/Object prototypes: compare them as JSON
function eq(a, b, msg) { assert.strictEqual(JSON.stringify(a), JSON.stringify(b), msg); }
var tests = [];
function test(name, fn) { tests.push({ name: name, fn: fn }); }
function flush(n) {
  var p = Promise.resolve();
  for (var i = 0; i < (n || 12); i++) p = p.then(function () { return new Promise(function (r) { setImmediate(r); }); });
  return p;
}
function copy(o) { return JSON.parse(JSON.stringify(o)); }

// ---------------------------------------------------------------- the HTML
function parseTags(html) {
  var out = [];
  var body = html.slice(html.indexOf("<body"));
  var re = /<([a-zA-Z][a-zA-Z0-9]*)(\s[^<>]*)?>/g, m;
  while ((m = re.exec(body))) {
    var attrs = {}, are = /([a-zA-Z_:][-a-zA-Z0-9_:.]*)(?:\s*=\s*"([^"]*)")?/g, a;
    while ((a = are.exec(m[2] || ""))) attrs[a[1].toLowerCase()] = a[2] === undefined ? "" : a[2];
    var rest = body.slice(m.index + m[0].length);
    out.push({ tag: m[1].toUpperCase(), attrs: attrs, text: rest.slice(0, rest.indexOf("<")) });
  }
  return out;
}
var TAGS = parseTags(HTML);
var HTML_IDS = TAGS.filter(function (t) { return t.attrs.id; }).map(function (t) { return t.attrs.id; });

// ---------------------------------------------------------------- fake DOM
function recordingCtx() {
  var calls = [], args = [], store = {};
  var target = {};
  var p = new Proxy(target, {
    get: function (o, k) {
      if (k === "_calls") return calls;
      if (k === "_args") return args;
      if (k in store) return store[k];
      if (k === "createLinearGradient" || k === "createRadialGradient") return function () { calls.push(k); return { addColorStop: function () {} }; };
      if (k === "measureText") return function (s) { calls.push(k); return { width: String(s).length * 7 }; };
      if (k === "getImageData" || k === "createImageData") return function (x, y, w, h) { return { data: new Uint8ClampedArray(4 * (w || 1) * (h || 1)), width: w, height: h }; };
      if (k === "canvas") return undefined;
      if (typeof k === "symbol") return undefined;
      return function () { calls.push(k); args.push([k].concat([].slice.call(arguments))); };
    },
    set: function (o, k, v) { store[k] = v; return true; }
  });
  return p;
}
function makeEl(tag, attrs, doc) {
  attrs = attrs || {};
  var el = {
    tagName: tag, id: attrs.id || "", attrs: Object.assign({}, attrs), listeners: {}, children: [],
    style: {}, dataset: {}, hidden: "hidden" in attrs, disabled: "disabled" in attrs, type: attrs.type || "",
    value: attrs.value !== undefined ? attrs.value : "", open: false, _text: "",
    clientWidth: 0, clientHeight: 0, ownerDocument: doc,
    setAttribute: function (k, v) { this.attrs[k] = String(v); },
    getAttribute: function (k) { return k in this.attrs ? this.attrs[k] : null; },
    removeAttribute: function (k) { delete this.attrs[k]; },
    hasAttribute: function (k) { return k in this.attrs; },
    addEventListener: function (t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); },
    removeEventListener: function (t, f) { var l = this.listeners[t] || []; var i = l.indexOf(f); if (i >= 0) l.splice(i, 1); },
    dispatch: function (t, ev) {
      ev = ev || {};
      if (!ev.target) ev.target = this;
      if (!ev.preventDefault) ev.preventDefault = function () { ev.defaultPrevented = true; };
      if (!ev.stopPropagation) ev.stopPropagation = function () {};
      var r = [];
      (this.listeners[t] || []).slice().forEach(function (f) { r.push(f(ev)); });
      return r;
    },
    click: function () { return this.dispatch("click", {}); },
    appendChild: function (c) { this.children.push(c); return c; },
    focus: function () {}, setPointerCapture: function () {}, releasePointerCapture: function () {},
    querySelector: function () { return null; },
    getBoundingClientRect: function () {
      var w = this.width ? this.width / 2 : 200, h = this.height ? this.height / 2 : 100;
      return { left: 0, top: 0, width: w, height: h, right: w, bottom: h };
    }
  };
  Object.defineProperty(el, "textContent", { get: function () { return this._text; }, set: function (v) { this._text = String(v); } });
  Object.defineProperty(el, "className", { get: function () { return this.attrs["class"] || ""; }, set: function (v) { this.attrs["class"] = String(v); } });
  el.classList = {
    add: function (c) { var l = el.className.split(/\s+/).filter(Boolean); if (l.indexOf(c) < 0) l.push(c); el.className = l.join(" "); },
    remove: function (c) { el.className = el.className.split(/\s+/).filter(function (x) { return x && x !== c; }).join(" "); },
    contains: function (c) { return el.className.split(/\s+/).indexOf(c) >= 0; },
    toggle: function (c) { if (el.classList.contains(c)) el.classList.remove(c); else el.classList.add(c); }
  };
  if (tag === "CANVAS") {
    el.width = Number(attrs.width) || 300; el.height = Number(attrs.height) || 150;
    var ctx = recordingCtx();
    el.getContext = function () { return ctx; };
    el._ctx = ctx;
  }
  return el;
}
function makeDoc() {
  var doc = { title: "", byId: {}, listeners: {}, readyState: "complete", hidden: false };
  TAGS.forEach(function (t) { if (t.attrs.id) { var e = doc.byId[t.attrs.id] = makeEl(t.tag, t.attrs, doc); e._text = t.text || ""; } });
  doc.lookups = [];
  doc.getElementById = function (id) { doc.lookups.push(id); return doc.byId[id] || null; };
  doc.createElement = function (tag) { return makeEl(String(tag).toUpperCase(), {}, doc); };
  doc.documentElement = makeEl("HTML", {}, doc);
  doc.body = makeEl("BODY", {}, doc);
  doc.addEventListener = function (t, f) { (doc.listeners[t] = doc.listeners[t] || []).push(f); };
  doc.querySelectorAll = function () { return []; };
  return doc;
}
// The guide panel opens by itself on a first visit; most tests are about the page under it, so their storage says it
// was already dismissed. opts.fresh = a first visit (empty storage).
function makeWindow(doc, search, opts) {
  opts = opts || {};
  var w = { document: doc, listeners: {}, devicePixelRatio: 2, location: { search: search || "" },
            console: { error: function () {}, log: function () {}, warn: function () {} },
            _ls: opts.fresh ? {} : { "duet.v1.welcome": "seen" } };
  w.localStorage = { getItem: function (k) { return k in w._ls ? w._ls[k] : null; }, setItem: function (k, v) { w._ls[k] = String(v); } };
  w.addEventListener = function (t, f) { (w.listeners[t] = w.listeners[t] || []).push(f); };
  w.removeEventListener = function () {};
  w.dispatch = function (t, ev) {
    ev = ev || {};
    if (!ev.preventDefault) ev.preventDefault = function () { ev.defaultPrevented = true; };
    var r = [];
    (w.listeners[t] || []).slice().forEach(function (f) { r.push(f(ev)); });
    return r;
  };
  return w;
}

// ---------------------------------------------------------------- realistic server JSON
var K = 32, BPM = 96, SPB = 60 / BPM;
var DEFAULTS = { tempo: 1.0, transpose: 0, warmth: 0.5, perc: 1.0, density: 0.5, space: 0.3, air: 0.0, air_kind: "none",
                 texture: "block", voice: "v1", source_level: 0.6, seed: 0 };
var PRISMS = [
  { id: "morning", title_zh: "清晨", title_en: "Morning", desc_zh: "明亮、轻、稍快", desc_en: "Bright, light, a bit quicker",
    settings: Object.assign({}, DEFAULTS, { tempo: 1.08, warmth: 0.25, density: 0.45, texture: "arp" }) },
  { id: "focus", title_zh: "专注", title_en: "Focus", desc_zh: "稀疏、稳、少鼓", desc_en: "Sparse, steady, little drum",
    settings: Object.assign({}, DEFAULTS, { tempo: 0.95, density: 0.25, perc: 0.2, texture: "pad" }) },
  { id: "rainy", title_zh: "雨天", title_en: "Rainy", desc_zh: "温暖、带雨声", desc_en: "Warm, with rain",
    settings: Object.assign({}, DEFAULTS, { warmth: 0.75, air: 0.5, air_kind: "rain", texture: "epiano" }) },
  { id: "night", title_zh: "深夜", title_en: "Night", desc_zh: "慢、暗、空间大", desc_en: "Slow, dark, roomy",
    settings: Object.assign({}, DEFAULTS, { tempo: 0.8, warmth: 0.9, space: 0.7, density: 0.3, texture: "pad" }) }
];
var INFO = {
  version: "1.0.0",
  demos: [{ id: "bach", title_zh: "巴赫众赞歌", title_en: "Bach chorale" },
          { id: "pop", title_zh: "流行抒情", title_en: "Lyrical pop" },
          { id: "jazz", title_zh: "深夜爵士", title_en: "Late-night jazz" }],
  prisms: PRISMS, default_settings: DEFAULTS, stems: STEMS,
  device: { servo: false, oled: false, note: "firmware duet_live ignores SERVO; protocol v2 has no OLED text frame" }
};
var ROMAN = ["I", "ii", "iii", "IV", "V", "vi", "vii°"], NAMES = ["G", "Am", "Bm", "C", "D", "Em", "F#dim"];
var PROG = [0, 3, 4, 0, 5, 3, 4, 0];
function skeleton() {
  var bt = []; for (var k = 0; k <= K; k++) bt.push(+(k * SPB).toFixed(4));
  var mel = []; for (var i = 0; i < K; i++) mel.push({ on: bt[i], off: bt[i + 1], midi: 67 + [0, 2, 4, 7][i % 4], b_on: i, b_off: i + 1 });
  var chroma = []; for (var j = 0; j < K; j++) { var r = new Array(12).fill(0); r[0] = 0.5; r[4] = 0.3; r[7] = 0.2; chroma.push(r); }
  return { id: "a1b2c3d4e5f6", source: { kind: "demo", name: "bach" }, duration: bt[K], bpm: BPM, M: 4, beat_times: bt,
           tonic: 7, mode: "major", key_name: "G major", key_confidence: 0.8, melody: mel, chroma: chroma, has_audio: true };
}
function harmony() {
  var chords = [], ten = [], sur = [];
  for (var k = 0; k < K; k++) {
    var z = PROG[Math.floor(k / 4) % PROG.length];
    var b = new Array(7).fill(0.02); b[z] = 0.88;
    chords.push({ k: k, z: z, roman: ROMAN[z], name: NAMES[z], p: 0.88, belief: b });
    ten.push(z === 4 ? 0.8 : z === 0 ? 0.15 : 0.45);
    sur.push(k % 4 === 0 ? 0.4 : 0.1);
  }
  return { chords: chords, tension: ten, surprise: sur, parts: { tension_terms: [] } };
}
var renderN = 0;
function makeRender(session, settings, loop, cycle) {
  settings = Object.assign({}, DEFAULTS, settings || {});
  var tempo = settings.tempo || 1, H = harmony();
  var b0 = loop ? loop.bar0 * 4 : 0, b1 = loop ? loop.bar1 * 4 : K;
  var bt = []; for (var k = b0; k <= b1; k++) bt.push(+((k - b0) * SPB / tempo).toFixed(4));
  var dur = bt[bt.length - 1], frames = [];
  for (var f = 0; f < Math.ceil(dur * 20); f++) {
    var t = f / 20, bf = t / (SPB / tempo), beat = b0 + Math.floor(bf), kk = Math.min(K - 1, beat), z = H.chords[kk].z;
    var lev = {}; STEMS.forEach(function (s, i) { lev[s] = 0.1 + 0.05 * i; });
    var ten = H.tension[kk];
    frames.push({ t: t, beat: beat, bar: Math.floor(beat / 4), phase: bf - Math.floor(bf), chord: { z: z, roman: ROMAN[z], name: NAMES[z] },
                  tension: ten, surprise: H.surprise[kk], levels: lev,
                  servo_deg: Math.max(70, Math.min(110, Math.round(90 + 20 * (2 * ten - 1)))),
                  oled: [NAMES[z] + " " + ROMAN[z], "bar " + (Math.floor(beat / 4) + 1), "T " + ten.toFixed(2), "G major"] });
  }
  renderN++;
  return { render_id: "r" + renderN, session: session, settings: settings, sr: 22050, duration: dur, stems: STEMS.slice(),
           frames_hz: 20, frames: frames, beat_times: bt, loop: loop || null, cycle: cycle || 0 };
}
var keysCounter = 0;
// The routing table both fakes use (fake api in part 1, fake fetch in part 2).
function route(method, p, body, state) {
  if (method === "GET" && p === "/api/v1/info") return copy(INFO);
  if (method === "GET" && p === "/api/v1/context") return { context: { time_of_day: "night", energy: 0.5, cognitive_load: 0.5, preset: null }, settings: copy(DEFAULTS) };
  if (method === "POST" && p === "/api/v1/context") {
    var pr = PRISMS.filter(function (x) { return x.id === (body.context && body.context.preset); })[0];
    return { context: body.context, settings: copy(pr ? pr.settings : DEFAULTS) };
  }
  if (method === "POST" && (p === "/api/v1/open" || p.indexOf("/api/v1/upload") === 0)) return { session: "s1", skeleton: skeleton(), harmony: harmony() };
  if (method === "POST" && p === "/api/v1/render") return makeRender(body.session, body.settings, body.loop, body.cycle);
  if (method === "POST" && p === "/api/v1/ab") {
    return { cdr061: makeRender(body.session, Object.assign({}, body.settings, { voice: "cdr061" })), v1: makeRender(body.session, Object.assign({}, body.settings, { voice: "v1" })) };
  }
  if (method === "POST" && p === "/api/v1/keys/start") return { keys: "k" + (++keysCounter) };
  if (method === "POST" && p === "/api/v1/keys/note") return { harmony: [body.midi - 3, body.midi - 8], chord: { z: 0, roman: "I", name: "G" }, tension: 0.2 };
  if (method === "POST" && p === "/api/v1/feedback") {
    state.hist = state.hist || [];
    state.hist.push({ n: state.hist.length + 1, score: 0.2 * state.hist.length + (body.verdict === "like" ? 0.5 : -0.2), verdict: body.verdict });
    var s = Object.assign({}, body.settings);
    if (body.verdict === "dislike") { s.density = Math.max(0, s.density - 0.3); s.texture = s.texture === "pad" ? "arp" : "pad"; s.seed = (s.seed || 0) + 1; }
    return { settings: s, variant: state.hist.length, history: copy(state.hist), weights: {} };
  }
  if (method === "POST" && p === "/api/v1/clientlog") return {};
  throw new Error("no route " + method + " " + p);
}

// ---------------------------------------------------------------- recording fakes for part 1
function makeFakes() {
  var state = { calls: [], fails: [], hold: {}, held: [] };
  var api = {
    get: function (p) { state.calls.push({ m: "GET", p: p }); return reply("GET", p, {}); },
    post: function (p, b) { state.calls.push({ m: "POST", p: p, b: copy(b === undefined ? {} : b) }); return reply("POST", p, b || {}); },
    upload: function (name, bytes) { state.calls.push({ m: "POST", p: "/api/v1/upload?name=" + name, bytes: bytes }); return reply("POST", "/api/v1/upload", {}); },
    stemUrl: function (r, s) { return "/api/v1/stem?render=" + r + "&stem=" + s; },
    fail: function (e, where) { state.fails.push({ where: where, msg: String(e && e.message || e) }); },
    onError: function () {}
  };
  function reply(m, p, b) {
    var out;
    try { out = route(m, p, b, state); } catch (e) { return Promise.reject(e); }
    if (state.hold[p]) return new Promise(function (res) { state.held.push({ p: p, b: b, release: function () { res(out); } }); });
    return new Promise(function (res) { setImmediate(function () { res(out); }); });
  }
  var mix = {}; STEMS.forEach(function (s) { mix[s] = { mute: false, solo: false, gain: 1 }; });
  var A = { calls: [], pos: 0, playing: false, loaded: null, ev: {} };
  function rec(name) { return function () { A.calls.push([name].concat([].slice.call(arguments))); }; }
  var audio = {
    ensure: function () { A.calls.push(["ensure"]); return Promise.resolve(); },
    ready: function () { return A.ready !== false; },
    info: function () { return { state: A.ready === false ? "suspended" : "running", sampleRate: 48000, audioWorklet: true }; },
    load: function (r) { A.calls.push(["load", r]); A.playing = false; A.loaded = r; return Promise.resolve(r); },
    play: function (off) { A.calls.push(["play", off]); if (!A.loaded) throw new Error("nothing loaded"); A.playing = true; A.pos = off || 0; },
    stop: function () { A.calls.push(["stop"]); A.playing = false; A.pos = 0; },
    isPlaying: function () { return A.playing; },
    position: function () { return A.playing ? A.pos : 0; },
    duration: function () { return A.loaded ? A.loaded.duration : 0; },
    setLoop: rec("setLoop"),
    queueNext: function (r) { A.calls.push(["queueNext", r]); return Promise.resolve(r); },
    setMute: function (s, v) { A.calls.push(["setMute", s, v]); mix[s].mute = !!v; },
    setSolo: function (s) { A.calls.push(["setSolo", s]); STEMS.forEach(function (x) { mix[x].solo = x === s; }); },
    getMix: function () { return copy(mix); },
    setGain: rec("setGain"),
    setLive: rec("setLive"),
    spectrum: function () { return new Uint8Array(64); },
    level: function () { return 0.3; }, stemLevel: function () { return 0.2; },
    keyDown: function (m, h, v) { A.calls.push(["keyDown", m, h, v]); return true; },
    keyUp: rec("keyUp"),
    recordStart: function () { A.calls.push(["recordStart"]); return Promise.resolve(); },
    recordStop: function () { A.calls.push(["recordStop"]); return Promise.resolve({ name: "mic.wav", bytes: new ArrayBuffer(48) }); },
    on: function (e, f) { (A.ev[e] = A.ev[e] || []).push(f); }
  };
  var SC = { calls: [], ringFns: [] };
  var scene = {
    mount: function (c) { SC.calls.push(["mount", c]); }, resize: function () { SC.calls.push(["resize"]); },
    setData: function (d) { SC.calls.push(["setData", d]); }, setFrame: function (f, p) { SC.calls.push(["setFrame", f, p]); },
    setSpectrum: function () { SC.calls.push(["setSpectrum"]); }, setMix: function (m) { SC.calls.push(["setMix", m]); },
    pulse: function (s, m, v) { SC.calls.push(["pulse", s, m, v]); }, setStyle: function (o) { SC.calls.push(["setStyle", o]); },
    tick: function (n) { SC.calls.push(["tick", n]); }, onRingClick: function (fn) { SC.ringFns.push(fn); }, _: {}
  };
  return { api: api, audio: audio, scene: scene, state: state, A: A, SC: SC };
}

// ---------------------------------------------------------------- a world: page + ui + fakes, time driven here
function makeWorld(opts) {
  opts = opts || {};
  var doc = makeDoc(), win = makeWindow(doc, opts.search, opts);
  if (opts.ls) win._ls = opts.ls;
  if (opts.storageThrows) {
    Object.defineProperty(win, "localStorage", { get: function () { throw new Error("SecurityError: storage is blocked"); } });
  }
  var fk = opts.fakes || makeFakes();
  var clock = { now: 1700000000000, timers: [], rafs: [], seq: 0 };
  var ctx = vm.createContext(win);
  win.window = win;
  win.module = { exports: {} };     // node mode: the ui does not start by itself
  win.DuetV1 = { api: fk.api, audio: fk.audio, scene: fk.scene };
  win.setTimeout = setTimeout; win.clearTimeout = clearTimeout;
  vm.runInContext(UI_SRC, ctx, { filename: "v1_ui.js" });
  var ui = win.module.exports;
  ui._env.setTimeout = function (f, ms) { var id = ++clock.seq; clock.timers.push({ id: id, at: clock.now + (ms || 0), f: f }); return id; };
  ui._env.clearTimeout = function (id) { clock.timers = clock.timers.filter(function (t) { return t.id !== id; }); };
  ui._env.raf = function (f) { clock.rafs.push(f); return clock.rafs.length; };
  ui._env.now = function () { return clock.now; };
  ui._env.search = function () { return opts.search || ""; };
  function advance(ms) {
    var end = clock.now + ms;
    for (;;) {
      clock.timers.sort(function (a, b) { return a.at - b.at; });
      var t = clock.timers[0];
      if (!t || t.at > end) break;
      clock.timers.shift(); clock.now = t.at; t.f();
    }
    clock.now = end;
  }
  function frames(n, dt) {
    for (var i = 0; i < n; i++) {
      var fs2 = clock.rafs; clock.rafs = [];
      clock.now += dt || 16;
      if (fk.A.playing) fk.A.pos += (dt || 16) / 1000;
      fs2.forEach(function (f) { f(clock.now); });
    }
  }
  return { doc: doc, win: win, ui: ui, fk: fk, clock: clock, advance: advance, frames: frames,
           el: function (id) { return doc.byId[id]; },
           posts: function (p) { return fk.state.calls.filter(function (c) { return c.m === "POST" && c.p === p; }); } };
}
function audioCalls(w, name) { return w.fk.A.calls.filter(function (c) { return c[0] === name; }); }
function noFails(w) { eq(w.fk.state.fails, [], "api.fail was called: " + JSON.stringify(w.fk.state.fails)); }
async function openedWorld(opts) {
  var w = makeWorld(opts);
  await w.ui.init();
  await flush();
  w.el("demo-0").click();
  await flush(20);
  return w;
}

// ================================================================ static checks
test("node --check v1_ui.js and every inline script of v1.html", function () {
  cp.execFileSync(process.execPath, ["--check", UI_JS]);
  var inl = [], re = /<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/g, m;
  while ((m = re.exec(HTML))) inl.push(m[1]);
  inl.forEach(function (src, i) { new vm.Script(src, { filename: "v1.html inline script " + i }); });   // parse only
  var srcs = TAGS.filter(function (t) { return t.tag === "SCRIPT"; }).map(function (t) { return t.attrs.src; });
  eq(srcs, ["/v1/static/v1_api.js", "/v1/static/v1_audio.js", "/v1/static/v1_scene.js", "/v1/static/v1_ui.js"]);
});

test("every id used in v1_ui.js exists in v1.html, ids are unique", function () {
  var dup = HTML_IDS.filter(function (id, i) { return HTML_IDS.indexOf(id) !== i; });
  eq(dup, [], "duplicate ids");
  var w = makeWorld();
  var IDS = w.ui.IDS;
  var lacking = IDS.filter(function (id) { return HTML_IDS.indexOf(id) < 0; });
  eq(lacking, [], "declared in v1_ui.js but missing in v1.html");
  var lits = [], re = /\$\("([^"]+)"\)/g, m;
  while ((m = re.exec(UI_SRC))) lits.push(m[1]);
  var undeclared = lits.filter(function (id) { return IDS.indexOf(id) < 0; });
  eq(undeclared, [], "$() of an id not in IDS");
  // dynamic names
  ["demo-0", "demo-2", "prism-3", "prism-3-t", "prism-3-d", "sl-air", "out-air"].concat(STEMS.map(function (s) { return "stem-" + s; }))
    .forEach(function (id) { assert.ok(IDS.indexOf(id) >= 0, id); });
  Object.keys(w.ui._.STATIC).concat(Object.keys(w.ui._.ARIA)).forEach(function (id) { assert.ok(IDS.indexOf(id) >= 0, id); });
});

test("no external URLs, no alert/confirm/prompt in v1.html and v1_ui.js", function () {
  [HTML, UI_SRC].forEach(function (src, i) {
    assert.ok(!/https?:\/\//.test(src), (i ? "v1_ui.js" : "v1.html") + " contains http(s)://");
    assert.ok(!/\balert\(|\bconfirm\(|\bprompt\(/.test(src), "alert/confirm/prompt");
  });
});

test("dictionary: every key has zh and en; every static/aria key exists", function () {
  var w = makeWorld(), D = w.ui.DICT;
  Object.keys(D).forEach(function (k) {
    assert.ok(typeof D[k].zh === "string" && D[k].zh.length, k + " zh");
    assert.ok(typeof D[k].en === "string" && D[k].en.length, k + " en");
  });
  var S = w.ui._.STATIC, A = w.ui._.ARIA;
  Object.keys(S).forEach(function (id) { assert.ok(D[S[id]], "STATIC " + id + " -> " + S[id]); });
  Object.keys(A).forEach(function (id) { assert.ok(D[A[id]], "ARIA " + id + " -> " + A[id]); });
  // every t("key") literal used in the code exists
  var re = /\bt\("([a-z0-9_]+)"[,)]/g, m;
  while ((m = re.exec(UI_SRC))) assert.ok(D[m[1]], "t(" + m[1] + ")");
  // the like/dislike words the contract fixes
  assert.strictEqual(D.like.zh, "舒服"); assert.strictEqual(D.dislike.zh, "换个味");
  assert.strictEqual(D.like.en, "Feels good"); assert.strictEqual(D.dislike.en, "Change it");
});

test("padToSettings: monotonic, inside contract 3.4 ranges, keeps the rest of base", function () {
  var w = makeWorld(), pts = w.ui.padToSettings;
  var base = Object.assign({}, DEFAULTS, { transpose: 3, space: 0.6, voice: "cdr061", air: 0.4, air_kind: "rain" });
  var prevW = -1, prevD = -1, prevP = -1, prevT = -1;
  for (var i = 0; i <= 20; i++) {
    var u = i / 20;
    var a = pts(u, 0.5, base), b = pts(0.5, u, base);
    assert.ok(a.warmth >= prevW - 1e-12, "warmth monotonic in x"); prevW = a.warmth;
    assert.ok(b.density >= prevD - 1e-12, "density monotonic in y"); prevD = b.density;
    assert.ok(b.perc >= prevP - 1e-12, "perc monotonic in y"); prevP = b.perc;
    assert.ok(b.tempo >= prevT - 1e-12, "tempo monotonic in y"); prevT = b.tempo;
    [a, b].forEach(function (s) {
      assert.ok(s.warmth >= 0.15 - 1e-9 && s.warmth <= 0.9 + 1e-9);
      assert.ok(s.density >= 0.1 - 1e-9 && s.density <= 0.9 + 1e-9);
      assert.ok(s.perc >= 0.1 - 1e-9 && s.perc <= 1.0 + 1e-9);
      assert.ok(s.tempo >= 0.6 && s.tempo <= 1.4 && s.tempo >= 0.8 - 1e-9 && s.tempo <= 1.15 + 1e-9);
      assert.ok(["block", "arp", "epiano", "pad", "sparse"].indexOf(s.texture) >= 0);
      assert.strictEqual(s.transpose, 3); assert.strictEqual(s.space, 0.6); assert.strictEqual(s.voice, "cdr061");
      assert.strictEqual(s.air_kind, "rain");
    });
  }
  assert.ok(pts(0, 0, base).warmth < pts(1, 0, base).warmth);
  assert.ok(["arp", "block"].indexOf(pts(0.05, 0.5, base).texture) >= 0, "cold -> arp/block");
  assert.ok(["epiano", "pad"].indexOf(pts(0.95, 0.5, base).texture) >= 0, "warm -> epiano/pad");
  var out = pts(-5, 9, {});
  assert.ok(out.warmth === 0.15 && Math.abs(out.density - 0.9) < 1e-9, "clamped input");
  assert.strictEqual(pts(NaN, NaN, null).tempo >= 0.8, true);
});

test("keyToMidi: white keys walk the major scale from the tonic, black keys fill in, octave shift", function () {
  var w = makeWorld(), km = w.ui._.keyToMidi;
  eq("asdfghjk".split("").map(function (k) { return km(k, 0, 0); }), [60, 62, 64, 65, 67, 69, 71, 72]);
  eq("wetyu".split("").map(function (k) { return km(k, 0, 0); }), [61, 63, 66, 68, 70]);
  assert.strictEqual(km("a", 7, 0), 67); assert.strictEqual(km("a", 7, -1), 55); assert.strictEqual(km("q", 0, 0), null);
});

// ================================================================ behaviour with fakes
test("init does not throw, asks /api/v1/info, fills demos and prisms, honest device caption", async function () {
  var w = makeWorld();
  await w.ui.init();
  await flush();
  noFails(w);
  assert.ok(w.fk.state.calls.some(function (c) { return c.m === "GET" && c.p === "/api/v1/info"; }));
  assert.strictEqual(w.el("demo-0").hidden, false); assert.strictEqual(w.el("demo-0").textContent, "巴赫众赞歌");
  assert.strictEqual(w.el("prism-3-t").textContent, "深夜"); assert.strictEqual(w.el("prism-0-d").textContent, "明亮、轻、稍快");
  assert.strictEqual(w.el("dev-caption").textContent, "预览。板子固件还不认这两条指令。");
  assert.strictEqual(w.el("play-btn").disabled, true, "play disabled before anything is loaded");
  assert.ok(w.fk.SC.calls.some(function (c) { return c[0] === "mount"; }), "scene mounted");
  assert.ok(w.el("status-text").textContent.length > 0);
});

test("missing ids are reported once, not thrown", async function () {
  var w = makeWorld();
  delete w.doc.byId["ro-chord"]; delete w.doc.byId["servo-canvas"];
  await w.ui.init();
  await flush();
  w.frames(10);
  var miss = w.fk.state.fails.filter(function (f) { return /missing/.test(f.msg); });
  assert.strictEqual(miss.length, 1, JSON.stringify(w.fk.state.fails));
  assert.ok(/ro-chord/.test(miss[0].msg) && /servo-canvas/.test(miss[0].msg));
});

test("demo click -> open -> render -> audio.load(render) -> plays", async function () {
  var w = await openedWorld();
  noFails(w);
  var open = w.posts("/api/v1/open");
  assert.strictEqual(open.length, 1); eq(open[0].b, { demo: "bach" });
  var rnd = w.posts("/api/v1/render");
  assert.strictEqual(rnd.length, 1); assert.strictEqual(rnd[0].b.session, "s1");
  var loads = audioCalls(w, "load");
  assert.strictEqual(loads.length, 1); assert.ok(loads[0][1].render_id && loads[0][1].frames.length > 100);
  assert.ok(audioCalls(w, "ensure").length >= 1, "ensure() called on the click");
  eq(audioCalls(w, "play")[0], ["play", 0]);
  assert.strictEqual(w.el("play-btn").disabled, false);
  assert.strictEqual(w.el("play-btn").textContent, "停止");
  var sd = w.fk.SC.calls.filter(function (c) { return c[0] === "setData"; });
  assert.ok(sd.length >= 2 && sd[sd.length - 1][1].render && sd[sd.length - 1][1].skeleton.tonic === 7);
  assert.strictEqual(w.el("ro-key").textContent, "G 大调");
  assert.ok(audioCalls(w, "setLive").some(function (c) { return c[1].warmth === 0 && c[1].space === 0; }), "live layer reset after a render");
});

test("play button stops and resumes at the same place", async function () {
  var w = await openedWorld();
  w.frames(60, 50);     // 3 s
  var here = w.fk.A.pos;
  w.el("play-btn").click(); await flush();
  assert.strictEqual(w.fk.A.playing, false);
  w.el("play-btn").click(); await flush();
  var last = audioCalls(w, "play").pop();
  assert.ok(Math.abs(last[1] - here) < 1e-6, "resumed at " + last[1] + " not " + here);
  noFails(w);
});

test("prism click posts a render with that prism's settings", async function () {
  var w = await openedWorld();
  w.el("prism-3").click();
  await flush(20);
  var r = w.posts("/api/v1/render").pop();
  ["tempo", "warmth", "space", "density", "texture"].forEach(function (k) { assert.strictEqual(r.b.settings[k], PRISMS[3].settings[k], k); });
  assert.strictEqual(w.el("prism-3").getAttribute("aria-pressed"), "true");
  noFails(w);
});

test("prism without settings in info asks /api/v1/context for them", async function () {
  var fk = makeFakes();
  var w = makeWorld({ fakes: fk });
  var origGet = fk.api.get;
  fk.api.get = function (p) { return origGet(p).then(function (j) { if (p === "/api/v1/info") j.prisms = ["morning", "focus", "rainy", "night"]; return j; }); };
  await w.ui.init(); await flush();
  w.el("demo-0").click(); await flush(20);
  assert.strictEqual(w.el("prism-1-t").textContent, "专注");
  w.el("prism-1").click(); await flush(20);
  var c = w.posts("/api/v1/context").pop();
  assert.strictEqual(c.b.context.preset, "focus");
  assert.strictEqual(w.posts("/api/v1/render").pop().b.settings.perc, PRISMS[1].settings.perc);
  noFails(w);
});

test("pad drag: instant setLive/setStyle, debounced render, at most one in flight, newest replaces queued", async function () {
  var w = await openedWorld();
  var c = w.el("pad-canvas");            // 560x380 -> rect 280x190
  var n0 = w.posts("/api/v1/render").length, live0 = audioCalls(w, "setLive").length;
  c.dispatch("pointerdown", { clientX: 20, clientY: 20, pointerId: 1 });
  for (var i = 0; i < 6; i++) { c.dispatch("pointermove", { clientX: 30 + i * 30, clientY: 30 + i * 10, pointerId: 1 }); w.advance(100); }
  assert.strictEqual(w.posts("/api/v1/render").length, n0, "no render while moving");
  assert.ok(audioCalls(w, "setLive").length >= live0 + 7, "setLive on every move");
  assert.ok(w.fk.SC.calls.filter(function (x) { return x[0] === "setStyle"; }).length >= 7, "setStyle on every move");
  w.fk.state.hold["/api/v1/render"] = true;
  w.advance(400); await flush();
  assert.strictEqual(w.posts("/api/v1/render").length, n0 + 1, "one render after the pause");
  // two more drags while the first is in flight
  c.dispatch("pointermove", { clientX: 250, clientY: 10, pointerId: 1 }); w.advance(400); await flush();
  c.dispatch("pointermove", { clientX: 260, clientY: 180, pointerId: 1 }); w.advance(400); await flush();
  c.dispatch("pointerup", { pointerId: 1 });
  assert.strictEqual(w.posts("/api/v1/render").length, n0 + 1, "never more than one in flight");
  assert.strictEqual(w.fk.state.held.length, 1);
  w.fk.state.hold["/api/v1/render"] = false;
  var loadsBefore = audioCalls(w, "load").length;
  w.fk.state.held.shift().release(); await flush(20);
  var all = w.posts("/api/v1/render");
  assert.strictEqual(all.length, n0 + 2, "exactly one follow-up for the two queued moves");
  var last = all[all.length - 1].b.settings;
  assert.ok(last.density < 0.2 && last.warmth > 0.8, "the follow-up carries the newest pad position: " + JSON.stringify(last));
  assert.strictEqual(audioCalls(w, "load").length, loadsBefore + 1, "the stale render is not loaded");
  noFails(w);
});

test("a new render while playing continues at the same musical place", async function () {
  var w = await openedWorld();
  w.frames(80, 50);   // 4 s at tempo 1
  w.el("sl-tempo").value = "0.8";
  w.el("sl-tempo").dispatch("input", {});
  w.advance(400); await flush(20);
  var plays = audioCalls(w, "play"), last = plays[plays.length - 1][1];
  assert.ok(Math.abs(last - 4 / 0.8) < 0.15, "position mapped by duration ratio: " + last);
  noFails(w);
});

test("keydown 'a' -> keys/start, keys/note, own note at once, then the returned harmony; repeat ignored", async function () {
  var w = await openedWorld();
  w.win.dispatch("keydown", { key: "a", code: "KeyA", target: w.doc.body });
  var kd = audioCalls(w, "keyDown");
  eq(kd[0], ["keyDown", 67, [], "v1"], "own note immediately (tonic G -> 67): " + JSON.stringify(kd));
  await flush(20);
  assert.strictEqual(w.posts("/api/v1/keys/start").length, 1);
  eq(w.posts("/api/v1/keys/start")[0].b, { tonic: 7, voice: "v1" });
  var notes = w.posts("/api/v1/keys/note");
  assert.strictEqual(notes.length, 1); assert.strictEqual(notes[0].b.midi, 67); assert.ok(notes[0].b.keys);
  kd = audioCalls(w, "keyDown").map(function (c) { return c[1]; });
  assert.ok(kd.indexOf(64) >= 0 && kd.indexOf(59) >= 0, "harmony midis played: " + JSON.stringify(kd));
  assert.ok(w.fk.SC.calls.some(function (c) { return c[0] === "pulse" && c[2] === 67; }), "scene.pulse");
  w.win.dispatch("keydown", { key: "a", code: "KeyA", repeat: true, target: w.doc.body });
  await flush();
  assert.strictEqual(w.posts("/api/v1/keys/note").length, 1, "repeat ignored");
  w.win.dispatch("keyup", { key: "a", code: "KeyA", target: w.doc.body });
  var ups = audioCalls(w, "keyUp").map(function (c) { return c[1]; });
  eq(ups.sort(), [59, 64, 67], "key and its harmony released");
  // typing in a text input does not play; voice switch restarts keys; Z shifts octave
  w.win.dispatch("keydown", { key: "s", target: { tagName: "INPUT", type: "text" } });
  assert.strictEqual(audioCalls(w, "keyDown").length, 3);
  w.el("kv-061").click(); await flush();
  assert.strictEqual(w.posts("/api/v1/keys/start").pop().b.voice, "cdr061");
  w.win.dispatch("keydown", { key: "z", target: w.doc.body });
  w.win.dispatch("keydown", { key: "s", target: w.doc.body });
  eq(audioCalls(w, "keyDown").pop(), ["keyDown", 57, [], "cdr061"]);
  await flush(20);
  noFails(w);
});

test("key released before the answer: no harmony left hanging", async function () {
  var w = await openedWorld();
  w.fk.state.hold["/api/v1/keys/note"] = true;
  w.win.dispatch("keydown", { key: "d", target: w.doc.body });
  await flush();
  w.win.dispatch("keyup", { key: "d", target: w.doc.body });
  w.fk.state.held.forEach(function (h) { h.release(); });
  await flush();
  assert.strictEqual(audioCalls(w, "keyDown").length, 1);
  noFails(w);
});

test("same key pressed again before the first answer: every started note is released", async function () {
  var w = await openedWorld();
  w.fk.state.hold["/api/v1/keys/note"] = true;
  w.win.dispatch("keydown", { key: "f", target: w.doc.body }); await flush();
  w.win.dispatch("keyup", { key: "f", target: w.doc.body });
  w.win.dispatch("keydown", { key: "f", target: w.doc.body }); await flush();
  w.fk.state.held.forEach(function (h) { h.release(); }); await flush(10);
  w.win.dispatch("keyup", { key: "f", target: w.doc.body });
  var downs = audioCalls(w, "keyDown").map(function (c) { return c[1]; }), ups = audioCalls(w, "keyUp").map(function (c) { return c[1]; });
  downs.forEach(function (m) { assert.ok(ups.indexOf(m) >= 0, "note " + m + " never released; downs " + JSON.stringify(downs) + " ups " + JSON.stringify(ups)); });
  noFails(w);
});

test("info.prisms as the v1_state.PRISMS dict (flat settings + titles) works", async function () {
  var fk = makeFakes();
  var w = makeWorld({ fakes: fk });
  var origGet = fk.api.get;
  fk.api.get = function (p) {
    return origGet(p).then(function (j) {
      if (p === "/api/v1/info") { var d = {}; PRISMS.forEach(function (x) { d[x.id] = Object.assign({ title_zh: x.title_zh, title_en: x.title_en, desc_zh: x.desc_zh, desc_en: x.desc_en }, x.settings); }); j.prisms = d; }
      return j;
    });
  };
  await w.ui.init(); await flush();
  w.el("demo-0").click(); await flush(20);
  assert.strictEqual(w.el("prism-2-t").textContent, "雨天");
  w.el("prism-2").click(); await flush(20);
  assert.strictEqual(w.posts("/api/v1/context").length, 0, "settings taken from the dict");
  assert.strictEqual(w.posts("/api/v1/render").pop().b.settings.air_kind, "rain");
  noFails(w);
});

test("like/dislike posts feedback, re-renders with the returned settings, the curve gets a point", async function () {
  var w = await openedWorld();
  var n0 = w.posts("/api/v1/render").length;
  w.el("dislike-btn").click();
  assert.strictEqual(w.el("dislike-btn").disabled, true, "disabled while in flight");
  await flush(20);
  var fb = w.posts("/api/v1/feedback");
  assert.strictEqual(fb.length, 1); assert.strictEqual(fb[0].b.verdict, "dislike"); assert.strictEqual(fb[0].b.session, "s1");
  assert.ok(fb[0].b.context && fb[0].b.context.time_of_day && fb[0].b.settings.tempo);
  var r = w.posts("/api/v1/render");
  assert.strictEqual(r.length, n0 + 1);
  assert.ok(Math.abs(r[r.length - 1].b.settings.density - (fb[0].b.settings.density - 0.3)) < 1e-9, "returned settings rendered");
  assert.strictEqual(w.ui._.state.history.length, 1);
  assert.ok(w.el("curve-canvas")._ctx._calls.indexOf("arc") >= 0, "curve point drawn");
  w.el("like-btn").click(); await flush(20);
  assert.strictEqual(w.ui._.state.history.length, 2);
  assert.ok(/2/.test(w.el("fb-note").textContent));
  noFails(w);
});

test("A/B: posts /ab, plays 0.6.1, switching to 1.0 keeps the position", async function () {
  var w = await openedWorld();
  w.el("ab-btn").click(); await flush(20);
  var ab = w.posts("/api/v1/ab");
  assert.strictEqual(ab.length, 1); assert.strictEqual(ab[0].b.session, "s1");
  assert.strictEqual(audioCalls(w, "load").pop()[1].settings.voice, "cdr061");
  assert.strictEqual(w.el("ab-061").getAttribute("aria-pressed"), "true");
  w.frames(50, 50);
  var here = w.fk.A.pos;
  w.el("ab-v1").click(); await flush(20);
  assert.strictEqual(audioCalls(w, "load").pop()[1].settings.voice, "v1");
  var p = audioCalls(w, "play").pop()[1];
  assert.ok(Math.abs(p - here) < 0.05, "kept position " + p + " vs " + here);
  assert.strictEqual(w.el("ab-v1").getAttribute("aria-pressed"), "true");
  noFails(w);
});

test("Infinite Hold: drag bars on the chart, hold renders loop+cycle, queues the next cycle on every swap", async function () {
  var w = await openedWorld();
  var c = w.el("chart-canvas");   // 1600 wide -> rect 800; 32 beats = 8 bars
  c.dispatch("pointerdown", { clientX: 120, clientY: 50, pointerId: 2 });
  c.dispatch("pointermove", { clientX: 300, clientY: 50, pointerId: 2 });
  c.dispatch("pointerup", { pointerId: 2 });
  var sel = w.ui._.state.sel;
  assert.ok(sel && sel.b1 > sel.b0 && sel.b0 >= 0 && sel.b1 <= 8, JSON.stringify(sel));
  assert.strictEqual(w.el("hold-btn").disabled, false);
  assert.ok(/小节/.test(w.el("hold-range").textContent));
  w.el("hold-btn").click(); await flush(30);
  var rs = w.posts("/api/v1/render").filter(function (x) { return x.b.loop; });
  assert.strictEqual(rs.length, 2, "cycle 0 and the queued cycle 1");
  eq(rs[0].b.loop, { bar0: sel.b0, bar1: sel.b1 }); assert.strictEqual(rs[0].b.cycle, 0); assert.strictEqual(rs[1].b.cycle, 1);
  assert.ok(audioCalls(w, "setLoop").some(function (x) { return x[1] === true; }));
  var q = audioCalls(w, "queueNext"); assert.strictEqual(q.length, 1);
  w.fk.A.ev.swap.forEach(function (f) { f(q[0][1]); });
  await flush(20);
  rs = w.posts("/api/v1/render").filter(function (x) { return x.b.loop; });
  assert.strictEqual(rs.length, 3); assert.strictEqual(rs[2].b.cycle, 2);
  assert.ok(/2/.test(w.el("hold-range").textContent), "pass number shown");
  w.frames(30, 50);
  assert.strictEqual(w.el("hold-stop").hidden, false);
  w.el("hold-stop").click(); await flush(20);
  assert.ok(audioCalls(w, "setLoop").pop()[1] === false);
  assert.strictEqual(audioCalls(w, "load").pop()[1].loop, null, "back to the whole piece");
  noFails(w);
});

test("ring click and stem toggles mute/solo through audio and update scene.setMix", async function () {
  var w = await openedWorld();
  var fn = w.fk.SC.ringFns[0];
  assert.ok(fn, "onRingClick registered");
  fn("harmony", { solo: false, ring: "harmony", stems: ["harmony", "chords"] });
  var m = audioCalls(w, "setMute");
  eq(m.slice(-2), [["setMute", "harmony", true], ["setMute", "chords", true]]);
  assert.strictEqual(w.fk.SC.calls.filter(function (c) { return c[0] === "setMix"; }).pop()[1].chords.mute, true);
  assert.strictEqual(w.el("stem-chords").getAttribute("aria-pressed"), "false");
  fn("source", { solo: true, ring: "halo", stems: ["source", "air"] });
  var mx = w.fk.audio.getMix();
  assert.ok(!mx.source.mute && !mx.air.mute && mx.melody.mute && mx.bass.mute && mx.chords.mute, "halo solo = source + air only: " + JSON.stringify(mx));
  fn("source", { solo: true, ring: "halo", stems: ["source", "air"] });
  mx = w.fk.audio.getMix();
  assert.ok(STEMS.every(function (s) { return !mx[s].mute; }), "second solo click un-solos");
  w.el("stem-bass").dispatch("click", {});
  eq(audioCalls(w, "setMute").pop(), ["setMute", "bass", true]);
  w.el("stem-melody").dispatch("click", { altKey: true });
  eq(audioCalls(w, "setSolo").pop(), ["setSolo", "melody"]);
  noFails(w);
});

test("language switch changes visible strings without reload; ?lang=en starts in English", async function () {
  var w = await openedWorld();
  assert.strictEqual(w.el("t-in-h").textContent, "输入");
  assert.strictEqual(w.el("like-btn").textContent, "舒服");
  w.el("lang-en").click();
  assert.strictEqual(w.el("t-in-h").textContent, "Input");
  assert.strictEqual(w.el("t-now-h").textContent, "Now");
  assert.strictEqual(w.el("like-btn").textContent, "Feels good");
  assert.strictEqual(w.el("dislike-btn").textContent, "Change it");
  assert.strictEqual(w.el("demo-0").textContent, "Bach chorale");
  assert.strictEqual(w.el("prism-0-t").textContent, "Morning");
  assert.strictEqual(w.el("dev-caption").textContent, "Preview. The board firmware does not handle these yet.");
  assert.strictEqual(w.el("ro-key").textContent, "G major");
  assert.strictEqual(w.doc.title, "Duet 1.0");
  w.el("lang-zh").click();
  assert.strictEqual(w.el("t-in-h").textContent, "输入");
  var w2 = makeWorld({ search: "?lang=en" });
  await w2.ui.init(); await flush();
  assert.strictEqual(w2.el("t-tagline").textContent, w2.ui.DICT.tagline.en);
  assert.strictEqual(w2.el("lang-en").getAttribute("aria-pressed"), "true");
  noFails(w); noFails(w2);
});

test("visible text has no developer vocabulary", async function () {
  var w = await openedWorld();
  var BANNED = [/\bJSON\b/i, /\bAPI\b/, /\bMIDI\b/i, /\bdebug\b/i, /调试/, /\bstub\b/i, /\bfake\b/i, /\bHTTP\b/, /render_id/, /\bnull\b/, /undefined/, /NaN/];
  ["zh", "en"].forEach(function (l) {
    w.el("lang-" + l).click();
    w.frames(5, 50);
    Object.keys(w.doc.byId).forEach(function (id) {
      var e = w.doc.byId[id], s = e.textContent + " " + (e.getAttribute("aria-label") || "");
      BANNED.forEach(function (re) { assert.ok(!re.test(s), id + " (" + l + "): " + s); });
    });
  });
  // every button has a text label
  TAGS.filter(function (t) { return t.tag === "BUTTON"; }).forEach(function (t) {
    var e = w.doc.byId[t.attrs.id];
    assert.ok(e && (e.textContent.trim() || e.hidden || /prism-/.test(t.attrs.id)), "button " + t.attrs.id + " has text");
  });
});

test("frame loop: 200 animation frames -> 200 scene.tick, frames picked by position, preview drawn", async function () {
  var w = await openedWorld();
  var ticks0 = w.fk.SC.calls.filter(function (c) { return c[0] === "tick"; }).length;
  w.frames(200, 50);
  var ticks = w.fk.SC.calls.filter(function (c) { return c[0] === "tick"; }).length - ticks0;
  assert.strictEqual(ticks, 200);
  var sf = w.fk.SC.calls.filter(function (c) { return c[0] === "setFrame"; });
  assert.ok(sf.length >= 190);
  var lastF = sf[sf.length - 1];
  assert.strictEqual(lastF[1].t, Math.floor(lastF[2] * 20) / 20, "frame = frames[floor(pos*20)]");
  assert.ok(w.fk.SC.calls.some(function (c) { return c[0] === "setSpectrum"; }));
  assert.ok(/·/.test(w.el("ro-chord").textContent), "chord readout: " + w.el("ro-chord").textContent);
  assert.ok(/舵机 \d+°/.test(w.el("servo-out").textContent));
  assert.ok(w.el("oled-canvas")._ctx._calls.indexOf("fillText") >= 0, "OLED lines drawn");
  assert.ok(w.el("chart-canvas")._ctx._calls.filter(function (x) { return x === "lineTo"; }).length > 60, "chart lines");
  // past the end: index clamps to the last frame, no exception
  w.fk.A.pos = 9999; w.frames(3, 16);
  noFails(w);
});

test("frame loop survives a throwing scene: reported once, keeps ticking", async function () {
  var w = await openedWorld();
  w.fk.scene.tick = function () { throw new Error("boom"); };
  w.frames(50, 20);
  var f = w.fk.state.fails.filter(function (x) { return /boom/.test(x.msg); });
  assert.strictEqual(f.length, 1);
  assert.strictEqual(w.clock.rafs.length, 1, "loop still scheduled");
});

test("file drop and microphone go through api.upload and open the result", async function () {
  var w = makeWorld();
  await w.ui.init(); await flush();
  var file = { name: "song.mp3", type: "audio/mpeg", arrayBuffer: function () { return Promise.resolve(new ArrayBuffer(16)); } };
  var ev = { dataTransfer: { files: [file] } };
  w.el("drop").dispatch("drop", ev);
  assert.ok(ev.defaultPrevented);
  await flush(20);
  var up = w.fk.state.calls.filter(function (c) { return /upload/.test(c.p); });
  assert.strictEqual(up.length, 1); assert.ok(/song\.mp3/.test(up[0].p));
  assert.strictEqual(audioCalls(w, "load").length, 1);
  w.el("drop").dispatch("drop", { dataTransfer: { files: [{ name: "notes.txt", type: "text/plain", arrayBuffer: function () { return Promise.resolve(new ArrayBuffer(1)); } }] } });
  await flush();
  assert.ok(w.el("in-msg").textContent.length > 0, "bad file explained");
  w.el("drop").dispatch("drop", { dataTransfer: { files: [{ name: "tune.mid", type: "audio/midi", arrayBuffer: function () { return Promise.resolve(new ArrayBuffer(20)); } }] } });
  await flush(20);
  up = w.fk.state.calls.filter(function (c) { return /upload/.test(c.p); });
  assert.strictEqual(up.length, 2, "a .mid file is uploaded"); assert.ok(/tune\.mid/.test(up[1].p));
  w.el("mic-btn").click(); await flush();
  assert.strictEqual(w.el("mic-btn").textContent, "停止并分析");
  assert.strictEqual(w.el("mic-btn").disabled, false, "the stop button must be clickable while recording");
  w.advance(3000); w.frames(2, 16);
  assert.ok(/0:03/.test(w.el("mic-time").textContent), w.el("mic-time").textContent);
  w.el("mic-btn").click(); await flush(20);
  up = w.fk.state.calls.filter(function (c) { return /upload/.test(c.p); });
  assert.strictEqual(up.length, 3); assert.ok(up[2].bytes instanceof ArrayBuffer);
  noFails(w);
});

test("server down: status says so, nothing throws", async function () {
  var fk = makeFakes();
  fk.api.get = function () { return Promise.reject(new Error("Failed to fetch")); };
  var w = makeWorld({ fakes: fk });
  await w.ui.init(); await flush();
  w.frames(5);
  assert.ok(/连不上/.test(w.el("status-text").textContent));
  assert.strictEqual(w.el("status").getAttribute("data-state"), "error");
});

// ================================================================ fixes found by the real-browser review
function holdWorld(w) {
  var c = w.el("chart-canvas");
  c.dispatch("pointerdown", { clientX: 120, clientY: 50, pointerId: 2, button: 0, buttons: 1 });
  c.dispatch("pointermove", { clientX: 300, clientY: 50, pointerId: 2, buttons: 1 });
  c.dispatch("pointerup", { pointerId: 2, button: 0 });
}
function loopRenders(w) { return w.posts("/api/v1/render").filter(function (x) { return x.b.loop; }); }

test("mic: recording stops the music first, and its button stays enabled to stop it", async function () {
  var w = await openedWorld();
  assert.strictEqual(w.fk.A.playing, true);
  w.el("mic-btn").click(); await flush();
  var names = w.fk.A.calls.map(function (c) { return c[0]; });
  assert.ok(names.lastIndexOf("stop") >= 0 && names.lastIndexOf("stop") < names.lastIndexOf("recordStart"), "stop before recordStart: " + names.slice(-6));
  assert.strictEqual(w.el("mic-btn").disabled, false);
  assert.strictEqual(w.el("play-btn").textContent, "播放");
  w.el("mic-btn").click(); await flush(20);
  assert.ok(w.fk.state.calls.some(function (c) { return /upload/.test(c.p); }), "stopping uploads the recording");
  noFails(w);
});

test("suspended AudioContext (file dropped first): says press Play, does not claim to be playing", async function () {
  var fk = makeFakes(); fk.A.ready = false;
  var w = makeWorld({ fakes: fk });
  await w.ui.init(); await flush();
  var file = { name: "song.wav", type: "audio/wav", size: 1000, arrayBuffer: function () { return Promise.resolve(new ArrayBuffer(16)); } };
  w.el("drop").dispatch("drop", { dataTransfer: { files: [file] } });
  await flush(20);
  w.advance(1000); await flush(10);
  assert.ok(audioCalls(w, "play").length >= 1, "it tried to play");
  assert.strictEqual(w.ui._.state.playing, false, "not claiming to play");
  assert.strictEqual(fk.A.playing, false, "stopped the silent sources");
  assert.strictEqual(w.el("play-btn").textContent, "播放");
  assert.ok(/播放/.test(w.el("status-text").textContent) && /还没打开/.test(w.el("status-text").textContent), w.el("status-text").textContent);
  // the next press on Play has a gesture: the context runs, playback starts, the hint goes away
  fk.A.ready = true;
  w.el("play-btn").click(); await flush(10);
  assert.strictEqual(w.ui._.state.playing, true);
  assert.strictEqual(w.el("play-btn").textContent, "停止");
  assert.ok(!/还没打开/.test(w.el("status-text").textContent), w.el("status-text").textContent);
  noFails(w);
});

test("paused: readout and scene stay at the pause point; a render while paused keeps the musical place", async function () {
  var w = await openedWorld();
  w.frames(60, 50);                      // 3 s
  w.el("play-btn").click(); await flush();
  assert.strictEqual(w.fk.A.playing, false);
  var here = w.ui._.state.pausedAt;
  assert.ok(Math.abs(here - 3) < 0.06, "pausedAt " + here);
  w.frames(5, 50);
  var sf = w.fk.SC.calls.filter(function (c) { return c[0] === "setFrame"; }).pop();
  assert.ok(Math.abs(sf[2] - here) < 1e-9, "scene shows the pause point, not 0: " + sf[2]);
  assert.ok(/^0:0[23] \//.test(w.el("ro-time").textContent), "readout at the pause point, not 0:00: " + w.el("ro-time").textContent);
  w.el("sl-tempo").value = "0.8"; w.el("sl-tempo").dispatch("input", {});
  w.advance(400); await flush(20);
  assert.strictEqual(w.fk.A.playing, false, "a render while paused does not start playback");
  assert.ok(Math.abs(w.ui._.state.pausedAt - here / 0.8) < 0.05, "mapped to the slower render: " + w.ui._.state.pausedAt);
  w.el("play-btn").click(); await flush();
  assert.ok(Math.abs(audioCalls(w, "play").pop()[1] - here / 0.8) < 0.05);
  // natural end: the next Play starts from the beginning
  w.fk.A.playing = false; w.fk.A.ev.ended.forEach(function (f) { f(); });
  assert.strictEqual(w.ui._.state.pausedAt, 0);
  noFails(w);
});

test("Infinite Hold: Stop then Play asks for the next pass again (the variations keep coming)", async function () {
  var w = await openedWorld();
  holdWorld(w);
  w.el("hold-btn").click(); await flush(30);
  assert.strictEqual(loopRenders(w).length, 2);
  w.el("play-btn").click(); await flush();          // stop: audio drops the queued pass
  assert.strictEqual(w.fk.A.playing, false);
  w.el("play-btn").click(); await flush(20);        // play again
  assert.strictEqual(w.fk.A.playing, true);
  assert.strictEqual(loopRenders(w).length, 3, "a new pass was requested after Play");
  assert.strictEqual(audioCalls(w, "queueNext").length, 2);
  noFails(w);
});

test("a whole-piece render that arrives after Hold or A/B started is dropped", async function () {
  var w = await openedWorld();
  // Hold
  w.fk.state.hold["/api/v1/render"] = true;
  w.el("sl-density").value = "0.9"; w.el("sl-density").dispatch("input", {});
  w.advance(400); await flush();
  assert.strictEqual(w.fk.state.held.length, 1, "the full render is in flight");
  holdWorld(w);
  w.el("hold-btn").click(); await flush();
  var loads0 = audioCalls(w, "load").length;
  w.fk.state.held.shift().release(); await flush(10);        // the late full render
  assert.strictEqual(audioCalls(w, "load").length, loads0, "late full render not loaded during Hold");
  w.fk.state.hold["/api/v1/render"] = false;
  w.fk.state.held.shift().release(); await flush(20);        // the Hold render
  assert.ok(audioCalls(w, "load").pop()[1].loop, "Hold's loop render is what plays");
  assert.ok(w.ui._.state.hold, "still in Hold");
  // A/B
  var w2 = await openedWorld();
  w2.fk.state.hold["/api/v1/render"] = true;
  w2.el("sl-density").value = "0.2"; w2.el("sl-density").dispatch("input", {});
  w2.advance(400); await flush();
  w2.el("ab-btn").click(); await flush(20);
  assert.strictEqual(audioCalls(w2, "load").pop()[1].settings.voice, "cdr061");
  w2.fk.state.hold["/api/v1/render"] = false;
  w2.fk.state.held.shift().release(); await flush(20);
  assert.strictEqual(audioCalls(w2, "load").pop()[1].settings.voice, "cdr061", "late render did not replace A/B");
  assert.strictEqual(w2.el("ab-061").getAttribute("aria-pressed"), "true");
  noFails(w); noFails(w2);
});

test("servo preview: the working range 70..110 is the short arc", async function () {
  var w = await openedWorld();
  w.frames(5, 50);
  var arcs = w.el("servo-canvas")._ctx._args.filter(function (a) { return a[0] === "arc" && a.length === 7; });
  assert.ok(arcs.length >= 1, "range arc drawn");
  var a = arcs[arcs.length - 1], start = a[4], end = a[5], ccw = a[6];
  assert.strictEqual(ccw, false);
  var sweep = end - start; if (sweep < 0) sweep += 2 * Math.PI;   // clockwise sweep in canvas terms
  assert.ok(Math.abs(sweep - 40 * Math.PI / 180) < 1e-9, "sweep " + sweep * 180 / Math.PI + " deg");
  assert.ok(Math.sin(start) < 0 && Math.sin(end) < 0, "both ends on the upper half");
});

test("files over 40 MB get a plain message and are not uploaded", async function () {
  var w = makeWorld();
  await w.ui.init(); await flush();
  var file = { name: "long.wav", type: "audio/wav", size: 55 * 1048576, arrayBuffer: function () { throw new Error("must not read"); } };
  w.el("drop").dispatch("drop", { dataTransfer: { files: [file] } });
  await flush(10);
  assert.ok(/40 MB/.test(w.el("in-msg").textContent) && /55 MB/.test(w.el("in-msg").textContent), w.el("in-msg").textContent);
  assert.strictEqual(w.fk.state.calls.filter(function (c) { return /upload/.test(c.p); }).length, 0);
  noFails(w);
});

test("drags whose pointerup was lost end on the next move; secondary button is ignored", async function () {
  var w = await openedWorld();
  var pad = w.el("pad-canvas");
  pad.dispatch("pointerdown", { clientX: 20, clientY: 20, pointerId: 1, button: 0, buttons: 1 });
  assert.strictEqual(w.ui._.state.padDrag, true);
  var px = w.ui._.state.pad.x;
  pad.dispatch("pointermove", { clientX: 200, clientY: 100, pointerId: 1, buttons: 0 });   // no button held any more
  assert.strictEqual(w.ui._.state.padDrag, false);
  assert.strictEqual(w.ui._.state.pad.x, px, "the dot did not follow a released mouse");
  pad.dispatch("pointerdown", { clientX: 200, clientY: 100, pointerId: 1, button: 2, buttons: 2 });
  assert.strictEqual(w.ui._.state.padDrag, false, "right button does not start a drag");
  var kd = audioCalls(w, "keyDown").length;
  w.el("keys-canvas").dispatch("pointerdown", { clientX: 10, clientY: 80, pointerId: 1, button: 2 });
  assert.strictEqual(audioCalls(w, "keyDown").length, kd, "right-click on the keyboard plays nothing");
  var c = w.el("chart-canvas");
  c.dispatch("pointerdown", { clientX: 120, clientY: 50, pointerId: 2, button: 0, buttons: 1 });
  var sel = JSON.stringify(w.ui._.state.sel);
  c.dispatch("pointermove", { clientX: 600, clientY: 50, pointerId: 2, buttons: 0 });
  assert.strictEqual(JSON.stringify(w.ui._.state.sel), sel, "selection did not grow without a button");
  assert.strictEqual(w.ui._.state.chartDrag, null);
  noFails(w);
});

test("drop zone: crossing its own children does not flicker the hint", async function () {
  var w = makeWorld();
  await w.ui.init(); await flush();
  var d = w.el("drop");
  d.dispatch("dragenter", {}); d.dispatch("dragover", {});
  d.dispatch("dragenter", {});           // entering the inner button
  d.dispatch("dragleave", {});           // ... leaving the zone's text for it
  assert.strictEqual(d.getAttribute("data-over"), "true");
  assert.strictEqual(w.el("t-drop").textContent, "松开就开始分析");
  d.dispatch("dragleave", {});
  assert.strictEqual(d.getAttribute("data-over"), "false");
  assert.strictEqual(w.el("t-drop").textContent, "把 WAV、MP3 或 .mid 乐谱文件拖到这里");
});

test("self-check: one line to /api/v1/clientlog after the first render, nothing on screen", async function () {
  var w = await openedWorld();
  w.advance(2000); await flush(10);
  var logs = w.posts("/api/v1/clientlog").filter(function (c) { return /^selfcheck /.test(c.b.msg); });
  assert.strictEqual(logs.length, 1, JSON.stringify(logs));
  var m = /^selfcheck first_render (\{.*\})$/.exec(logs[0].b.msg);
  assert.ok(m, logs[0].b.msg.slice(0, 80));
  var j = JSON.parse(m[1]);
  ["ua", "dpr", "viewport", "canvases", "audio", "audioWorkletNode", "first_gesture_ms", "first_render_ready_ms", "need_play_press"].forEach(function (k) {
    assert.ok(k in j, "field " + k);
  });
  assert.ok(j.canvases["scene-canvas"] && j.canvases["scene-canvas"].css && j.canvases["scene-canvas"].backing);
  assert.strictEqual(j.dpr, 2); assert.strictEqual(j.audio.state, "running"); assert.strictEqual(j.audio.sampleRate, 48000);
  w.advance(70000); await flush(10);
  assert.strictEqual(w.posts("/api/v1/clientlog").filter(function (c) { return /^selfcheck /.test(c.b.msg); }).length, 1, "only one line");
  Object.keys(w.doc.byId).forEach(function (id) { assert.ok(!/selfcheck/.test(w.doc.byId[id].textContent), id); });
  noFails(w);
});

test("visible copy: new help text and prism heading in both languages", async function () {
  var w = makeWorld();
  await w.ui.init(); await flush();
  assert.strictEqual(w.el("t-scene-help").textContent, "拖动旋转，按住 ⌘ 滚动缩放，点环静音。");
  assert.ok(/^四种此刻/.test(w.el("t-prisms-h").textContent));
  w.el("lang-en").click();
  assert.strictEqual(w.el("t-scene-help").textContent, "Drag to turn, hold ⌘ and scroll to zoom, click a ring to mute it.");
  assert.ok(/^Four moods of now/.test(w.el("t-prisms-h").textContent));
  // the static HTML agrees with the dictionary (what shows before the script runs)
  assert.ok(HTML.indexOf("拖动旋转，按住 ⌘ 滚动缩放，点环静音。") >= 0 && HTML.indexOf("四种此刻") >= 0);
  // layout: chart directly under the scene in the centre column, rows aligned to start
  assert.ok(/grid-template-areas: "in scene now" "in chart now" "in dev now"/.test(HTML) && /align-items: start/.test(HTML));
});

// ================================================================ welcome panel (使用说明 / Guide)
function trackFocus(w) { Object.keys(w.doc.byId).forEach(function (id) { w.doc.byId[id].focus = function () { w.doc.focused = id; }; }); }
function allText(el) { return [el.textContent].concat((el.children || []).map(allText)).join(" "); }

test("welcome: opens on the first visit with focus on it and the page inert; closing remembers it and returns focus", async function () {
  var w = makeWorld({ fresh: true });
  trackFocus(w);
  await w.ui.init(); await flush();
  var S = w.ui._.state;
  assert.strictEqual(w.el("welcome").hidden, false, "shown on a first visit");
  assert.strictEqual(S.welcomeOpen, true);
  assert.strictEqual(w.doc.focused, "welcome-panel", "focus goes to the panel");
  assert.strictEqual(w.el("main-grid").getAttribute("inert"), "", "page under it is inert");
  assert.strictEqual(w.el("top").getAttribute("inert"), "");
  assert.strictEqual(w.el("welcome-panel").getAttribute("role"), "dialog");
  assert.strictEqual(w.el("guide-btn").textContent, "使用说明");
  assert.ok(allText(w.el("welcome-body")).indexOf(w.ui.DICT.w_intro.zh) >= 0, "panel filled");
  w.el("welcome-close").click();
  assert.strictEqual(w.el("welcome").hidden, true, "closed");
  assert.strictEqual(w.win._ls["duet.v1.welcome"], "seen", "dismissal stored");
  assert.strictEqual(w.doc.focused, "guide-btn", "focus back on the Guide button");
  assert.strictEqual(w.el("main-grid").getAttribute("inert"), null, "page usable again");
  // the next visit (same storage) does not show it
  var w2 = makeWorld({ ls: { "duet.v1.welcome": "seen" } });
  await w2.ui.init(); await flush();
  assert.strictEqual(w2.el("welcome").hidden, true, "not shown after dismissal");
  assert.ok(!w2.ui._.state.welcomeOpen);
  // a click on the dimmed area around the panel closes it too, a click inside does not
  var w3 = makeWorld({ fresh: true });
  await w3.ui.init(); await flush();
  w3.el("welcome").dispatch("click", { target: w3.el("welcome-panel") });
  assert.strictEqual(w3.el("welcome").hidden, false, "click inside keeps it open");
  w3.el("welcome").dispatch("click", { target: w3.el("welcome") });
  assert.strictEqual(w3.el("welcome").hidden, true, "click outside closes");
  noFails(w); noFails(w2); noFails(w3);
});

test("welcome: Guide reopens it, Esc closes it, the music keys are off while it is open", async function () {
  var w = await openedWorld();
  trackFocus(w);
  // a key held when the guide opens is released
  w.win.dispatch("keydown", { key: "d", code: "KeyD", target: w.doc.body }); await flush();
  var downMidi = audioCalls(w, "keyDown")[0][1];
  w.el("guide-btn").click();
  assert.strictEqual(w.el("welcome").hidden, false, "Guide opens it");
  assert.strictEqual(w.doc.focused, "welcome-panel");
  assert.ok(audioCalls(w, "keyUp").some(function (c) { return c[1] === downMidi; }), "held note released on open");
  var kd = audioCalls(w, "keyDown").length, starts = w.posts("/api/v1/keys/note").length, oct = w.el("keys-oct").textContent;
  ["a", "s", "w", "k"].forEach(function (k) { w.win.dispatch("keydown", { key: k, code: "Key" + k.toUpperCase(), target: w.doc.body }); });
  w.win.dispatch("keydown", { key: "x", code: "KeyX", target: w.doc.body });
  await flush();
  assert.strictEqual(audioCalls(w, "keyDown").length, kd, "no notes while the guide is open");
  assert.strictEqual(w.posts("/api/v1/keys/note").length, starts, "no key requests while open");
  assert.strictEqual(w.el("keys-oct").textContent, oct, "Z/X do nothing while open");
  var ev = { key: "Escape", code: "Escape", target: w.doc.body };
  w.win.dispatch("keydown", ev);
  assert.strictEqual(w.el("welcome").hidden, true, "Esc closes");
  assert.ok(ev.defaultPrevented, "Esc handled");
  assert.strictEqual(w.doc.focused, "guide-btn", "focus back on Guide");
  w.win.dispatch("keydown", { key: "a", code: "KeyA", target: w.doc.body }); await flush();
  assert.ok(audioCalls(w, "keyDown").length > kd, "keys work again after closing");
  // Esc with the guide closed does nothing special
  w.win.dispatch("keydown", { key: "Escape", target: w.doc.body });
  assert.strictEqual(w.el("welcome").hidden, true);
  noFails(w);
});

test("welcome: dismissing it does not play anything or change the sound-unlock path", async function () {
  var w = makeWorld({ fresh: true });
  await w.ui.init(); await flush();
  var status0 = w.el("status-text").textContent, ens0 = audioCalls(w, "ensure").length;
  // Esc on the very first visit: the page's own first-gesture listener runs once, the guide closes, nothing plays
  w.win.dispatch("keydown", { key: "Escape", target: w.doc.body });
  assert.strictEqual(w.el("welcome").hidden, true);
  assert.strictEqual(audioCalls(w, "ensure").length, ens0 + 1, "one sound unlock from the existing first-gesture listener");
  assert.strictEqual(audioCalls(w, "play").length, 0, "closing does not play");
  assert.strictEqual(w.el("status-text").textContent, status0, "status line unchanged");
  assert.ok(!w.ui._.state.needGesture, "no press-Play hint raised by closing");
  // then a demo: exactly one play, no press-Play hint
  w.el("demo-1").click(); await flush(20);
  assert.strictEqual(audioCalls(w, "play").length, 1, "the demo plays once");
  assert.ok(!/播放/.test(w.el("status-text").textContent) || /好了/.test(w.el("status-text").textContent), w.el("status-text").textContent);
  // with a context that stays suspended the existing hint still appears after the guide was closed
  var w2 = makeWorld({ fresh: true });
  w2.fk.A.ready = false;
  await w2.ui.init(); await flush();
  w2.el("welcome-close").click();
  w2.el("demo-0").click(); await flush(20); w2.advance(700); await flush(10);
  assert.strictEqual(w2.el("status-text").textContent, w2.ui.DICT.st_press_play.zh, "press-Play hint still works");
  noFails(w); noFails(w2);
});

test("welcome: storage that throws does not break the page", async function () {
  var w = makeWorld({ fresh: true, storageThrows: true });
  await w.ui.init(); await flush();
  assert.strictEqual(w.el("welcome").hidden, false, "shown (cannot know it was dismissed)");
  w.el("welcome-close").click();
  assert.strictEqual(w.el("welcome").hidden, true, "still closes");
  w.el("lang-en").click();
  assert.strictEqual(w.el("guide-btn").textContent, "Guide");
  w.el("demo-0").click(); await flush(20);
  assert.strictEqual(audioCalls(w, "play").length, 1, "page works");
  w.el("guide-btn").click();
  assert.strictEqual(w.el("welcome").hidden, false, "reopens");
  noFails(w);
});

test("welcome: every string in both languages, area names are the page's own labels, plain words", async function () {
  var w = makeWorld({ fresh: true });
  await w.ui.init(); await flush();
  var D = w.ui.DICT, U = w.ui._;
  var wkeys = Object.keys(D).filter(function (k) { return /^w_/.test(k) || k === "guide_btn"; });
  assert.ok(wkeys.length >= 50, "welcome strings: " + wkeys.length);
  wkeys.forEach(function (k) {
    assert.ok(D[k].zh && D[k].en, k + " has both languages");
    if (k !== "w_lang_name") assert.notStrictEqual(D[k].zh, D[k].en, k + " is translated");
  });
  // every key the welcome lists exists
  U.WELCOME_AREAS.forEach(function (a) { a.name.concat([a.what, a.tryk]).concat(a.how ? [a.how] : []).forEach(function (k) { assert.ok(D[k], k); }); });
  U.WELCOME_NOTES.forEach(function (k) { assert.ok(D[k], k); });
  // names are built from labels that are visible on the page (STATIC text or the Play button)
  var visible = Object.keys(U.STATIC).map(function (id) { return U.STATIC[id]; }).concat(["play", "w_lang_name"]);
  U.WELCOME_AREAS.forEach(function (a) { a.name.forEach(function (k) { assert.ok(visible.indexOf(k) >= 0, k + " is a visible label"); }); });
  // the areas cover every control group of the page
  var named = U.WELCOME_AREAS.map(function (a) { return a.name.join(","); }).join("|");
  ["file", "demos_h", "mic_h", "keys_h", "kv_061", "scene_h", "play", "stem_melody", "chart_h", "dev_h", "prisms_h", "pad_h", "fine",
   "fb_h", "ab_h", "hold_h"].forEach(function (k) { assert.ok(named.indexOf(k) >= 0, "covered: " + k); });
  var BANNED = [/\bJSON\b/i, /\bAPI\b/, /\bMIDI\b/i, /\bdebug\b/i, /调试/, /\bstub\b/i, /\bfake\b/i, /\bHTTP\b/, /render_id/, /\bnull\b/, /undefined/, /NaN/, /\{[a-z]+\}/];
  var EMOJI = /[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/u;
  ["zh", "en"].forEach(function (l) {
    w.el("lang-" + l).click();
    var M = U.welcomeModel();
    assert.strictEqual(M.steps.length, 3);
    assert.strictEqual(M.areas.length, U.WELCOME_AREAS.length);
    var strs = [M.title, M.close, M.intro, M.startH, M.areasH, M.tryLabel, M.notesH].concat(M.steps, M.notes);
    M.areas.forEach(function (a) { strs.push(a.name, a.what, a.tryText); if (a.how) strs.push(a.how); });
    strs.forEach(function (x) {
      assert.ok(typeof x === "string" && x.trim().length, l + ": empty string");
      BANNED.forEach(function (re) { assert.ok(!re.test(x), l + " " + re + ": " + x); });
      assert.ok(!EMOJI.test(x), l + " emoji: " + x);
    });
    // names exactly as on the page, in this language
    assert.strictEqual(M.areas[1].name, D.file[l]);
    assert.strictEqual(M.areas[7].name, D.play[l]);
    assert.strictEqual(M.areas[14].name, D.fb_h[l] + (l === "en" ? ": " : "：") + D.like[l] + " / " + D.dislike[l]);
    // the start steps use the server's real demo and prism names
    assert.ok(M.steps[0].indexOf(l === "zh" ? "流行抒情" : "Lyrical pop") >= 0, M.steps[0]);
    assert.ok(M.steps[1].indexOf(l === "zh" ? "雨天" : "Rainy") >= 0 && M.steps[1].indexOf(l === "zh" ? "深夜" : "Night") >= 0, M.steps[1]);
    assert.ok(/做对比|Make the comparison/.test(M.steps[2]), "step 3 says to make the comparison first");
    // the panel itself shows them
    var body = allText(w.el("welcome-body"));
    M.areas.forEach(function (a) { assert.ok(body.indexOf(a.name) >= 0, "rendered: " + a.name); });
    M.notes.forEach(function (n) { assert.ok(body.indexOf(n) >= 0, "rendered note"); });
  });
  // Chinese: first use of a term carries its English word
  w.el("lang-zh").click();
  var zh = JSON.stringify(U.welcomeModel());
  ["棱镜(prism", "张力(tension", "独奏(solo", "静音(mute", "意外(surprise", "舵机(servo", "主音(tonic", "声部(part"].forEach(function (g) {
    assert.ok(zh.indexOf(g) >= 0, "gloss " + g);
  });
  // honest notes are there
  assert.ok(/固件/.test(D.w_note_board.zh) && /没有实际测试/.test(D.w_note_mic.zh) && /三首内置示例/.test(D.w_note_acc.zh));
  noFails(w);
});

// ================================================================ light theme
function lum(hex) {
  var c = [1, 3, 5].map(function (i) { return parseInt(hex.slice(i, i + 2), 16) / 255; })
    .map(function (v) { return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); });
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}
function contrast(a, b) { var x = lum(a), y = lum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); }

test("light theme: every text/background token pair >= 4.5:1, lines >= 3:1, canvases use the same values", function () {
  var root = /:root\s*\{([\s\S]*?)\n\}/.exec(HTML)[1], T = {}, m, re = /--([a-z0-9-]+):\s*(#[0-9a-fA-F]{6})\b/g;
  while ((m = re.exec(root))) T[m[1]] = m[2].toLowerCase();
  eq([T.bg, T.panel, T.line, T.ink, T.muted, T.accent, T["accent-ink"]], ["#f6f7fa", "#ffffff", "#d5dbe8", "#131b2e", "#5a657d", "#1f4fbf", "#ffffff"]);
  var TEXT = [["ink", "bg"], ["ink", "panel"], ["ink", "panel2"], ["ink", "accent-soft"], ["muted", "bg"], ["muted", "panel"], ["muted", "panel2"],
              ["muted", "accent-soft"], ["accent-ink", "accent"], ["warn", "panel"], ["warn", "bg"], ["accent", "panel"], ["accent", "accent-soft"],
              ["faint", "panel"]];
  TEXT.forEach(function (p) {
    var c = contrast(T[p[0]], T[p[1]]);
    assert.ok(c >= 4.5, p.join(" on ") + " = " + c.toFixed(2));
  });
  assert.ok(contrast("#ffffff", T.ink) >= 4.5, "white on ink (pressed segment)");
  ["s-melody", "s-harmony", "s-chords", "s-bass", "s-source", "s-air", "tension", "tension-hi", "surprise", "threshold", "accent", "ok", "warn"].forEach(function (k) {
    var c = contrast(T[k], "#ffffff");
    assert.ok(c >= 3, k + " line on white = " + c.toFixed(2));
  });
  // the canvases use exactly the tokens
  var sc = require(SCENE_JS)._, P = sc.PALETTE, C = w0().ui._.COL;
  function w0() { return makeWorld(); }
  ["melody", "harmony", "chords", "bass", "source", "air"].forEach(function (k) { assert.strictEqual(P[k], T["s-" + k], "scene " + k + " = --s-" + k); });
  assert.strictEqual(P.hot, T["tension-hi"]); assert.strictEqual(P.ink, T.ink); assert.strictEqual(P.muted, T.muted);
  sc.FAMILIES.forEach(function (f) { assert.ok(contrast(f.color, P.bgWarm) >= 4.5 && contrast(f.color, P.bgCool) >= 4.5, f.id + " text on the scene"); });
  assert.ok(contrast(P.muted, P.bgWarm) >= 4.5 && contrast(P.ink, P.bgWarm) >= 4.5, "scene labels");
  [["tension", "tension"], ["tensionHi", "tension-hi"], ["surprise", "surprise"], ["threshold", "threshold"], ["accent", "accent"], ["ink", "ink"],
   ["muted", "muted"], ["line", "line"], ["accentSoft", "accent-soft"], ["accentInk", "accent-ink"]].forEach(function (p) {
    assert.strictEqual(C[p[0]], T[p[1]], "COL." + p[0] + " = --" + p[1]);
  });
  assert.ok(contrast(C.accentInk, C.accent) >= 4.5 && contrast(C.white, C.ink) >= 4.5 && contrast(C.ink, C.accentSoft) >= 4.5, "keyboard labels");
  assert.ok(contrast(C.muted, C.white) >= 4.5, "chart and servo numbers");
  assert.ok(contrast(C.oledPx, C.oledBg) >= 4.5 && C.oledBg === "#000000", "the OLED stays black with white pixels");
});

test("light theme: no dark leftovers, no glow, no text under 13px, body 16px, light color-scheme", function () {
  var SCENE_SRC = fs.readFileSync(SCENE_JS, "utf8");
  assert.ok(/<meta name="color-scheme" content="light">/.test(HTML) && !/content="dark"/.test(HTML));
  ["#0B0F14", "#121820", "#18202B", "#E2E8EF", "#E8B04B", "#05080B", "#06090D", "#0A0E13", "#9FD8FF", "#FF7A59", "#FFD166"].forEach(function (h) {
    [HTML, UI_SRC, SCENE_SRC].forEach(function (src, i) { assert.ok(src.toLowerCase().indexOf(h.toLowerCase()) < 0, h + " still in file " + i); });
  });
  [HTML, UI_SRC, SCENE_SRC].forEach(function (src) {
    assert.ok(!/["']lighter["']|shadowBlur|box-shadow|text-shadow|radial-gradient/.test(src), "glow or shadow left");
  });
  // every hex colour in v1_ui.js is one of the COL values
  var C = makeWorld().ui._.COL, vals = Object.keys(C).map(function (k) { return C[k].toLowerCase(); });
  (UI_SRC.match(/#[0-9a-fA-F]{6}\b/g) || []).forEach(function (h) { assert.ok(vals.indexOf(h.toLowerCase()) >= 0, "stray colour " + h); });
  var css = HTML.slice(HTML.indexOf("<style>"), HTML.indexOf("</style>"));
  assert.ok(/body \{[^}]*font-size: 16px/.test(css), "body 16px");
  (css.match(/font-size:\s*[\d.]+px/g) || []).forEach(function (f) { assert.ok(parseFloat(f.split(":")[1]) >= 13, f); });
  assert.ok(!/style="[^"]*font-size/.test(HTML.slice(HTML.indexOf("<body"))), "no inline font sizes in the body");
});

test("chart: tension is dark, red only above 0.6 (cut at the crossing), threshold dashed", async function () {
  var split = makeWorld().ui._.splitRuns;
  var r = split([0.2, 0.8, 0.2], 0.6);
  eq(r.map(function (x) { return x.hi; }), [false, true, false]);
  assert.ok(Math.abs(r[0].pts[r[0].pts.length - 1][0] - (0.5 + 0.4 / 0.6)) < 1e-9, "first crossing interpolated");
  assert.ok(Math.abs(r[1].pts[r[1].pts.length - 1][0] - (1.5 + 1 / 3)) < 1e-9, "second crossing interpolated");
  for (var i = 1; i < r.length; i++) eq(r[i].pts[0], r[i - 1].pts[r[i - 1].pts.length - 1], "runs join");
  r.forEach(function (run) { run.pts.forEach(function (p) { assert.ok(run.hi ? p[1] >= 0.6 : p[1] <= 0.6, JSON.stringify(run)); }); });
  eq(split([0.7, 0.9], 0.6).map(function (x) { return x.hi; }), [true]);
  eq(split([0.6, 0.6, 0.1], 0.6).map(function (x) { return x.hi; }), [false]);
  eq(split([], 0.6), []);
  eq(split([0.9], 0.6).map(function (x) { return x.hi; }), [true]);
  var w = await openedWorld();
  w.frames(3, 50);
  var args = w.el("chart-canvas")._ctx._args;
  assert.ok(args.some(function (a) { return a[0] === "setLineDash" && a[1] && a[1].length === 2; }), "threshold drawn dashed");
  noFails(w);
});

// ================================================================ part 2: the real api + audio + scene modules
function FakeParam(v) { this.value = v; }
["setValueAtTime", "linearRampToValueAtTime", "exponentialRampToValueAtTime", "setTargetAtTime"].forEach(function (k) {
  FakeParam.prototype[k] = function (v) { this.value = v; };
});
FakeParam.prototype.cancelScheduledValues = function () {};
function FakeNode(kind) { this.kind = kind; }
FakeNode.prototype.connect = function (n) { return n; };
FakeNode.prototype.disconnect = function () {};
function FakeBuffer(ch, len, sr) { this.numberOfChannels = ch; this.length = len; this.sampleRate = sr; this.duration = len / sr; this._d = [new Float32Array(len)]; }
FakeBuffer.prototype.getChannelData = function () { return this._d[0]; };
function FakeCtx() { this.currentTime = 0; this.sampleRate = 48000; this.state = "suspended"; this.destination = new FakeNode("dest"); FakeCtx.last = this; }
FakeCtx.prototype.resume = function () { this.state = "running"; return Promise.resolve(); };
FakeCtx.prototype.createGain = function () { var n = new FakeNode("gain"); n.gain = new FakeParam(1); return n; };
FakeCtx.prototype.createBiquadFilter = function () { var n = new FakeNode("bq"); n.frequency = new FakeParam(350); n.Q = new FakeParam(1); n.gain = new FakeParam(0); return n; };
FakeCtx.prototype.createDynamicsCompressor = function () { var n = new FakeNode("comp"); ["threshold", "knee", "ratio", "attack", "release"].forEach(function (k) { n[k] = new FakeParam(0); }); return n; };
FakeCtx.prototype.createConvolver = function () { return new FakeNode("conv"); };
FakeCtx.prototype.createAnalyser = function () {
  var n = new FakeNode("an"); n.fftSize = 2048; n.smoothingTimeConstant = 0.8;
  Object.defineProperty(n, "frequencyBinCount", { get: function () { return n.fftSize / 2; } });
  n.getByteFrequencyData = function (a) { for (var i = 0; i < a.length; i++) a[i] = i % 200; };
  n.getFloatTimeDomainData = function (a) { for (var i = 0; i < a.length; i++) a[i] = 0.1; };
  n.getByteTimeDomainData = function (a) { for (var i = 0; i < a.length; i++) a[i] = 128; };
  return n;
};
FakeCtx.prototype.createBuffer = function (ch, len, sr) { return new FakeBuffer(ch, len, sr); };
FakeCtx.prototype.createBufferSource = function () {
  var n = new FakeNode("src"); n.start = function () {}; n.stop = function () {}; n.playbackRate = new FakeParam(1); return n;
};
FakeCtx.prototype.createOscillator = function () {
  var n = new FakeNode("osc"); n.frequency = new FakeParam(440); n.detune = new FakeParam(0);
  n.start = function () {}; n.stop = function () {}; n.setPeriodicWave = function () {}; return n;
};
FakeCtx.prototype.createPeriodicWave = function () { return {}; };
FakeCtx.prototype.createStereoPanner = function () { var n = new FakeNode("pan"); n.pan = new FakeParam(0); return n; };
FakeCtx.prototype.createWaveShaper = function () { return new FakeNode("ws"); };
FakeCtx.prototype.decodeAudioData = function (ab) {
  var dv = new DataView(ab), sr = dv.getUint32(24, true), n = dv.getUint32(40, true) / 2;
  return Promise.resolve(new FakeBuffer(1, n, sr));
};

test("v1_ui.js against the REAL v1_api.js, v1_audio.js and v1_scene.js", async function () {
  var apiMod = require(API_JS), audioMod = require(AUDIO_JS), sceneMod = require(SCENE_JS);
  var doc = makeDoc(), win = makeWindow(doc, "");
  var state = { fetches: [] };
  var stemCache = {}, durById = {};
  win.AudioContext = FakeCtx;
  win.setInterval = function () { return 0; }; win.clearInterval = function () {};
  win.navigator = {};
  win.fetch = function (url, init) {
    state.fetches.push({ url: url, init: init });
    var u = String(url), p = u.split("?")[0], method = (init && init.method) || "GET";
    if (p === "/api/v1/stem") {
      var rid = /render=([^&]+)/.exec(u)[1];
      // as long as the render says (the audio module loops / ends on the decoded length), at a tiny 1 kHz
      if (!stemCache[rid]) stemCache[rid] = audioMod.encodeWav(new Float32Array(Math.round(1000 * (durById[rid] || 2))), 1000);
      var ab = stemCache[rid];
      return Promise.resolve({ ok: true, status: 200, arrayBuffer: function () { return Promise.resolve(ab.slice(0)); }, text: function () { return Promise.resolve(""); } });
    }
    var body = {};
    if (init && typeof init.body === "string") { try { body = JSON.parse(init.body); } catch (e) { body = {}; } }
    var out;
    try {
      out = route(method, p, body, state);
      [out, out && out.cdr061, out && out.v1].forEach(function (r) { if (r && r.render_id) durById[r.render_id] = r.duration; });
    }
    catch (e) { return Promise.resolve({ ok: false, status: 404, statusText: "Not Found", text: function () { return Promise.resolve(JSON.stringify({ error: e.message })); } }); }
    return Promise.resolve({ ok: true, status: 200, text: function () { return Promise.resolve(JSON.stringify(out)); } });
  };
  var api = apiMod._make(win);
  var errors = [];
  api.onError(function (err, where, text) { errors.push(text); });
  // v1_scene.js reports through the DuetV1.api of the realm it was loaded in (node global): catch that too
  var globalApi = require(API_JS);
  globalApi.onError(function (err, where, text) { errors.push("global " + text); });
  globalThis.DuetV1 = globalThis.DuetV1 || {}; globalThis.DuetV1.api = globalThis.DuetV1.api || globalApi;
  var audio = audioMod._make(win, api);
  var scene = sceneMod.create ? sceneMod.create() : sceneMod;
  var ctx = vm.createContext(win);
  win.window = win; win.module = { exports: {} };
  win.DuetV1 = { api: api, audio: audio, scene: scene };
  vm.runInContext(UI_SRC, ctx, { filename: "v1_ui.js" });
  var ui = win.module.exports;
  var rafs = [], now = 1000;
  ui._env.raf = function (f) { rafs.push(f); return 1; };
  ui._env.setTimeout = function (f) { return setTimeout(f, 0); };
  ui._env.clearTimeout = function (h) { clearTimeout(h); };
  ui._env.search = function () { return ""; };
  // every DuetV1 method the ui calls exists on the real modules
  var calledAudio = {}, calledApi = {}, calledScene = {}, m, re;
  re = /\baudio\.([a-zA-Z]+)\(/g; while ((m = re.exec(UI_SRC))) calledAudio[m[1]] = 1;
  re = /\bapi\.([a-zA-Z]+)\(/g; while ((m = re.exec(UI_SRC))) calledApi[m[1]] = 1;
  re = /\bscene\.([a-zA-Z]+)\(/g; while ((m = re.exec(UI_SRC))) calledScene[m[1]] = 1;
  Object.keys(calledAudio).forEach(function (k) { assert.strictEqual(typeof audio[k], "function", "audio." + k); });
  Object.keys(calledApi).forEach(function (k) { assert.strictEqual(typeof api[k], "function", "api." + k); });
  Object.keys(calledScene).forEach(function (k) { assert.strictEqual(typeof scene[k], "function", "scene." + k); });

  await ui.init(); await flush(20);
  doc.byId["demo-1"].click();
  await flush(60);
  eq(errors, [], "errors with the real modules: " + JSON.stringify(errors));
  assert.ok(state.fetches.some(function (f) { return /\/api\/v1\/render$/.test(f.url); }), "render requested");
  assert.strictEqual(state.fetches.filter(function (f) { return /\/api\/v1\/stem/.test(f.url); }).length, 6, "six stems fetched");
  assert.strictEqual(audio.isPlaying(), true, "real audio playing after the demo click");
  for (var i = 0; i < 120; i++) { var fs2 = rafs; rafs = []; now += 16; FakeCtx.last.currentTime += 0.016; fs2.forEach(function (f) { f(now); }); }
  assert.ok(audio.position() > 1.5, "position advanced: " + audio.position());
  var sc = doc.byId["scene-canvas"]._ctx._calls;
  assert.ok(sc.length > 1000 && sc.indexOf("stroke") >= 0, "the real scene drew on its canvas: " + sc.length);
  win.dispatch("keydown", { key: "g", code: "KeyG", target: doc.body });
  await flush(20);
  win.dispatch("keyup", { key: "g", code: "KeyG", target: doc.body });
  doc.byId["prism-2"].click(); await flush(60);
  doc.byId["dislike-btn"].click(); await flush(60);
  doc.byId["ab-btn"].click(); await flush(60);
  doc.byId["ab-v1"].click(); await flush(60);
  doc.byId["lang-en"].click();
  for (var j = 0; j < 40; j++) { var fs3 = rafs; rafs = []; now += 16; FakeCtx.last.currentTime += 0.016; fs3.forEach(function (f) { f(now); }); }
  eq(errors, [], "errors with the real modules: " + JSON.stringify(errors));
  assert.ok(audio.isPlaying(), "still playing after prism, feedback and A/B");
  assert.strictEqual(doc.byId["t-in-h"].textContent, "Input");
  // Infinite Hold with the real audio: select bars, hold, let the loop run past its end -> swap -> next cycle asked
  var c = doc.byId["chart-canvas"];
  c.dispatch("pointerdown", { clientX: 120, clientY: 40, pointerId: 3 });
  c.dispatch("pointermove", { clientX: 200, clientY: 40, pointerId: 3 });
  c.dispatch("pointerup", { pointerId: 3 });
  doc.byId["hold-btn"].click(); await flush(80);
  var loops = function () { return state.fetches.filter(function (f) { return /\/render$/.test(f.url) && /"loop"/.test(f.init.body); }); };
  assert.strictEqual(loops().length, 2, "cycle 0 + queued cycle 1");
  for (var k = 0; k < 400 && loops().length < 3; k++) {
    var fs4 = rafs; rafs = []; now += 50; FakeCtx.last.currentTime += 0.05; fs4.forEach(function (f) { f(now); });
    if (k % 10 === 0) await flush(6);
  }
  await flush(40);
  assert.ok(loops().length >= 3, "a swap asked for cycle 2: " + loops().length);
  assert.ok(audio.isPlaying(), "still playing in Hold");
  doc.byId["hold-stop"].click(); await flush(60);
  eq(errors, [], "errors with the real modules: " + JSON.stringify(errors));
  assert.ok(audio.isPlaying(), "playing the whole piece again");
});

// ---------------------------------------------------------------- runner
(async function () {
  var failed = 0;
  for (var i = 0; i < tests.length; i++) {
    try { await tests[i].fn(); console.log("ok   " + tests[i].name); }
    catch (e) { failed++; console.log("FAIL " + tests[i].name + "\n     " + (e && e.stack ? e.stack.split("\n").slice(0, 4).join("\n     ") : e)); }
  }
  if (failed) { console.log(failed + " of " + tests.length + " failed"); process.exit(1); }
  console.log("OK (" + tests.length + " tests)");
  process.exit(0);
})();
