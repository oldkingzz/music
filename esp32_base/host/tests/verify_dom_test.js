/* A small fake browser for the /verify page tests: a DOM tree parsed from the REAL web/verify.html, fake timers and
 * clock, a fake server that answers the routes of VERIFY_CONTRACT 4.2 (long poll included), a recording fake audio
 * engine shaped like /product's p_audio.js, a fake BroadcastChannel and localStorage. Node only, no packages.
 * The other verify_*_test.js files require it; run alone it checks the fakes themselves.
 * What it cannot see: layout, CSS, real focus rules, user activation, real Web Audio, real network timing.
 * Run: node host/tests/verify_dom_test.js
 */
"use strict";
var fs = require("fs");
var path = require("path");
var assert = require("assert");

var WEB = path.join(__dirname, "..", "duet_host", "web");
var HTML = fs.readFileSync(path.join(WEB, "verify.html"), "utf8");
var VOID = { input: 1, br: 1, meta: 1, link: 1, img: 1, hr: 1 };

// ---------------------------------------------------------------- elements
function El(tag, doc) {
  this.tagName = String(tag).toUpperCase(); this.doc = doc; this.attrs = {}; this.children = []; this.parentNode = null;
  this._text = ""; this.hidden = false; this.className = ""; this.style = {}; this.disabled = false; this._checked = false;
  this._value = ""; this.valueWrites = 0; this.listeners = {}; this.width = 300; this.height = 150; this.clientWidth = 384; this.clientHeight = 192;
  this.type = ""; this.name = ""; this.placeholder = "";
  var self = this;
  this.classList = {
    add: function (c) { if (!self.classList.contains(c)) self.className = (self.className + " " + c).trim(); },
    remove: function (c) { self.className = self.className.split(/\s+/).filter(function (x) { return x && x !== c; }).join(" "); },
    toggle: function (c, on) { if (on === undefined) on = !self.classList.contains(c); if (on) self.classList.add(c); else self.classList.remove(c); return on; },
    contains: function (c) { return self.className.split(/\s+/).indexOf(c) >= 0; }
  };
}
Object.defineProperty(El.prototype, "textContent", {
  get: function () { return this._text + this.children.map(function (c) { return c.textContent; }).join(""); },
  set: function (v) { this.children.forEach(function (c) { c.parentNode = null; }); this.children = []; this._text = String(v); }
});
// .value writes are counted: the volume test asserts the page never writes the thumb
Object.defineProperty(El.prototype, "value", {
  get: function () { return this._value; },
  set: function (v) { this.valueWrites++; this._value = String(v); }
});
Object.defineProperty(El.prototype, "checked", {
  get: function () { return this._checked; },
  set: function (v) {
    this._checked = !!v;
    var self = this;
    if (v && this.type === "radio" && this.name) this.doc.all().forEach(function (e) { if (e !== self && e.type === "radio" && e.name === self.name) e._checked = false; });
  }
});
Object.defineProperty(El.prototype, "firstChild", { get: function () { return this.children[0] || null; } });
El.prototype.appendChild = function (c) { if (c.parentNode) c.parentNode.removeChild(c); c.parentNode = this; this.children.push(c); return c; };
El.prototype.removeChild = function (c) {
  var i = this.children.indexOf(c);
  if (i < 0) throw new Error("removeChild: not a child");
  this.children.splice(i, 1); c.parentNode = null;
  if (this.doc.activeElement && (this.doc.activeElement === c || c.contains(this.doc.activeElement))) this.doc.activeElement = this.doc.body;
  return c;
};
El.prototype.contains = function (x) { for (var e = x; e; e = e.parentNode) if (e === this) return true; return false; };
El.prototype.setAttribute = function (k, v) {
  v = String(v); this.attrs[k] = v;
  if (k === "id") this.id = v; else if (k === "class") this.className = v; else if (k === "type") this.type = v;
  else if (k === "name") this.name = v; else if (k === "placeholder") this.placeholder = v;
};
El.prototype.getAttribute = function (k) { if (k === "class") return this.className; return this.attrs[k] === undefined ? null : this.attrs[k]; };
El.prototype.addEventListener = function (t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); };
El.prototype.removeEventListener = function () {};
El.prototype.fire = function (t, ev) {
  ev = ev || {}; ev.type = t; ev.target = this; ev.defaultPrevented = false;
  ev.preventDefault = function () { ev.defaultPrevented = true; };
  (this.doc.listeners[t] || []).forEach(function (f) { f(ev); });
  (this.listeners[t] || []).slice().forEach(function (f) { f(ev); });
  return ev;
};
El.prototype.click = function () {
  if (this.disabled) return false;
  if (this.type === "checkbox") { this.checked = !this.checked; this.fire("click"); this.fire("change"); return true; }
  if (this.type === "radio") { if (!this.checked) { this.checked = true; this.fire("click"); this.fire("change"); } return true; }
  this.fire("click", { clientX: 0 });
  return true;
};
El.prototype.focus = function () { var p = this.doc.activeElement; if (p && p !== this) p.fire("blur"); this.doc.activeElement = this; this.fire("focus"); };
El.prototype.blur = function () { if (this.doc.activeElement === this) { this.doc.activeElement = this.doc.body; this.fire("blur"); } };
El.prototype.select = function () { this.selected = true; };
El.prototype.getBoundingClientRect = function () { return { left: 0, top: 0, width: 400, height: 18 }; };
El.prototype.querySelectorAll = function (sel) { return queryAll(this, sel); };
El.prototype.walk = function (f) { f(this); this.children.forEach(function (c) { if (c.walk) c.walk(f); }); };
El.prototype.getContext = function () {
  var calls = this._calls = this._calls || [];
  return new Proxy({}, {
    get: function (o, k) { if (k in o) return o[k]; return function () { calls.push([k].concat([].slice.call(arguments))); }; },
    set: function (o, k, v) { o[k] = v; calls.push(["set:" + String(k), v]); return true; }
  });
};
function queryAll(rootEl, sel) {
  var m = /^\[([a-z-]+)\]$/.exec(sel);
  assert.ok(m, "fake DOM: unsupported selector " + sel);
  var out = [];
  rootEl.children.forEach(function (c) { if (c.walk) c.walk(function (e) { if (e.attrs && e.attrs[m[1]] !== undefined) out.push(e); }); });
  return out;
}

// ---------------------------------------------------------------- parse the real page
function decode(s) { return s.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, "\"").replace(/&amp;/g, "&"); }
function makeDom(html) {
  html = html || HTML;
  var doc = { listeners: {}, hidden: false, title: "", documentElement: { lang: "" }, activeElement: null, execCommandCalls: [] };
  var body = new El("body", doc);
  doc.body = body; doc.activeElement = body;
  var src = html.slice(html.indexOf("<body"));
  src = src.slice(src.indexOf(">") + 1);
  src = src.replace(/<!--[\s\S]*?-->/g, "").replace(/<script[\s\S]*?<\/script>/g, "");
  var stack = [body];
  var re = /<(\/?)([a-zA-Z][a-zA-Z0-9]*)(\s[^<>]*?)?(\/?)>|([^<]+)/g, m;
  while ((m = re.exec(src))) {
    if (m[5] !== undefined) {
      var txt = m[5];
      if (txt.trim()) { var top = stack[stack.length - 1]; var tn = new El("#text", doc); tn._text = decode(txt.replace(/\s+/g, " ")); top.appendChild(tn); }
      continue;
    }
    var tag = m[2].toLowerCase();
    if (m[1]) {   // closing tag
      if (tag === "body" || tag === "html") break;
      for (var i = stack.length - 1; i > 0; i--) if (stack[i].tagName === tag.toUpperCase()) { stack.length = i; break; }
      continue;
    }
    var e = new El(tag, doc);
    var are = /([a-zA-Z_:][-a-zA-Z0-9_:.]*)(?:\s*=\s*"([^"]*)")?/g, a;
    while ((a = are.exec(m[3] || ""))) {
      var k = a[1].toLowerCase(), v = a[2] === undefined ? "" : decode(a[2]);
      if (k === "hidden") e.hidden = true;
      else if (k === "disabled") e.disabled = true;
      else if (k === "checked") e._checked = true;
      else if (k === "value") { e._value = v; e.attrs.value = v; }
      else e.setAttribute(k, v);
    }
    stack[stack.length - 1].appendChild(e);
    if (!VOID[tag] && !m[4]) stack.push(e);
  }
  doc.all = function () { var out = []; body.walk(function (x) { if (x !== body && x.tagName !== "#TEXT") out.push(x); }); return out; };
  doc.getElementById = function (id) { var hit = null; body.walk(function (x) { if (!hit && x.id === id) hit = x; }); return hit; };
  doc.createElement = function (t) { return new El(t, doc); };
  doc.createTextNode = function (s) { var e = new El("#text", doc); e._text = String(s); return e; };
  doc.querySelectorAll = function (sel) { return queryAll(body, sel); };
  doc.addEventListener = function (t, f) { (doc.listeners[t] = doc.listeners[t] || []).push(f); };
  doc.execCommand = function (c) { doc.execCommandCalls.push(c); return false; };
  doc.$ = doc.getElementById;
  // visible text in reading order (hidden subtrees left out); form values not included
  doc.visibleText = function (el) {
    var out = [];
    (function walk(x) {
      if (x.hidden) return;
      if (x.tagName === "#TEXT") { if (x._text.trim()) out.push(x._text.trim()); return; }
      if (x._text && x._text.trim()) out.push(x._text.trim());
      x.children.forEach(walk);
    })(el || body);
    return out;
  };
  return doc;
}

// ---------------------------------------------------------------- time
function fakeTime(startMs) {
  var T = { now: startMs || Date.UTC(2026, 10, 28, 20, 0, 0), q: [], seq: 0 };
  T.setTimeout = function (f, ms) { var id = ++T.seq; T.q.push({ id: id, at: T.now + Math.max(0, ms || 0), f: f, every: 0 }); return id; };
  T.setInterval = function (f, ms) { var id = ++T.seq; T.q.push({ id: id, at: T.now + ms, f: f, every: ms }); return id; };
  T.clear = function (id) { T.q = T.q.filter(function (x) { return x.id !== id; }); };
  T.advanceSync = function (ms) {
    var end = T.now + ms, n = 0;
    for (;;) {
      var due = T.q.filter(function (x) { return x.at <= end; }).sort(function (a, b) { return a.at - b.at || a.id - b.id; })[0];
      if (!due) break;
      if (++n > 20000) throw new Error("runaway timers");
      T.now = due.at;
      if (due.every) due.at += due.every; else T.q = T.q.filter(function (x) { return x !== due; });
      due.f();
    }
    T.now = end;
  };
  return T;
}
function flush(n) {
  var p = Promise.resolve();
  for (var i = 0; i < (n || 30); i++) p = p.then(function () { return new Promise(function (r) { setImmediate(r); }); });
  return p;
}
// advance fake time in small steps, letting promises settle between them
function advance(T, ms, step) {
  step = step || 100;
  var p = flush();
  for (var t = 0; t < ms; t += step) (function (d) { p = p.then(function () { T.advanceSync(d); return flush(); }); })(Math.min(step, ms - t));
  return p;
}

function copy(o) { return JSON.parse(JSON.stringify(o)); }

// ---------------------------------------------------------------- the fake server
// srv.state is the server's state (S's shape); srv.set(patchFn) changes it, bumps rev and answers waiting polls.
function fakeServer(T, initial, opts) {
  opts = opts || {};
  var srv = { state: copy(initial), gets: [], posts: [], waiting: [], down: false, notes: { version: 1, cards: {}, updated: null },
    notesFail: false, text: null, songs: opts.songs || {}, postReply: {}, postFail: {}, holdPosts: false, held: [] };
  srv.set = function (fn) {
    fn(srv.state);
    srv.state.rev = (srv.state.rev || 0) + 1;
    var w = srv.waiting; srv.waiting = [];
    w.forEach(function (x) { T.clear(x.timer); x.res(copy(srv.state)); });
  };
  srv.restart = function (st) {           // a new server process: rev starts again from a small number
    srv.state = copy(st);
    var w = srv.waiting; srv.waiting = [];
    w.forEach(function (x) { T.clear(x.timer); x.rej(new TypeError("Failed to fetch")); });
  };
  function abortable(o, res, rej, onAbort) {
    if (o && o.signal) {
      if (o.signal.aborted) { rej(Object.assign(new Error("aborted"), { name: "AbortError" })); return true; }
      o.signal.addEventListener("abort", function () { onAbort(); rej(Object.assign(new Error("aborted"), { name: "AbortError" })); });
    }
    return false;
  }
  srv.api = {
    get: function (p, o) {
      srv.gets.push(p);
      if (srv.down) return Promise.reject(new TypeError("Failed to fetch"));
      if (p.indexOf("/api/verify/state") === 0) {
        var q = /since=(-?\d+)&wait=([\d.]+)/.exec(p);
        if (!q || Number(q[1]) < srv.state.rev || Number(q[2]) <= 0) return Promise.resolve(copy(srv.state));
        return new Promise(function (res, rej) {
          var x = { res: res, rej: rej, timer: null, path: p };
          if (abortable(o, res, rej, function () { T.clear(x.timer); srv.waiting = srv.waiting.filter(function (y) { return y !== x; }); x.aborted = true; })) return;
          x.timer = T.setTimeout(function () { srv.waiting = srv.waiting.filter(function (y) { return y !== x; }); res(copy(srv.state)); }, Number(q[2]) * 1000);
          srv.waiting.push(x);
        });
      }
      if (p.indexOf("/api/verify/song?id=") === 0) {
        var id = decodeURIComponent(p.split("=")[1]);
        return srv.songs[id] ? Promise.resolve(copy(srv.songs[id])) : Promise.reject(Object.assign(new Error("unknown source '" + id + "'"), { status: 404 }));
      }
      if (p === "/api/verify/notes") return srv.notesGetFail ? Promise.reject(new Error("HTTP 500")) : Promise.resolve(copy(srv.notes));
      return Promise.reject(Object.assign(new Error("not found: " + p), { status: 404 }));
    },
    getText: function (p) {
      srv.gets.push(p);
      if (p === "/api/verify/notes?format=text") return Promise.resolve(srv.text !== null ? srv.text : "Duet /verify flaw notes\n" + JSON.stringify(srv.notes.cards));
      return Promise.reject(new Error("HTTP 404"));
    },
    post: function (p, body, o) {
      srv.posts.push([p, copy(body), o || {}]);
      if (srv.down) return Promise.reject(new TypeError("Failed to fetch"));
      if (p === "/api/verify/notes") {
        if (srv.notesFail) return Promise.reject(new Error("HTTP 500"));
        var c = srv.notes.cards[body.card] = srv.notes.cards[body.card] || { checks: {}, labels: {}, text: "" };
        Object.assign(c.checks, body.checks || {}); Object.assign(c.labels, body.labels || {});
        if (body.text !== undefined) c.text = body.text;
        return Promise.resolve({ ok: true, card: body.card });
      }
      if (srv.postFail[p]) return Promise.reject(Object.assign(new Error(srv.postFail[p]), { status: 400 }));   // like S's {"error"} with 400
      var reply = srv.postReply[p] ? srv.postReply[p](body) : { ok: true, rev: srv.state.rev };
      if (srv.holdPosts && p !== "/api/verify/clientlog" && p !== "/api/verify/now") return new Promise(function (res) { srv.held.push(function () { res(reply); }); });
      return Promise.resolve(reply);
    }
  };
  srv.posted = function (p) { return srv.posts.filter(function (x) { return x[0] === p; }); };
  srv.lastPoll = function () { var g = srv.gets.filter(function (x) { return x.indexOf("/api/verify/state") === 0; }); return g[g.length - 1]; };
  return srv;
}

// ---------------------------------------------------------------- fake audio (records, shaped like p_audio.js)
function fakeAudio() {
  var A = { calls: [], st: "none", pos: 0, isPlaying: false, dur: 80, snap: { loading: [], errors: [] } };
  A.ensure = function () { A.calls.push(["ensure"]); A.st = "running"; return Promise.resolve(); };
  A.state = function () { return A.st; };
  A.running = function () { return A.st === "running"; };
  A.load = function (tb, o) { A.calls.push(["load", tb.id, copy(o || {})]); if (o && o.position != null) A.pos = o.position; };
  A.setRecipe = function (r) { A.calls.push(["setRecipe", copy(r)]); };
  A.play = function () { A.calls.push(["play"]); A.isPlaying = true; };
  A.pause = function () { A.calls.push(["pause"]); A.isPlaying = false; };
  A.seek = function (p) { A.calls.push(["seek", p]); A.pos = p; };
  A.position = function () { return A.pos; };
  A.duration = function () { return A.dur; };
  A.playing = function () { return A.isPlaying; };
  // waitMode: play() only asks; the clock starts when the test calls A.decoded() (like p_audio during a decode)
  A.wantPlay = false;
  A.play = function () { A.calls.push(["play"]); if (A.waitMode) A.wantPlay = true; else A.isPlaying = true; };
  A.pause = function () { A.calls.push(["pause"]); A.isPlaying = false; A.wantPlay = false; };
  A.decoded = function () { if (A.wantPlay) { A.wantPlay = false; A.isPlaying = true; } };
  A.waiting = function () { return A.wantPlay && !A.isPlaying; };
  A.snapshot = function () { return A.snap; };
  A.named = function (n) { return A.calls.filter(function (c) { return c[0] === n; }); };
  return A;
}

function fakeStorage() {
  var m = {};
  return { getItem: function (k) { return m[k] === undefined ? null : m[k]; }, setItem: function (k, v) { m[k] = String(v); },
    removeItem: function (k) { delete m[k]; }, _m: m };
}
function makeBroadcast() {
  var chans = [];
  function BC(name) { this.name = name; this.onmessage = null; chans.push(this); }
  BC.prototype.postMessage = function (data) { var self = this; chans.forEach(function (c) { if (c !== self && c.name === self.name && c.onmessage) c.onmessage({ data: copy(data) }); }); };
  return BC;
}
function FakeAbortController() {
  var sig = { aborted: false, ls: [], addEventListener: function (t, f) { sig.ls.push(f); } };
  this.signal = sig;
  this.abort = function () { if (sig.aborted) return; sig.aborted = true; sig.ls.forEach(function (f) { f(); }); };
}

module.exports = { HTML: HTML, WEB: WEB, makeDom: makeDom, fakeTime: fakeTime, flush: flush, advance: advance, copy: copy,
  fakeServer: fakeServer, fakeAudio: fakeAudio, fakeStorage: fakeStorage, makeBroadcast: makeBroadcast, FakeAbortController: FakeAbortController };

if (require.main === module) {
  var d = makeDom();
  assert.ok(d.$("card-m1") && d.$("card-m1").tagName === "ARTICLE", "card-m1 parsed");
  assert.ok(d.$("fl-m1-text").parentNode.id === "flaw-m1", "the note field sits inside its card's flaw block");
  assert.ok(d.$("flaw-m1").parentNode.id === "card-m1", "flaw block inside the card");
  assert.strictEqual(d.$("vol").value, "0");
  assert.strictEqual(d.$("vol").valueWrites, 0);
  assert.ok(d.$("flaw-m2").querySelectorAll("[data-card]").length === 8, "m2: 5 checks + 2 radios + text");
  assert.strictEqual(d.$("vol-num").textContent, "0");
  var T = fakeTime(0), n = 0;
  T.setTimeout(function () { n++; }, 50); T.setInterval(function () { n += 10; }, 100); T.advanceSync(250);
  assert.strictEqual(n, 21);
  console.log("verify_dom_test: OK");
}
