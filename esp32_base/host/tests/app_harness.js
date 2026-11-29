// Runs the customer page's inline <script> (web/app.html) without a browser, against a small hand-written DOM and
// a fetch stub that serves JSON recorded from the real server running the live simulator (test_web_live.py,
// TestCustomerPage, writes it). Node only, no packages. The developer page has its own harness (page_harness.js).
//
//   node app_harness.js <app.html> <fixtures.json>
//
// Prints one line per check and exits 1 if any check failed. What it cannot see: layout, CSS, colours, the real
// size of the note picture, focus rings, real timing. Time is fake (setTimeout and Date.now are driven here).
"use strict";
const fs = require("fs");
const vm = require("vm");

const HTML = fs.readFileSync(process.argv[2], "utf8");
const FIX = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));

let failures = 0, passes = 0;
function check(name, ok, detail) {
  if (ok) { passes++; console.log("ok   " + name); }
  else { failures++; console.log("FAIL " + name + (detail !== undefined ? "  -- " + JSON.stringify(detail).slice(0, 600) : "")); }
}

const scripts = [...HTML.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
check("exactly one inline script", scripts.length === 1, scripts.length);
const SCRIPT = scripts[0];
const BODY = HTML.slice(HTML.indexOf("<body>"), HTML.indexOf("<script>"));

// words a customer must never see (case-insensitive, whole words for the Latin ones)
const BANNED = [/GPIO/i, /firmware/i, /固件/, /\bfake\b/i, /假麦克风/, /I2S/i, /plug-?in/i, /插件/, /\bsim(ulator)?\b/i,
                /模拟器/, /\bserial\b/i, /串口/, /\bport\b/i, /protocol/i, /协议/, /\bLIVE\b/, /现场/, /third_below/,
                /\bMIDI\b/i, /\bdebug\b/i, /调试/, /\bJSON\b/i, /\bAPI\b/i, /\bUSB id\b/i, /日志/, /\blog(s)?\b/i,
                /\bpin(s)?\b/i, /接线/, /wiring/i, /\bboard\b/i, /板子/, /\bstandin\b/i, /替身/];
function bannedIn(text) { return BANNED.filter(re => re.test(text)).map(String); }

// ---------------------------------------------------------------- the HTML: elements with an id
function parseTags() {
  const out = [];
  for (const m of BODY.matchAll(/<([a-zA-Z][a-zA-Z0-9]*)(\s[^<>]*)?>/g)) {
    const attrs = {};
    for (const a of (m[2] || "").matchAll(/([a-zA-Z_:][-a-zA-Z0-9_:.]*)(?:\s*=\s*"([^"]*)")?/g)) attrs[a[1].toLowerCase()] = a[2] === undefined ? "" : a[2];
    out.push({ tag: m[1].toUpperCase(), attrs, index: m.index, end: m.index + m[0].length });
  }
  return out;
}
const TAGS = parseTags();
function staticText(id) {          // the text right after an element's opening tag, up to the next tag
  const t = TAGS.find(x => x.attrs.id === id);
  if (!t) return null;
  const rest = BODY.slice(t.end);
  return rest.slice(0, rest.indexOf("<"));
}

// ---------------------------------------------------------------- a small DOM
class TextNode { constructor(t) { this.nodeType = 3; this._t = String(t); } get textContent() { return this._t; } }
class Element {
  constructor(tag, attrs, doc) {
    this.nodeType = 1; this.tagName = tag; this.doc = doc; this.children = []; this.parentNode = null; this.listeners = {};
    this.attrs = Object.assign({}, attrs || {});
    this.id = this.attrs.id || "";
    this.hidden = "hidden" in this.attrs;
    this.disabled = "disabled" in this.attrs;
    this.type = this.attrs.type || "";
    this.checked = "checked" in this.attrs;
    this.value = this.attrs.value !== undefined ? this.attrs.value : "";
    this._text = "";
    this.clientWidth = 0; this.clientHeight = 0;
  }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k === "class") this.className = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  hasAttribute(k) { return k in this.attrs; }
  get className() { return this.attrs.class || ""; }
  set className(v) { this.attrs.class = String(v); }
  get classList() {
    const self = this;
    const list = () => self.className.split(/\s+/).filter(Boolean);
    return { contains: c => list().includes(c), add: c => { if (!list().includes(c)) self.className = list().concat([c]).join(" "); },
             remove: c => { self.className = list().filter(x => x !== c).join(" "); } };
  }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(""); }
  set textContent(v) { this.children = []; this._text = String(v); }
  appendChild(n) { this.children.push(n); n.parentNode = this; return n; }
  replaceChildren(...nodes) { this.children = []; this._text = ""; nodes.forEach(n => this.appendChild(n)); }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  dispatch(type) { (this.listeners[type] || []).forEach(fn => fn.call(this, { type, target: this })); }
  click() {
    if (this.disabled) return false;
    if (this.type === "checkbox") { this.checked = !this.checked; this.dispatch("click"); this.dispatch("change"); return true; }
    this.dispatch("click");
    return true;
  }
  walk(fn) { fn(this); this.children.forEach(c => { if (c.nodeType === 1) c.walk(fn); }); }
}

function makeDocument() {
  const doc = { byId: {}, title: "" };
  TAGS.forEach(t => {
    if (t.attrs.id === undefined) return;
    const e = new Element(t.tag, t.attrs, doc);
    if (t.tag === "SELECT") {
      const inner = BODY.slice(t.end, BODY.indexOf("</select>", t.end));
      const sel = inner.match(/<option value="([^"]*)" selected>/);
      e.value = sel ? sel[1] : "";
    }
    doc.byId[t.attrs.id] = e;
  });
  doc.documentElement = new Element("HTML", { lang: (HTML.match(/<html lang="([^"]*)"/) || [])[1] || "" }, doc);
  doc.getElementById = id => doc.byId[id] || null;
  doc.createElement = tag => new Element(String(tag).toUpperCase(), {}, doc);
  doc.createElementNS = (ns, tag) => { const e = new Element(String(tag), {}, doc); e.ns = ns; return e; };
  doc.createTextNode = t => new TextNode(t);
  return doc;
}

// ---------------------------------------------------------------- one page with fake time and network
function makePage(routes, opts) {
  opts = opts || {};
  const doc = makeDocument();
  const errors = [], timers = [], pending = [], calls = [];
  let now = 1000000, tid = 1;
  const storage = opts.storage || {};
  function fetchStub(path, opt) {
    const method = (opt && opt.method) || "GET";
    let body = null;
    try { body = opt && opt.body ? JSON.parse(opt.body) : null; } catch (e) { body = opt.body; }
    calls.push({ method, path, body });
    return new Promise((resolve, reject) => {
      pending.push(() => {
        const key = method + " " + path.split("?")[0];
        let r = routes[key];
        if (typeof r === "function") r = r(body, path);
        if (r === undefined) r = { status: 404, json: { error: "not found" } };
        if (r.network) { reject(new TypeError("Failed to fetch")); return; }
        const status = r.status || 200;
        resolve({ ok: status >= 200 && status < 300, status, text: () => Promise.resolve(JSON.stringify(r.json)) });
      });
    });
  }
  const win = {
    location: { search: opts.search || "" },
    addEventListener() {}
  };
  Object.defineProperty(win, "localStorage", {
    get() {
      if (opts.storageThrows) throw new Error("SecurityError");
      return { getItem: k => (k in storage ? storage[k] : null), setItem: (k, v) => { storage[k] = String(v); } };
    }
  });
  const ctx = vm.createContext({
    document: doc, window: win, fetch: fetchStub, console,
    setTimeout: (fn, ms) => { const id = tid++; timers.push({ id, at: now + Math.max(0, Number(ms) || 0), fn }); return id; },
    clearTimeout: id => { const i = timers.findIndex(t => t.id === id); if (i >= 0) timers.splice(i, 1); }
  });
  ctx.__now = () => now;
  vm.runInContext("Date.now = function () { return __now(); };", ctx);
  function guard(fn) { try { fn(); } catch (e) { errors.push(String(e && e.stack || e)); } }
  async function settle() {
    for (let k = 0; k < 50; k++) {
      await new Promise(r => setImmediate(r));
      if (!pending.length) { await new Promise(r => setImmediate(r)); if (!pending.length) return; }
      pending.splice(0, pending.length).forEach(f => guard(f));
    }
  }
  async function advance(ms) {
    const end = now + ms;
    let fired = 0;
    while (true) {
      await settle();
      timers.sort((a, b) => a.at - b.at || a.id - b.id);
      const t = timers[0];
      if (!t || t.at > end) break;
      if (++fired > 50 + ms / 5 || timers.length > 50) { errors.push("runaway timers"); timers.splice(0); break; }
      timers.shift();
      now = Math.max(now, t.at);
      guard(t.fn);
    }
    now = end;
    await settle();
  }
  const page = {
    doc, errors, calls, storage, settle, advance,
    $: id => doc.getElementById(id),
    text: id => doc.getElementById(id).textContent,
    click: id => { let r; guard(() => { r = doc.getElementById(id).click(); }); return r; },
    setValue: (id, v) => { guard(() => { const e = doc.getElementById(id); e.value = String(v); e.dispatch("input"); e.dispatch("change"); }); },
    start() { guard(() => vm.runInContext(SCRIPT, ctx, { filename: "app.html<script>" })); },
    posts: path => calls.filter(c => c.method === "POST" && (!path || c.path === path)),
    polls: () => calls.filter(c => c.path.startsWith("/api/live/poll")).length,
    rects() {
      const out = [];
      doc.byId["roll-svg"].walk(e => { if (e.tagName === "rect" && e.getAttribute("data-voice")) out.push(e); });
      return out;
    },
    notes(voice) {
      return page.rects().filter(r => !voice || r.getAttribute("data-voice") === voice)
        .map(r => [r.getAttribute("data-voice"), Number(r.getAttribute("data-midi")), Number(r.getAttribute("data-t0")), Number(r.getAttribute("data-t1"))]);
    },
    visibleText() {          // every text and label the page shows (hidden elements left out)
      const parts = [doc.title];
      Object.values(doc.byId).forEach(e => {
        if (e.hidden) return;
        e.walk(x => {
          if (x._text) parts.push(x._text);
          ["aria-label", "title"].forEach(a => { if (x.getAttribute(a)) parts.push(x.getAttribute(a)); });
        });
      });
      return parts.join(" | ");
    }
  };
  return page;
}

process.on("unhandledRejection", e => { failures++; console.log("FAIL unhandled promise rejection: " + (e && e.stack || e)); });

const ZH = { idle: "按下按钮，唱一段或放一段旋律", off_sub: "第一次按会先连上 Duet。", no_duet: "没找到 Duet。请检查 USB 线，然后再试一次。",
             rec_now: "正在听…", play_both: "正在放：你的旋律 + Duet 的和声", no_notes: "没听清。靠近一点再试一次。" };
const NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const noteName = m => NAMES[m % 12] + (Math.floor(m / 12) - 1);
const sameList = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const sortN = l => l.slice().sort((x, y) => x[2] - y[2] || x[0].localeCompare(y[0]) || x[1] - y[1]);

function common(name, p) {
  check(name + ": nothing threw", p.errors.length === 0, p.errors.slice(0, 3));
  const bad = bannedIn(p.visibleText());
  check(name + ": no developer words in what is shown", bad.length === 0, { bad, text: p.visibleText().slice(0, 400) });
  check(name + ": no server error text is shown", !/not found|no board|error|Traceback|服务器出错|\/dev\/cu/.test(
    Object.values(p.doc.byId).filter(e => !e.hidden && e.id !== "dev-link").map(e => e.textContent).join(" ")));
  check(name + ": never sends target auto", p.posts("/api/link").every(c => c.body && c.body.target !== "auto") || name.startsWith("connect"));
}

async function main() {
  // ============================================================ static: the HTML before any script runs
  (function staticChecks() {
    const bodyText = BODY.replace(/<svg[\s\S]*?<\/svg>/g, " ").replace(/<[^>]+>/g, " ");
    const ariaText = [...BODY.matchAll(/(?:aria-label|title)="([^"]*)"/g)].map(m => m[1]).join(" ");
    check("static page text has no developer words", bannedIn(bodyText + " " + ariaText).length === 0, bannedIn(bodyText + " " + ariaText));
    const strBlock = SCRIPT.slice(SCRIPT.indexOf("var STR = {"), SCRIPT.indexOf("// static elements"));
    const literals = [...strBlock.matchAll(/"((?:[^"\\]|\\.)*)"/g)].map(m => m[1]).join(" ");
    check("the word tables (both languages) have no developer words", strBlock.length > 500 && bannedIn(literals).length === 0, bannedIn(literals));
    check("first frame: the button says 录音", staticText("rec-label") === "录音", staticText("rec-label"));
    check("first frame: the status line is the idle line", staticText("status") === ZH.idle, staticText("status"));
    check("first frame: pill says 未连接", staticText("pill-text") === "未连接");
    check("first frame: the picture's placeholder is there and not hidden",
          !TAGS.find(t => t.attrs.id === "roll-empty").attrs.hasOwnProperty("hidden") && /你唱的音会一个个画在这里/.test(BODY));
    check("legend 你 / Duet", staticText("t-you") === "你" && staticText("t-duet") === "Duet");
    check("footer link to /dev", /<a href="\/dev" id="dev-link">开发者面板 \/ Developer panel<\/a>/.test(BODY));
    check("board button hint", staticText("t-hint") === "也可以直接按 Duet 上的按钮：长按开始录，短按停下并播放。");
    const a = id => TAGS.find(t => t.attrs.id === id).attrs;
    check("音高 slider -12..12 step 1 at 0", a("pitch").min === "-12" && a("pitch").max === "12" && a("pitch").step === "1" && a("pitch").value === "0");
    check("速度 slider 50..150 at 100", a("speed").min === "50" && a("speed").max === "150" && a("speed").value === "100");
    check("音量 slider 0..100 at 30", a("vol").min === "0" && a("vol").max === "100" && a("vol").value === "30");
    check("two voice toggles start on", "checked" in a("mel") && "checked" in a("harm"));
    const keys = [...BODY.matchAll(/<option value="(\d+)"( selected)?>([^<]+)<\/option>/g)];
    check("key selector: 12 keys C..B, C selected", keys.length === 12 && keys[0][1] === "0" && keys[0][2] && keys[0][3] === "C" &&
          keys[11][3] === "B", keys.map(k => k[3]));
    check("no emoji in the page", !/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/u.test(HTML));
    check("icons are inline SVG (record dot, stop square, play triangle)",
          /class="i-dot"/.test(BODY) && /class="i-sq"/.test(BODY) && /<path d="M3 1.5 L12.5 7 L3 12.5 Z"\/>/.test(BODY));
  })();

  // ============================================================ 1. first render, nothing connected
  {
    const p = makePage({ "GET /api/live/poll": { json: FIX.none.poll } });
    p.start();
    await p.advance(100);
    common("no link", p);
    check("no link: button 录音, idle mode", p.text("rec-label") === "录音" && p.$("rec").getAttribute("data-mode") === "idle");
    check("no link: idle line + 'first press connects'", p.text("status") === ZH.idle && p.text("sub") === ZH.off_sub, [p.text("status"), p.text("sub")]);
    check("no link: pill 未连接, off", p.text("pill-text") === "未连接" && p.$("pill").getAttribute("data-state") === "off");
    check("no link: the placeholder shows, no notes drawn", !p.$("roll-empty").hidden && p.rects().length === 0 &&
          p.$("roll-svg").getAttribute("data-kind") === "empty");
    check("no link: 再放一遍 is off", p.$("again").disabled === true);
    check("no link: 原调 / 原速 / 30", p.text("pitch-out") === "原调" && p.text("speed-out") === "原速" && p.text("vol-out") === "30");
    check("no link: nothing posted, the page only polls", p.posts().length === 0 && p.polls() >= 1, p.calls);
    await p.advance(4000);
    check("no link: slow poll (about every 1.5 s)", p.polls() >= 3 && p.polls() <= 5, p.polls());
    check("no link: language Chinese by default", p.doc.documentElement.getAttribute("lang") === "zh-CN");
  }

  // ============================================================ 2. connecting fails
  {
    let linkCalls = 0;
    const p = makePage({
      "GET /api/live/poll": { json: FIX.none.poll },
      "POST /api/link": () => { linkCalls++; return { status: 400, json: { error: "no board found (looking for USB id 303A:1001)" } }; }
    });
    p.start();
    await p.advance(100);
    p.click("rec");
    check("connect: while connecting the pill and button say so", p.text("pill-text") === "连接中…" && p.text("rec-label") === "连接中…" &&
          p.text("status") === "正在连接 Duet…", [p.text("pill-text"), p.text("rec-label"), p.text("status")]);
    await p.advance(200);
    common("connect failure", p);
    check("connect: target auto without the test hook", p.posts("/api/link").length === 1 && p.posts("/api/link")[0].body.target === "auto");
    check("connect: plain-words failure", p.text("status") === ZH.no_duet, p.text("status"));
    check("connect: a retry button", !p.$("retry").hidden && p.text("retry") === "再试一次");
    check("connect: no take was started", p.posts("/api/take/start").length === 0);
    check("connect: pill back to 未连接", p.text("pill-text") === "未连接");
    p.click("retry");
    await p.advance(200);
    check("connect: retry tries again", linkCalls === 2 && p.text("status") === ZH.no_duet);
    p.click("lang-en");
    check("connect: the failure in English", p.text("status") === "Couldn't find Duet. Check the USB cable, then try again." &&
          p.text("retry") === "Try again", p.text("status"));
  }

  // ============================================================ 3. a whole take on the simulator (recorded from the server)
  {
    let phase = "none";
    const routes = {
      "GET /api/live/poll": () => ({ json: FIX[phase].poll }),
      "POST /api/link": b => ({ json: FIX.link_reply }),
      "POST /api/take/start": b => { phase = "recording"; return { json: FIX.start_reply }; },
      "POST /api/take/stop": b => { phase = "playing"; return { json: FIX.stop_reply }; },
      "GET /api/take/current": () => ({ json: FIX.current }),
      "POST /api/take/play": b => { phase = "replaying"; return { json: FIX.replay_reply }; },
      "POST /api/take/stop_play": () => { phase = "replay_stopped"; return { json: FIX.stop_play_reply }; }
    };
    const p = makePage(routes, { search: "?target=sim-live&fake=1" });
    p.start();
    await p.advance(100);
    p.click("rec");
    await p.advance(300);
    const link = p.posts("/api/link"), start = p.posts("/api/take/start");
    check("take: connects to the simulator with ?target=sim-live", link.length === 1 && link[0].body.target === "sim-live", link);
    check("take: then starts a take with the built-in melody (?fake=1)", start.length === 1 && start[0].body.fake === true &&
          start[0].body.plugin === "third_below" && start[0].body.tonic === 0 && start[0].body.volume === 30 &&
          start[0].body.transpose === 0 && start[0].body.tempo === 100 && start[0].body.melody === true && start[0].body.harmony === true, start);
    common("recording", p);
    check("recording: button 停止 + m:ss, rec mode", p.text("rec-label") === "停止" && /^\d+:\d\d$/.test(p.text("rec-time")) &&
          p.$("rec").getAttribute("data-mode") === "rec", [p.text("rec-label"), p.text("rec-time")]);
    const her = FIX.recording.poll.now.her;
    check("recording: status says it listens (and the note heard)", her >= 0 ? p.text("status") === "正在听… 你唱的音：" + noteName(her)
          : p.text("status") === ZH.rec_now, [p.text("status"), her]);
    check("recording: pill 已连接", p.text("pill-text") === "已连接");
    const heardOn = FIX.recording.poll.events.filter(e => e.take && e.kind === 1).map(e => e.midi);
    check("recording: the picture draws her notes as heard, no harmony yet", p.$("roll-svg").getAttribute("data-kind") === "rec" &&
          sameList(p.notes("you").map(n => n[1]), heardOn) && p.notes("duet").length === 0 && heardOn.length >= 2,
          { drawn: p.notes("you"), heardOn });
    check("recording: a record head is drawn", p.$("roll-svg").getAttribute("data-head") !== "");
    check("recording: the placeholder is gone", p.$("roll-empty").hidden === true);
    check("recording: 再放一遍 is off", p.$("again").disabled === true);
    // stop -> plays
    p.click("rec");
    await p.advance(300);
    common("playing", p);
    check("playing: stop asked to play", p.posts("/api/take/stop").length === 1 && p.posts("/api/take/stop")[0].body.play === true);
    check("playing: button 停止播放, play mode", p.text("rec-label") === "停止播放" && p.$("rec").getAttribute("data-mode") === "play");
    check("playing: status", p.text("status") === ZH.play_both, p.text("status"));
    check("playing: the picture is the whole take, both voices, as the board plays it",
          p.$("roll-svg").getAttribute("data-kind") === "take" && sameList(sortN(p.notes()), sortN(FIX.expect_base)),
          { drawn: p.notes(), want: FIX.expect_base });
    const head = Number(p.$("roll-svg").getAttribute("data-head"));
    check("playing: a playhead", p.$("roll-svg").getAttribute("data-head") !== "" && head >= 0, head);
    await p.advance(400);
    const head2 = Number(p.$("roll-svg").getAttribute("data-head"));
    check("playing: the playhead follows the poll", isFinite(head2) && head2 >= 0);
    // done
    phase = "done";
    await p.advance(1600);
    common("done", p);
    check("done: button 录音 again", p.text("rec-label") === "录音" && p.$("rec").getAttribute("data-mode") === "idle");
    check("done: status counts the notes", p.text("status") === "录到 " + FIX.current.notes.length + " 个音", p.text("status"));
    check("done: 再放一遍 on", p.$("again").disabled === false);
    check("done: the picture stays, no playhead", sameList(sortN(p.notes()), sortN(FIX.expect_base)) && p.$("roll-svg").getAttribute("data-head") === "");
    // replay with other settings
    p.setValue("pitch", 3);
    p.setValue("speed", 150);
    check("settings: 高 3 个半音 / 150%", p.text("pitch-out") === "高 3 个半音" && p.text("speed-out") === "150%", [p.text("pitch-out"), p.text("speed-out")]);
    check("settings: the picture previews the played notes", sameList(sortN(p.notes()), sortN(FIX.expect_tt)), { drawn: p.notes(), want: FIX.expect_tt });
    p.setValue("pitch", -2);
    check("settings: 低 2 个半音", p.text("pitch-out") === "低 2 个半音");
    p.setValue("pitch", 3);
    p.click("again");
    await p.advance(300);
    common("replaying", p);
    const play = p.posts("/api/take/play");
    check("replay: sends pitch and speed", play.length === 1 && play[0].body.transpose === 3 && play[0].body.tempo === 150 &&
          play[0].body.melody === true && play[0].body.harmony === true && play[0].body.volume === 30, play);
    check("replay: playing, drawn as the board plays it (+3, 150 %)", p.text("rec-label") === "停止播放" &&
          sameList(sortN(p.notes()), sortN(FIX.expect_tt)), { drawn: p.notes() });
    p.click("rec");
    await p.advance(300);
    check("replay: 停止播放 stops it", p.posts("/api/take/stop_play").length === 1 && p.text("rec-label") === "录音");
    // the two voices: at least one stays on
    p.click("harm");
    check("voices: harmony off greys Duet's notes", p.rects().filter(r => r.getAttribute("data-voice") === "duet").every(r => r.classList.contains("muted")) &&
          p.rects().filter(r => r.getAttribute("data-voice") === "you").every(r => !r.classList.contains("muted")));
    check("voices: the last voice on cannot be switched off", p.$("mel").disabled === true && p.click("mel") === false && p.$("mel").checked === true);
    p.click("harm");
    check("voices: both on again", p.$("mel").checked && p.$("harm").checked && !p.$("mel").disabled && !p.$("harm").disabled);
    p.setValue("key", "7");
    p.setValue("pitch", 0);
    p.setValue("speed", 100);
    // English
    p.click("lang-en");
    common("english", p);
    check("english: words switch", p.text("rec-label") === "Record" && p.text("status") === "Got " + FIX.current.notes.length + " notes" &&
          p.text("t-promise") === "Sing something. Duet adds the harmony." && p.text("pill-text") === "Connected" &&
          p.text("pitch-out") === "Original key" && p.text("speed-out") === "Original speed" && p.text("t-you") === "You",
          [p.text("rec-label"), p.text("status"), p.text("pitch-out")]);
    check("english: html lang and the choice remembered", p.doc.documentElement.getAttribute("lang") === "en" && p.storage["duet.lang"] === "en");
    p.setValue("pitch", 1);
    check("english: 1 semitone up", p.text("pitch-out") === "1 semitone up");
    p.click("rec");
    await p.advance(300);
    const start2 = p.posts("/api/take/start");
    check("key: the next take sends the chosen key as the tonic", start2.length === 2 && start2[1].body.tonic === 7, start2.map(c => c.body));
    p.click("lang-zh");
    check("chinese again", p.text("t-promise") === "唱一段，Duet 给你配上和声。" && p.storage["duet.lang"] === "zh");
    common("end of take", p);
  }

  // ============================================================ 4. a take started with the board's button
  {
    const p = makePage({ "GET /api/live/poll": { json: FIX.button_recording.poll } });
    p.start();
    await p.advance(100);
    const n0 = p.polls();
    await p.advance(1000);
    common("button take", p);
    check("button take: the page follows it without a click", p.text("rec-label") === "停止" && p.$("rec").getAttribute("data-mode") === "rec" &&
          p.posts().length === 0);
    check("button take: fast polling while it records", p.polls() - n0 >= 6, p.polls() - n0);
  }

  // ============================================================ 5. a take with no notes
  {
    const p = makePage({ "GET /api/live/poll": { json: FIX.no_notes.poll }, "GET /api/take/current": { json: FIX.no_notes_current } });
    p.start();
    await p.advance(300);
    common("no notes", p);
    check("no notes: plain words", p.text("status") === ZH.no_notes, p.text("status"));
    check("no notes: 再放一遍 off, placeholder shown", p.$("again").disabled && !p.$("roll-empty").hidden);
  }

  // ============================================================ 6. language remembered; storage that throws
  {
    const p = makePage({ "GET /api/live/poll": { json: FIX.none.poll } }, { storage: { "duet.lang": "en" } });
    p.start();
    await p.advance(100);
    common("remembered english", p);
    check("remembered english: starts in English", p.text("rec-label") === "Record" && p.text("status") === "Press the button, then sing or play a tune." &&
          p.text("t-key") === "Key of the song", p.text("status"));
    const q = makePage({ "GET /api/live/poll": { json: FIX.none.poll } }, { storageThrows: true });
    q.start();
    await q.advance(100);
    q.click("lang-en");
    common("storage throws", q);
    check("storage throws: still works, Chinese first, English on click", q.text("rec-label") === "Record");
  }

  // ============================================================ 7. the server does not answer
  {
    const p = makePage({ "GET /api/live/poll": { network: true } });
    p.start();
    await p.advance(100);
    common("server down", p);
    check("server down: says so in plain words", p.text("status") === "这台电脑上的 Duet 程序没有响应。", p.text("status"));
    await p.advance(5000);
    check("server down: keeps trying", p.polls() >= 3);
  }

  console.log(`${passes} passed, ${failures} failed`);
  process.exit(failures ? 1 : 0);
}

main();
