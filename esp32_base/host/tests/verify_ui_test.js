/* Node tests for web/verify.html + web/verify/v_ui.js (the /verify test bench).
 * Run: node host/tests/verify_ui_test.js   (prints OK, exit 0; non-zero on failure). No packages.
 *   DUMP_TEXT=1 node host/tests/verify_ui_test.js   also prints the page's visible Chinese text before connecting.
 * The page runs against a DOM tree parsed from the REAL verify.html (verify_dom_test.js), S's real recorded answers
 * (verify_fixtures_test.js) served by a fake server with a long poll, fake timers, a recording fake audio engine,
 * and in one test the REAL /product p_audio.js over a fake AudioContext.
 * What it cannot see: layout, wrapping, real focus and user-activation rules, real audio, real network timing.
 */
"use strict";
var path = require("path");
var assert = require("assert");
var H = require("./verify_dom_test.js");
var FIX = require("./verify_fixtures_test.js");
var vc = require(path.join(H.WEB, "verify", "v_core.js"));
var text = require(path.join(H.WEB, "verify", "v_text.js"));
var uiMod = require(path.join(H.WEB, "verify", "v_ui.js"));
var pcore = require(path.join(H.WEB, "product", "p_core.js"));
var audioMod = require(path.join(H.WEB, "product", "p_audio.js"));

var tests = [];
function test(name, fn) { tests.push({ name: name, fn: fn }); }
var copy = H.copy;
var SONGS = { frost_dreamers: FIX.song_frost_dreamers, makemi_scarborough_fair: FIX.song_makemi_scarborough_fair, pop909_501: FIX.r2_song_pop909_501 };

function fakeWin() {
  var w = { devicePixelRatio: 2, innerWidth: 1920, innerHeight: 1080, AbortController: H.FakeAbortController, listeners: {} };
  w.addEventListener = function (t, f) { (w.listeners[t] = w.listeners[t] || []).push(f); };
  w.fire = function (t, ev) { (w.listeners[t] || []).forEach(function (f) { f(ev || {}); }); };
  return w;
}
function boot(opts) {
  opts = opts || {};
  var doc = H.makeDom();
  var T = opts.T || H.fakeTime();
  var srv = opts.srv || H.fakeServer(T, opts.state || FIX.state_none, { songs: SONGS });
  var A = opts.audio === null ? null : (opts.audio || H.fakeAudio());
  var storage = opts.storage || H.fakeStorage();
  var win = fakeWin();
  var hist = [];
  var ui = uiMod.make({
    document: doc, window: win, vcore: vc, text: text, pcore: pcore, audio: A, api: srv.api,
    now: function () { return T.now; }, setTimeout: T.setTimeout, clearTimeout: T.clear, setInterval: T.setInterval, clearInterval: T.clear,
    location: { search: opts.lang === "en" ? "?lang=en" : "", pathname: "/verify" },
    history: { replaceState: function (a, b, u) { hist.push(u); } },
    navigator: opts.nav || { userAgent: "node" }, storage: storage, BroadcastChannel: opts.BC || null,
    Blob: opts.Blob, ClipboardItem: opts.ClipboardItem
  });
  ui.init();
  var E = { ui: ui, doc: doc, $: doc.$, srv: srv, T: T, A: A, win: win, storage: storage, hist: hist };
  E.text = function (id) { var e = doc.$(id); return e ? e.textContent : null; };
  E.go = function (ms) { return H.advance(T, ms || 500); };
  E.pagePosts = function () { return srv.posts.filter(function (p) { return p[0] !== "/api/verify/clientlog"; }); };
  return E.go(600).then(function () { return E; });
}
function visible(E) { return E.doc.visibleText().join("\n"); }
function noJunk(E, label) {
  var t = visible(E);
  ["undefined", "NaN", "[object Object]", "null"].forEach(function (bad) { assert.ok(t.indexOf(bad) < 0, label + ": rendered text has " + bad + "\n" + t.split("\n").filter(function (l) { return l.indexOf(bad) >= 0; }).join("\n")); });
}
function kids(id, E) { return E.$(id).children.filter(function (c) { return c.tagName !== "#TEXT"; }); }
function curIndex(id, E) { var k = kids(id, E); for (var i = 0; i < k.length; i++) if (k[i].classList.contains("cur")) return i; return -1; }
function checkedId(id, E) { var b = kids(id, E).filter(function (x) { return x.getAttribute("aria-checked") === "true"; }); return b.length === 1 ? b[0].getAttribute("data-id") : "n=" + b.length; }
function btn(id, E, dataId) { return kids(id, E).filter(function (x) { return x.getAttribute("data-id") === dataId; })[0]; }
function withSpk(st, gain) {
  st = copy(st);
  st.board.cap = ["btn", "oled", "rgb", "spk"];
  st.board.spk = { level_ms: 180, played: 4000, underruns: 0, muted: false, gain: undefined, open: true };
  delete st.board.spk.gain;
  st.board.spk_gain = gain || 0;
  st.outputs_available = ["board", "mac"];
  return st;
}
function recordedState() {
  var st = copy(FIX.state_end);
  st.sources.push({ id: "recorded", title: "recorded take", kind: "recorded" });
  st.source = "recorded";
  st.recorded = { exists: true, stamp: "20261128_201500", key: "C major", bpm: 96, chords: ["C", "G"], note: null, busy: false };
  st.recipe = { timebase: "orig", vocal: "orig", accompaniment: "piano_cello", rain: false };
  st.steps.m3 = []; st.steps.m3_index = -1;
  st.steps.m3_note_zh = "模块 3 只对包里的歌有用"; st.steps.m3_note_en = "Module 3 works on bundle songs only";
  st.steps.m2 = [{ id: "none", label_zh: "只有人声 / 旋律", label_en: "voice or melody alone", aligned: true },
                 { id: "piano_cello", label_zh: "钢琴 + 大提琴", label_en: "piano and cello", aligned: true }];
  st.steps.m2_index = 1;
  return st;
}
var RECORDED_SONG = { id: "recorded", title: "recorded take", kind: "recorded", timebases: [{ id: "orig", label_zh: "原速原调", label_en: "Original tempo and key",
  tempo_ratio: 1, duration_s: 20, vocals: [{ id: "orig", kind: "synth", label_zh: "录下的旋律（合成器）", label_en: "Recorded melody (synth)", url: "/verify/audio/recorded/20261128_201500/melody.flac" }],
  accompaniments: [{ id: "piano_cello", kind: "rendered", aligned: true, label_zh: "钢琴 + 大提琴", label_en: "Piano and cello", url: "/verify/audio/recorded/20261128_201500/acc.flac" }], layers: [] }] };

// ---------------------------------------------------------------- opening
test("opens silent and unconnected: no POST but the self-check, no audio, first poll without since", function () {
  return boot().then(function (E) {
    return E.go(10000).then(function () {
      assert.deepStrictEqual(E.ui.missing, [], "every id exists");
      assert.deepStrictEqual(E.pagePosts().map(function (p) { return p[0]; }), [], "nothing posted");
      assert.strictEqual(E.srv.posted("/api/verify/clientlog").length, 1, "one self-check line");
      assert.ok(/^selfcheck verify /.test(E.srv.posted("/api/verify/clientlog")[0][1].line));
      assert.deepStrictEqual(E.A.calls.filter(function (c) { return c[0] !== "load" && c[0] !== "setRecipe"; }), [], "no ensure / play");
      var polls = E.srv.gets.filter(function (g) { return g.indexOf("/api/verify/state") === 0; });
      assert.strictEqual(polls[0], "/api/verify/state");
      assert.strictEqual(polls[1], "/api/verify/state?since=" + FIX.state_none.rev + "&wait=20");
      assert.ok(polls.length <= 3, "a long poll, not a busy one: " + polls.length);
      assert.strictEqual(E.text("conn-line"), "没连接。页面打开时不会自己去连。");
      assert.strictEqual(E.text("mac-note"), text.t("mac_off"));
      assert.ok(E.text("vol-note").indexOf("没连板子") >= 0);
      assert.ok(E.$("vol").disabled);
      assert.strictEqual(E.$("vol").valueWrites, 0);
      noJunk(E, "state_none");
    });
  });
});

test("every recorded server state renders in both languages with no undefined / NaN / [object Object]", function () {
  var names = Object.keys(FIX).filter(function (k) { return k.indexOf("state_") === 0 || k.indexOf("r2_state_") === 0; });
  var CJK = /[㐀-鿿　-〿＀-￯]/;
  return names.reduce(function (p, n) {
    return p.then(function () { return boot({ state: FIX[n] }); }).then(function (E) { noJunk(E, n); })
      .then(function () { return boot({ state: FIX[n], lang: "en" }); }).then(function (E) {
        noJunk(E, n + " en");
        // song titles are data (the library song's English title is its Chinese name)
        var data = [];
        (FIX[n].sources || []).forEach(function (x) { [x.title_en, x.title, x.artist].forEach(function (v) { if (v) data.push(v); }); });
        var lines = E.doc.visibleText().map(function (l) { data.forEach(function (d) { l = l.split(d).join(""); }); return l; })
          .filter(function (l) { return CJK.test(l) && l !== "中文"; });
        assert.deepStrictEqual(lines, [], n + ": Chinese in the English page");
      });
  }, Promise.resolve()).then(function () {
    return boot({ state: recordedState(), srv: null }).then(function (E) { noJunk(E, "recorded"); });
  }).then(function () {
    return boot({ state: {} }).then(function (E) { noJunk(E, "{}"); });
  }).then(function () {
    return boot({ state: { rev: 1 } }).then(function (E) { noJunk(E, "{rev:1}"); });
  });
});

test("Dreamers: Module 2 and 3 rows from the server, current steps framed, the three timebases (orig, night, cover_b)", function () {
  return boot().then(function (E) {
    var st = FIX.state_none;
    assert.strictEqual(kids("m2-steps", E).length, st.steps.m2.length);
    assert.strictEqual(curIndex("m2-steps", E), st.steps.m2_index);
    assert.ok(E.text("m2-steps").indexOf("氛围重编") >= 0, "the ambient step says what it is");
    assert.strictEqual(kids("m3-steps", E).length, st.steps.m3.length);
    assert.strictEqual(curIndex("m3-steps", E), st.steps.m3_index);
    assert.strictEqual(E.$("m3-tb-wrap").hidden, false);
    assert.deepStrictEqual(kids("m3-tb-sw", E).map(function (b) { return b.getAttribute("data-id"); }), ["orig", "night", "cover_b"]);
    assert.strictEqual(checkedId("m3-tb-sw", E), "orig");
    assert.ok(E.$("card-m1").classList.contains("active") && !E.$("m1-here").hidden, "module 1 is the active card");
    assert.ok(E.text("recipe-line").indexOf("原唱") >= 0 && E.text("recipe-line").indexOf("深夜真钢琴") >= 0, E.text("recipe-line"));
    assert.deepStrictEqual(kids("src-sw", E).map(function (b) { return b.textContent; }), ["Dreamers", "Scarborough Fair"]);
    assert.ok(E.text("engine-line").indexOf(FIX.state_none.audio.engine === "ready" ? "声音引擎装好了" : "还没装好") === 0, E.text("engine-line"));
    assert.ok(E.text("src-note").indexOf("我刚录的旋律") >= 0, "says the recorded melody appears after a take");
  });
});

test("the audio engine 'not available yet' state is said in plain words, with the server's note", function () {
  var st = copy(FIX.state_none); st.audio = { engine: "not_available", note: "verify_audio: ModuleNotFoundError" };
  return boot({ state: st }).then(function (E) {
    assert.ok(E.text("engine-line").indexOf("声音引擎(audio engine，把歌送到板子喇叭的那部分)还没装好") === 0, E.text("engine-line"));
    assert.ok(E.text("engine-line").indexOf("服务器说：verify_audio: ModuleNotFoundError") > 0);
  });
});

test("Scarborough Fair: no original backing said plainly; two timebases", function () {
  return boot({ state: FIX.state_end }).then(function (E) {
    assert.strictEqual(FIX.state_end.source, "makemi_scarborough_fair");
    assert.ok(E.text("src-note").indexOf("没有原曲伴奏") >= 0, E.text("src-note"));
    assert.deepStrictEqual(kids("m3-tb-sw", E).map(function (b) { return b.getAttribute("data-id"); }), ["orig", "night"]);
    assert.strictEqual(checkedId("m3-tb-sw", E), "night");
    assert.ok(E.$("m2-ask").textContent.indexOf("斯卡布罗集市") >= 0);
  });
});

test("the recorded melody: its own source button, Module 3 says it does nothing, Module 2 works", function () {
  var T = H.fakeTime();
  var songs = copy(SONGS); songs.recorded = RECORDED_SONG;
  var srv = H.fakeServer(T, recordedState(), { songs: songs });
  return boot({ T: T, srv: srv }).then(function (E) {
    assert.strictEqual(btn("src-sw", E, "recorded").textContent, "我刚录的旋律（20261128_201500）");
    assert.strictEqual(checkedId("src-sw", E), "recorded");
    assert.strictEqual(E.$("m3-na").hidden, false);
    assert.ok(E.text("m3-na").indexOf("不起作用") >= 0);
    assert.strictEqual(kids("m3-steps", E).length, 0);
    assert.strictEqual(E.$("m3-tb-wrap").hidden, true);
    assert.ok(E.text("m2-steps-note").indexOf("对「我刚录的旋律」也有效") >= 0);
    assert.ok(E.text("src-note").indexOf("合成器") >= 0, "the synth melody is not called a voice");
    assert.ok(E.text("recipe-line").indexOf("合成器代唱") >= 0, E.text("recipe-line"));
  });
});

test("the real recorded melody from S + A (simulator take): source, steps, and Mac playback of its own files", function () {
  var T = H.fakeTime();
  var songs = copy(SONGS); songs.recorded = FIX.song_recorded;
  var st = copy(FIX.state_recorded); st.playing = true;
  var srv = H.fakeServer(T, st, { songs: songs });
  return boot({ T: T, srv: srv }).then(function (E) {
    assert.strictEqual(checkedId("src-sw", E), "recorded");
    assert.strictEqual(btn("src-sw", E, "recorded").textContent, "我刚录的旋律（" + FIX.state_recorded.recorded.stamp + "）");
    assert.strictEqual(E.$("m3-na").hidden, false);
    assert.deepStrictEqual(kids("m2-steps", E).map(function (x) { return x.getAttribute("data-id"); }), ["none#0", "piano_cello#1"]);
    assert.ok(E.text("recipe-line").indexOf("合成旋律") === 0, E.text("recipe-line"));
    E.$("mac-arm").click();
    return E.go(500).then(function () {
      var ld = E.A.named("load")[0];
      assert.strictEqual(ld[1], "orig");
      assert.ok(E.srv.gets.indexOf("/api/verify/song?id=recorded") >= 0);
      assert.strictEqual(E.A.named("play").length, 1);
      noJunk(E, "state_recorded");
    });
  });
});

test("a second recorded take is a new song: the Mac engine loads its files, not the first take's", function () {
  var T = H.fakeTime();
  var songs = copy(SONGS); songs.recorded = FIX.song_recorded;
  var st = copy(FIX.state_recorded); st.playing = true;
  var srv = H.fakeServer(T, st, { songs: songs });
  return boot({ T: T, srv: srv }).then(function (E) {
    E.$("mac-arm").click();
    return E.go(500).then(function () {
      assert.strictEqual(E.A.named("load").length, 1);
      var second = copy(FIX.song_recorded);
      second.timebases[0].vocals[0].url = second.timebases[0].vocals[0].url.replace(FIX.state_recorded.recorded.stamp, "20261128_203000");
      srv.songs.recorded = second;
      srv.set(function (s) { s.recorded.stamp = "20261128_203000"; s.position_s = 0; });
      return E.go(600);
    }).then(function () {
      var ld = E.A.named("load");
      assert.strictEqual(ld.length, 2, "a second load for the new take");
      assert.strictEqual(srv.gets.filter(function (g) { return g === "/api/verify/song?id=recorded"; }).length, 2);
    });
  });
});

test("the cat trials: the server's answer is shown, and the page says it makes no sound for them", function () {
  var st = copy(FIX.state_cat);
  st.cat.trial = { what: "note", ok: true, count: 3, note_index: 2, bloom_ready: false, threshold: 12 };
  return boot({ state: st }).then(function (E) {
    assert.strictEqual(E.text("cat-trial"), "收集一个音：记下了，今天 3 / 12 个。");
    assert.ok(E.$("card-cat").textContent.indexOf("这一页不出声") >= 0);
    E.srv.set(function (s) { s.cat.trial = { what: "slow_start", ok: true, mode: "start", demo: true }; });
    return E.go(300).then(function () {
      assert.strictEqual(E.text("cat-trial"), "慢慢起步：服务器现在的模式是 start（演示速度）。");
    });
  });
});

test("the board's own read-back is shown next to what the server sent (screen lines, no screen hardware, light)", function () {
  return boot({ state: FIX.state_recorded }).then(function (E) {
    var t = E.text("cat-readback");
    assert.ok(t.indexOf("板子自己报告它屏幕上的字：M1 ready | press once: record") === 0, t);
    assert.ok(t.indexOf("和服务器发的不一样") > 0, "the lagging read-back is called out");
    assert.ok(t.indexOf("没找到屏幕硬件") > 0, "the simulator has no OLED: said plainly");
    assert.ok(t.indexOf("红 6 绿 3 蓝 1") > 0, t);
  });
});

// ---------------------------------------------------------------- the two-way mirror
test("a press on the board shows on the page as soon as the poll returns, without any click", function () {
  return boot({ state: FIX.state_sim }).then(function (E) {
    E.srv.set(function (s) {
      s.module = 3; s.steps.m3_index = 2; s.recipe.vocal = "voice_b";
      s.board.last_gesture = { gesture: "triple", cause: "board", immediate: false, acted: false, simulated: false, t_ms: 1234, at: "20:01:02" };
      s.log.unshift({ t: "20:01:02", rev: s.rev + 1, what_zh: "板子按钮：按三下", what_en: "board button: triple press", cause: "board" });
    });
    return H.flush().then(function () {
      assert.ok(E.$("card-m3").classList.contains("active"), "module 3 lit");
      assert.ok(!E.$("card-m2").classList.contains("active"));
      assert.strictEqual(curIndex("m3-steps", E), 2);
      assert.ok(E.text("conn-gesture").indexOf("按三下") >= 0 && E.text("conn-gesture").indexOf("板子上按的") >= 0, E.text("conn-gesture"));
      var first = kids("log-list", E)[0];
      assert.ok(first.textContent.indexOf("板子按钮：按三下") >= 0 && first.textContent.indexOf("板子") >= 0);
      assert.ok(first.children[1].classList.contains("cause-board"));
      assert.deepStrictEqual(E.pagePosts(), [], "the page sent nothing");
    });
  });
});

test("a page click posts the gesture, shows pending (and changes nothing) until the server's next state confirms it", function () {
  return boot({ state: FIX.state_sim }).then(function (E) {
    assert.ok(!E.$("card-m3").classList.contains("active"));
    E.$("g-triple").click();
    return H.flush().then(function () {
      var g = E.srv.posted("/api/verify/gesture");
      assert.strictEqual(g.length, 1);
      assert.deepStrictEqual(g[0][1], { gesture: "triple", simulated: true });
      assert.strictEqual(E.text("g-triple-st"), "等服务器确认…");
      assert.ok(E.$("g-triple").classList.contains("pending"));
      assert.strictEqual(E.$("g-triple").getAttribute("aria-busy"), "true");
      assert.ok(!E.$("card-m3").classList.contains("active"), "no optimistic change");
      E.$("g-triple").click();                              // a key repeat 0 ms later: ignored
      return H.flush();
    }).then(function () {
      assert.strictEqual(E.srv.posted("/api/verify/gesture").length, 1, "repeat within 300 ms ignored");
      E.srv.set(function (s) { s.module = 3; });
      return H.flush();
    }).then(function () {
      assert.strictEqual(E.text("g-triple-st"), "");
      assert.ok(!E.$("g-triple").classList.contains("pending"));
      assert.ok(E.$("card-m3").classList.contains("active"));
    });
  });
});

test("intents post the contract bodies and wait for the matching content (source, output, play, seek, timebase, M1, cat)", function () {
  var st = withSpk(FIX.state_sim, 0);
  st.m1 = copy(FIX.state_after_take.m1); st.m1.state = "idle"; st.m1.can_send = true;
  return boot({ state: st }).then(function (E) {
    btn("src-sw", E, "makemi_scarborough_fair").click();
    return E.go(400).then(function () {
      var p = E.srv.posted("/api/verify/intent");
      assert.deepStrictEqual(p[0][1], { source: "makemi_scarborough_fair" });
      assert.ok(btn("src-sw", E, "makemi_scarborough_fair").classList.contains("pending"));
      assert.strictEqual(checkedId("src-sw", E), "frost_dreamers", "still the server's choice");
      E.srv.set(function (s) { s.log.unshift({ t: "x", rev: s.rev + 1, what_zh: "别的事", what_en: "other", cause: "server" }); });
      return E.go(400);
    }).then(function () {
      assert.strictEqual(E.text("src-st"), "等服务器确认…", "a newer rev about something else does not confirm it");
      E.srv.set(function (s) { s.source = "makemi_scarborough_fair"; });
      return E.go(400);
    }).then(function () {
      assert.strictEqual(E.text("src-st"), "");
      assert.strictEqual(checkedId("src-sw", E), "makemi_scarborough_fair");
      btn("out-sw", E, "board").click(); E.$("play").click();
      return E.go(400);
    }).then(function () {
      var p = E.srv.posted("/api/verify/intent").map(function (x) { return x[1]; });
      assert.deepStrictEqual(p.slice(1, 3), [{ output: "board" }, { play: !FIX.state_sim.playing }]);
      E.$("pos-bar").fire("click", { clientX: 200 });   // half of a 400 px bar
      return E.go(400);
    }).then(function () {
      var p = E.srv.posted("/api/verify/intent").map(function (x) { return x[1]; });
      assert.ok(typeof p[3].seek_s === "number" && p[3].seek_s > 0, JSON.stringify(p[3]));
      btn("m3-tb-sw", E, "night").click();
      return E.go(400);
    }).then(function () {
      var p = E.srv.posted("/api/verify/intent").map(function (x) { return x[1]; });
      var night = FIX.song_makemi_scarborough_fair.timebases.filter(function (x) { return x.id === "night"; })[0];
      var hasNd = night.accompaniments.some(function (a) { return a.id === "nodrums"; });
      // a full recipe that exists in the night version: the current backing kept if it has it, else its first
      assert.deepStrictEqual(p[4], { recipe: { timebase: "night", vocal: "orig", accompaniment: hasNd ? "nodrums" : night.accompaniments[0].id, rain: false } });
      E.$("m1-tr").value = "-3"; E.$("m1-tr").fire("input"); E.$("m1-te").value = "75"; E.$("m1-te").fire("input");
      assert.strictEqual(E.text("m1-tr-num"), "-3 半音");
      E.$("m1-replay").click(); E.$("m1-send").click(); E.$("cat-note").click();
      return E.go(400);
    }).then(function () {
      var p = E.srv.posted("/api/verify/intent").map(function (x) { return x[1]; });
      assert.deepStrictEqual(p.slice(5), [{ m1: { transpose: -3, tempo: 75, replay: true } }, { send_to_m2: true }, { cat: { note: true } }]);
      return E.go(400).then(function () {
        E.$("cat-slow").click();
        return E.go(400);
      });
    }).then(function () {
      var p = E.srv.posted("/api/verify/intent").map(function (x) { return x[1]; });
      assert.deepStrictEqual(p[p.length - 1], { cat: { slow_start: true } });
      E.$("conn-sim").click();
      return E.go(400);
    }).then(function () {
      assert.deepStrictEqual(E.srv.posted("/api/verify/connect")[0][1], { target: "sim-live" });
    });
  });
});

test("no answer: 'not confirmed'; a refused intent shows the server's reason", function () {
  return boot({ state: FIX.state_sim }).then(function (E) {
    E.$("g-long").click();
    return E.go(7000).then(function () {
      assert.strictEqual(E.text("g-long-st"), "服务器没确认，可能没生效。");
      E.srv.postFail["/api/verify/intent"] = "output 'board' is not available: this firmware has no speaker stream";
      btn("out-sw", E, "mac").click();
      return E.go(300);
    }).then(function () {
      assert.ok(E.text("out-st").indexOf("服务器没接受：output 'board' is not available") === 0, E.text("out-st"));
      E.srv.down = true;
      E.$("g-double").click();
      return E.go(300);
    }).then(function () {
      assert.ok(E.text("g-double-st").indexOf("没发出去：") === 0, "a network failure is 'not sent': " + E.text("g-double-st"));
      E.srv.down = false;
      assert.ok(btn("out-sw", E, "board").disabled, "board output disabled: not available");
      assert.ok(E.text("out-note").indexOf("用不了") >= 0 && E.text("out-note").indexOf("no 'spk'") >= 0, E.text("out-note"));
    });
  });
});

// ---------------------------------------------------------------- the poll's edge cases
test("the server restarting (rev going backwards) and a dropped poll: back off, 连不上面板服务, then the new state", function () {
  return boot({ state: FIX.state_end }).then(function (E) {
    assert.ok(E.text("srv-line").indexOf("同步着") >= 0, E.text("srv-line"));
    E.srv.down = true;
    E.srv.restart(FIX.state_none);                    // the open poll fails like a killed process
    return E.go(500).then(function () {
      assert.ok(E.text("srv-line").indexOf("连不上面板服务") === 0, E.text("srv-line"));
      assert.strictEqual(E.text("conn-line"), "连着模拟器(simulator)：Mac 上一个假装成板子的程序，不是真板子。", "the last state stays on screen");
      var n0 = E.srv.gets.length;
      return E.go(10000, 500).then(function () {
        var n = E.srv.gets.length - n0;
        assert.ok(n >= 2 && n <= 5, "backs off (1, 2, 4 s ...): " + n + " requests in 10 s");
        E.srv.down = false;
        return E.go(16000, 500);
      });
    }).then(function () {
      assert.strictEqual(E.text("srv-line"), "面板服务重启过：页面已经换成它现在的状态。");
      assert.strictEqual(E.text("conn-line"), "没连接。页面打开时不会自己去连。");
      assert.strictEqual(checkedId("src-sw", E), "frost_dreamers");
    });
  });
});

test("rev going backwards inside a normal answer is also shown as a restart", function () {
  return boot({ state: FIX.state_end }).then(function (E) {
    var w = E.srv.waiting.slice(); E.srv.waiting = [];
    E.srv.state = copy(FIX.state_none);
    w.forEach(function (x) { E.T.clear(x.timer); x.res(copy(E.srv.state)); });
    return E.go(300).then(function () {
      assert.strictEqual(E.text("srv-line"), "面板服务重启过：页面已经换成它现在的状态。");
      E.srv.set(function (s) { s.module = 2; });
      return E.go(300);
    }).then(function () {
      assert.ok(E.text("srv-line").indexOf("同步着") >= 0, "the note goes away at the next real change");
    });
  });
});

test("pagehide aborts the long poll and sends unsaved notes with keepalive; pageshow from the cache starts again", function () {
  return boot().then(function (E) {
    assert.strictEqual(E.srv.waiting.length, 1, "one long poll open");
    var ta = E.$("fl-cat-text");
    ta.focus(); ta.value = "屏幕在闪"; ta.fire("input");
    E.win.fire("pagehide", {});
    return E.go(200).then(function () {
      assert.strictEqual(E.srv.waiting.length, 0, "the poll was aborted");
      var n = E.srv.posted("/api/verify/notes");
      assert.strictEqual(n.length, 1);
      assert.strictEqual(n[0][2].keepalive, true);
      assert.strictEqual(n[0][1].text, "屏幕在闪");
      var g = E.srv.gets.length;
      return E.go(30000, 1000).then(function () {
        assert.strictEqual(E.srv.gets.filter(function (x) { return x.indexOf("/api/verify/state") === 0; }).length,
          E.srv.gets.slice(0, g).filter(function (x) { return x.indexOf("/api/verify/state") === 0; }).length, "no poll while hidden in the cache");
        E.win.fire("pageshow", { persisted: true });
        return E.go(300);
      });
    }).then(function () {
      assert.strictEqual(E.srv.lastPoll().indexOf("/api/verify/state?since="), 0);
      assert.strictEqual(E.srv.waiting.length, 1);
    });
  });
});

test("two tabs: each polls on its own; only the last one allowed to sound plays on the Mac", function () {
  var BC = H.makeBroadcast();
  var st = copy(FIX.state_none); st.playing = true;
  var T = H.fakeTime();
  var srv = H.fakeServer(T, st, { songs: SONGS });
  var A1 = H.fakeAudio(), A2 = H.fakeAudio();
  return boot({ T: T, srv: srv, audio: A1, BC: BC }).then(function (E1) {
    return boot({ T: T, srv: srv, audio: A2, BC: BC }).then(function (E2) {
      E1.$("mac-arm").click();
      return E1.go(500).then(function () {
        assert.strictEqual(A1.named("play").length, 1);
        E2.$("mac-arm").click();
        return E2.go(500);
      }).then(function () {
        assert.strictEqual(A2.named("play").length, 1);
        assert.strictEqual(A1.named("pause").length, 1, "the first tab stopped");
        assert.strictEqual(E1.text("mac-note"), "另一个标签页接手了 Mac 出声，这一页停了。");
        assert.strictEqual(E1.$("mac-arm").getAttribute("aria-pressed"), "false");
        assert.strictEqual(srv.waiting.length, 2, "both tabs keep their own long poll");
      });
    });
  });
});

// ---------------------------------------------------------------- flaw notes
test("notes survive redraws: a field being typed in is never rewritten; checks post the whole card with labels", function () {
  return boot({ state: FIX.state_sim }).then(function (E) {
    var ta = E.$("fl-m1-text");
    ta.focus(); ta.value = "按钮有时候不灵"; ta.fire("input");
    var writes = ta.valueWrites;
    E.srv.set(function (s) { s.module = 1; s.m1.state = "recording"; });
    E.srv.set(function (s) { s.m1.notes = ["C4", "D4"]; });
    return E.go(300).then(function () {
      assert.strictEqual(ta.value, "按钮有时候不灵");
      assert.strictEqual(ta.valueWrites, writes, "the page did not write the field");
      assert.strictEqual(E.text("fl-m1-st"), "还没保存…");
      return E.go(1000);
    }).then(function () {
      var p = E.srv.posted("/api/verify/notes");
      assert.strictEqual(p.length, 1);
      assert.deepStrictEqual(p[0][1], { card: "m1", text: "按钮有时候不灵" });
      assert.strictEqual(E.text("fl-m1-st"), "已保存");
      E.$("fl-m1-btn").click();
      return E.go(400);
    }).then(function () {
      var p = E.srv.posted("/api/verify/notes");
      assert.deepStrictEqual(p[1][1], { card: "m1", checks: { btn: true }, labels: { btn: "按一下每次都认得（按钮可靠）" } });
      E.$("fl-m1-btn").click();
      E.$("fl-m2-sf-no").click();
      return E.go(400);
    }).then(function () {
      var p = E.srv.posted("/api/verify/notes");
      var m1 = p.filter(function (x) { return x[1].card === "m1"; }).pop()[1], m2 = p.filter(function (x) { return x[1].card === "m2"; }).pop()[1];
      assert.strictEqual(m1.checks.btn, false, "an untick is sent as false");
      assert.strictEqual(m2.checks.sf_major, "no");
      assert.strictEqual(m2.labels.sf_major, "斯卡布罗集市偏明亮的伴奏可以接受");
      E.$("lang-en").click();
      return E.go(200);
    }).then(function () {
      assert.strictEqual(ta.value, "按钮有时候不灵", "a language switch does not touch the note");
      assert.ok(E.$("fl-m1-btn").checked === false && E.$("fl-m2-sf-no").checked === true);
    });
  });
});

test("a failed save says 没存上 and keeps a copy; a reload restores it and saves it; IME composition is not saved half-way", function () {
  var storage = H.fakeStorage();
  return boot({ storage: storage }).then(function (E) {
    E.srv.notesFail = true;
    var ta = E.$("fl-m3-text");
    ta.focus();
    ta.fire("compositionstart"); ta.value = "sheng"; ta.fire("input", { isComposing: true });
    return E.go(1500).then(function () {
      assert.strictEqual(E.srv.posted("/api/verify/notes").length, 0, "nothing saved while composing");
      ta.value = "声线A发闷"; ta.fire("compositionend");
      return E.go(1000);
    }).then(function () {
      assert.ok(E.text("fl-m3-st").indexOf("没存上") === 0, E.text("fl-m3-st"));
      var d = JSON.parse(storage.getItem(vc.makeNotes({ save: function () {}, setTimeout: setTimeout, clearTimeout: clearTimeout }).DRAFT_KEY));
      assert.strictEqual(d.m3.text, "声线A发闷");
      E.ui.stopPoll();
      // reload: a new page over the same browser storage; the server has nothing for m3
      return boot({ storage: storage });
    }).then(function (E2) {
      assert.strictEqual(E2.$("fl-m3-text").value, "声线A发闷");
      return E2.go(800).then(function () {
        var p = E2.srv.posted("/api/verify/notes");
        assert.strictEqual(p.length, 1);
        assert.strictEqual(p[0][1].text, "声线A发闷");
        assert.strictEqual(E2.text("fl-m3-st"), "已保存");
        assert.strictEqual(storage.getItem("duet_verify_notes_v1"), null);
      });
    });
  });
});

test("saved notes come back from the server on load, into fields nobody is typing in", function () {
  var T = H.fakeTime();
  var srv = H.fakeServer(T, FIX.state_none, { songs: SONGS });
  srv.notes = { version: 1, cards: { m2: { checks: { click: true, sf_major: "yes", level: false }, labels: {}, text: "换伴奏有咔哒" } } };
  return boot({ T: T, srv: srv }).then(function (E) {
    assert.strictEqual(E.$("fl-m2-text").value, "换伴奏有咔哒");
    assert.strictEqual(E.$("fl-m2-click").checked, true);
    assert.strictEqual(E.$("fl-m2-level").checked, false);
    assert.strictEqual(E.$("fl-m2-sf-yes").checked, true);
    assert.deepStrictEqual(E.pagePosts(), [], "loading saves nothing");
  });
});

// ---------------------------------------------------------------- volume
test("board speaker volume starts at 0, says so, and never moves by itself (polls, a reconnect, a restart, a language switch)", function () {
  return boot({ state: withSpk(FIX.state_sim, 0) }).then(function (E) {
    var vol = E.$("vol");
    assert.strictEqual(vol.disabled, false);
    assert.strictEqual(vol.value, "0");
    assert.ok(E.text("vol-note").indexOf("板子喇叭现在是静音，往右拖才会出声。") === 0, E.text("vol-note"));
    assert.ok(E.text("spk-line").indexOf("缓冲 180 毫秒") >= 0, E.text("spk-line"));
    E.srv.set(function (s) { s.board.spk_gain = 35; });
    return E.go(400).then(function () {
      assert.strictEqual(vol.valueWrites, 0, "a poll never writes the thumb");
      assert.strictEqual(vol.value, "0");
      assert.ok(E.text("vol-note").indexOf("滑块停在 0，板子现在是 35") >= 0, E.text("vol-note"));
      // the owner drags to 40
      vol.value = "40"; vol.fire("input");
      assert.strictEqual(E.text("vol-num"), "40");
      assert.ok(E.text("vol-note").indexOf("松手后发给板子：40") >= 0);
      vol.fire("change");
      return E.go(400);
    }).then(function () {
      var p = E.srv.posted("/api/verify/intent");
      assert.deepStrictEqual(p.map(function (x) { return x[1]; }), [{ spk_gain: 40 }]);
      assert.strictEqual(E.text("vol-st"), "等服务器确认…");
      E.srv.set(function (s) { s.board.spk_gain = 40; });
      return E.go(400);
    }).then(function () {
      assert.strictEqual(E.text("vol-st"), "");
      assert.strictEqual(E.text("vol-note"), "板子的音量：40");
      // a reconnect: the server is back at 0
      E.srv.set(function (s) { s.board.spk_gain = 0; s.board.connected = false; });
      E.srv.set(function (s) { s.board.connected = true; });
      return E.go(400);
    }).then(function () {
      assert.strictEqual(vol.valueWrites, 1, "only the owner's own write");
      assert.strictEqual(vol.value, "40");
      assert.ok(E.text("vol-note").indexOf("板子喇叭现在是静音") === 0 && E.text("vol-note").indexOf("滑块停在 40，板子现在是 0") > 0, E.text("vol-note"));
      E.$("lang-en").click();
      E.srv.restart(withSpk(FIX.state_sim, 0));
      return E.go(3000);
    }).then(function () {
      assert.strictEqual(vol.valueWrites, 1);
      assert.strictEqual(E.srv.posted("/api/verify/intent").length, 1, "the page never sent a volume on its own");
    });
  });
});

// ---------------------------------------------------------------- Mac output
test("Mac output: silent until 'let this Mac play sound' in this tab, then follows the server's recipe changes once each", function () {
  var st = copy(FIX.state_none); st.playing = true; st.position_s = 12.5;
  return boot({ state: st }).then(function (E) {
    E.$("fl-m1-btn").click();                             // a click on the page is not permission to sound
    E.$("g-double").click();
    return E.go(500).then(function () {
      assert.deepStrictEqual(E.A.calls.filter(function (c) { return c[0] === "ensure" || c[0] === "play"; }), []);
      assert.strictEqual(E.srv.posted("/api/verify/now").length, 0);
      E.$("mac-arm").click();
      return E.go(500);
    }).then(function () {
      assert.strictEqual(E.A.named("ensure").length, 1, "the context starts inside the click");
      var ld = E.A.named("load");
      assert.strictEqual(ld.length, 1);
      assert.strictEqual(ld[0][1], "orig");
      assert.deepStrictEqual(ld[0][2], { position: 12.5, recipe: { vocal: "orig", acc: "piano_cello", rain: false } });
      assert.deepStrictEqual(E.A.named("seek")[0], ["seek", 12.5]);
      assert.strictEqual(E.A.named("play").length, 1);
      E.srv.set(function (s) { s.recipe.vocal = "voice_a"; });
      E.srv.set(function (s) { s.log.unshift({ t: "x", rev: s.rev + 1, what_zh: "别的", what_en: "other", cause: "server" }); });
      return E.go(2500);
    }).then(function () {
      assert.deepStrictEqual(E.A.named("setRecipe").map(function (c) { return c[1]; }), [{ vocal: "voice_a", acc: "piano_cello", rain: false }], "one crossfade, not one per poll");
      var now = E.srv.posted("/api/verify/now");
      assert.ok(now.length >= 2, "reports its position while playing: " + now.length);
      assert.ok(typeof now[now.length - 1][1].position_s === "number" && now[now.length - 1][1].playing === true);
      E.srv.set(function (s) { s.recipe.timebase = "night"; s.recipe.accompaniment = "piano_cello"; });
      return E.go(400);
    }).then(function () {
      var ld = E.A.named("load");
      assert.strictEqual(ld[ld.length - 1][1], "night");
      assert.strictEqual(ld[ld.length - 1][2].position, undefined, "while playing the engine maps the position itself");
      E.srv.set(function (s) { s.recipe.accompaniment = "none"; });
      return E.go(400);
    }).then(function () {
      assert.deepStrictEqual(E.A.named("setRecipe").pop()[1], { vocal: "voice_a", acc: "none", rain: false });
      assert.ok(E.text("m2-state").indexOf("不加伴奏") >= 0, E.text("m2-state"));
      E.srv.set(function (s) { s.playing = false; });
      return E.go(400);
    }).then(function () {
      assert.strictEqual(E.A.named("pause").length, 1);
      E.srv.set(function (s) { s.playing = true; s.output = "board"; });
      return E.go(1500);
    }).then(function () {
      assert.strictEqual(E.A.named("play").length, 1, "board output: the page plays nothing");
      assert.strictEqual(E.text("mac-note"), text.t("mac_on_board"));
      var n = E.srv.posted("/api/verify/now").length;
      return E.go(3000).then(function () { assert.strictEqual(E.srv.posted("/api/verify/now").length, n, "no position reports in board mode"); });
    });
  });
});

test("Mac output with the REAL /product engine over a fake AudioContext: voice and backing start at the server's position", function () {
  function FakeParam(v) { this.value = v; }
  ["setValueAtTime", "linearRampToValueAtTime", "setTargetAtTime", "cancelScheduledValues"].forEach(function (k) { FakeParam.prototype[k] = function (v) { if (typeof v === "number") this.value = v; }; });
  function Node() { this.out = []; } Node.prototype.connect = function (n) { this.out.push(n); return n; }; Node.prototype.disconnect = function () {};
  function Ctx() {
    Ctx.last = this; this.currentTime = 0; this.state = "suspended"; this.sampleRate = 44100; this.destination = {}; this.sources = [];
  }
  Ctx.prototype.resume = function () { this.state = "running"; return Promise.resolve(); };
  Ctx.prototype.createGain = function () { var n = new Node(); n.gain = new FakeParam(1); return n; };
  Ctx.prototype.createBiquadFilter = function () { var n = new Node(); n.frequency = new FakeParam(350); return n; };
  Ctx.prototype.createDynamicsCompressor = function () { var n = new Node(); ["threshold", "knee", "ratio", "attack", "release"].forEach(function (k) { n[k] = new FakeParam(0); }); return n; };
  Ctx.prototype.createBufferSource = function () { var n = new Node(); var self = this; n.starts = []; n.start = function (w, o) { n.starts.push([w, o]); }; n.stop = function () {}; self.sources.push(n); return n; };
  Ctx.prototype.decodeAudioData = function () { return Promise.resolve({ duration: 80.062, length: 3530734, numberOfChannels: 2, sampleRate: 44100 }); };
  var fetched = [];
  var g = { AudioContext: Ctx, setTimeout: setTimeout, fetch: function (u) { fetched.push(u); return Promise.resolve({ ok: true, status: 200, arrayBuffer: function () { return Promise.resolve(new ArrayBuffer(8)); } }); } };
  var real = audioMod._make(g, {});
  var st = copy(FIX.state_none); st.playing = true; st.position_s = 20;
  return boot({ state: st, audio: real }).then(function (E) {
    assert.strictEqual(Ctx.last, undefined, "no AudioContext before the press");
    E.$("mac-arm").click();
    return E.go(1000).then(function () {
      var ctx = Ctx.last;
      assert.ok(ctx && ctx.state === "running");
      assert.ok(fetched.some(function (u) { return /vocal_orig\.flac$/.test(u); }) && fetched.some(function (u) { return /acc_piano_cello\.flac$/.test(u); }), fetched.join(" "));
      assert.strictEqual(ctx.sources.length, 2, "voice + backing");
      ctx.sources.forEach(function (s) { assert.ok(Math.abs(s.starts[0][1] - 20) < 0.1, "offset " + s.starts[0][1]); });
      assert.ok(real.playing());
      assert.ok(E.text("mac-note").indexOf("这台 Mac 正在放") === 0, E.text("mac-note"));
    });
  });
});

// ---------------------------------------------------------------- copy the flaw list
test("copy: unsaved notes are saved first, the server's text goes to the clipboard, and the text box shows it", function () {
  var wrote = [];
  var nav = { userAgent: "node", clipboard: { writeText: function (s) { wrote.push(s); return Promise.resolve(); } } };
  return boot({ nav: nav }).then(function (E) {
    E.srv.text = function () { return "Duet /verify flaw notes\n[m2] " + (E.srv.notes.cards.m2 ? E.srv.notes.cards.m2.text : "(none)") + "\n"; };
    var origGetText = E.srv.api.getText;
    E.srv.api.getText = function (p) { return origGetText(p).then(function () { return E.srv.text(); }); };
    var ta = E.$("fl-m2-text"); ta.focus(); ta.value = "顺序不对"; ta.fire("input");
    E.$("copy-btn").click();
    return E.go(300).then(function () {
      assert.deepStrictEqual(wrote, ["Duet /verify flaw notes\n[m2] 顺序不对\n"], "the list already has the note just typed");
      assert.strictEqual(E.$("copy-box").hidden, false);
      assert.strictEqual(E.$("copy-box").value, wrote[0]);
      assert.strictEqual(E.text("copy-msg"), "已复制到剪贴板。下面也有一份，可以自己选中再复制。");
    });
  });
});
test("copy without clipboard access (e.g. a LAN address): the selectable box with the text, selected, and plain words", function () {
  return boot({ nav: { userAgent: "node" } }).then(function (E) {
    E.srv.text = "Duet /verify flaw notes\n(no flaws noted yet)\n";
    E.$("copy-btn").click();
    return E.go(300).then(function () {
      assert.strictEqual(E.$("copy-box").hidden, false);
      assert.strictEqual(E.$("copy-box").value, E.srv.text);
      assert.ok(E.$("copy-box").selected, "the text is selected");
      assert.ok(E.text("copy-msg").indexOf("Command+C") > 0, E.text("copy-msg"));
      assert.deepStrictEqual(E.doc.execCommandCalls, ["copy"]);
    });
  });
});
test("copy with ClipboardItem: write() is called inside the click with a pending item", function () {
  var items = [];
  function CI(o) { this.o = o; }
  function FakeBlob(parts) { this.parts = parts; }
  var nav = { userAgent: "node", clipboard: { write: function (list) { items.push(list[0]); return list[0].o["text/plain"].then(function () {}); }, writeText: function () { throw new Error("should not be needed"); } } };
  return boot({ nav: nav, ClipboardItem: CI, Blob: FakeBlob }).then(function (E) {
    E.srv.text = "LIST";
    E.$("copy-btn").click();
    assert.strictEqual(items.length, 1, "write() called synchronously in the click");
    return E.go(300).then(function () {
      return items[0].o["text/plain"].then(function (b) {
        assert.deepStrictEqual(b.parts, ["LIST"]);
        assert.strictEqual(E.text("copy-msg"), "已复制到剪贴板。下面也有一份，可以自己选中再复制。");
      });
    });
  });
});

// ---------------------------------------------------------------- focus, language, disabled reasons
test("redraws keep focus: same buttons reused; a rebuilt row puts focus back on the same choice", function () {
  return boot().then(function (E) {
    var b = btn("m3-tb-sw", E, "night");
    b.focus();
    E.srv.set(function (s) { s.log.unshift({ t: "x", rev: s.rev + 1, what_zh: "别的", what_en: "other", cause: "server" }); });
    return E.go(400).then(function () {
      assert.ok(E.doc.activeElement === b, "the same element, still focused");
      assert.ok(E.$("m3-tb-sw").contains(b));
      E.$("lang-en").click();                         // labels change, the buttons stay
      assert.ok(E.doc.activeElement === b, "still focused after the language switch");
      E.ui.renderAll();
      assert.ok(E.doc.activeElement === b);
      assert.strictEqual(b.textContent, "Night, slower and lower");
      // the step list changes (another song): the row is rebuilt, focus goes to the step with the same id
      var s0 = kids("m2-steps", E)[0]; s0.focus();
      E.srv.set(function (s) { s.steps.m2 = s.steps.m2.slice(0, 2); });
      return E.go(400);
    }).then(function () {
      var a = E.doc.activeElement;
      assert.ok(a && E.$("m2-steps").contains(a) && a.getAttribute("data-id") === "none#0", "focus restored to the same step");
    });
  });
});
test("English page: plain words, the language switch updates the address", function () {
  return boot({ lang: "en", state: FIX.state_sim }).then(function (E) {
    assert.strictEqual(E.text("conn-line"), "Connected to the simulator: a program on the Mac that pretends to be the board. Not the real board.");
    assert.strictEqual(E.doc.documentElement.lang, "en");
    assert.ok(E.$("card-m2").textContent.indexOf("Module 2 · Automatic chords and backing") === 0);
    E.$("lang-zh").click();
    assert.deepStrictEqual(E.hist, ["/verify"]);
    assert.strictEqual(E.doc.documentElement.lang, "zh-CN");
    assert.ok(E.$("card-m2").textContent.indexOf("模块 2 自动配和弦与伴奏") === 0);
  });
});
test("every disabled control says why next to it", function () {
  return boot().then(function (E) {
    assert.ok(E.$("m1-send").disabled && E.text("m1-send-why").length > 0);
    assert.ok(E.$("m1-replay").disabled && E.text("m1-replay-why").length > 0);
    assert.ok(E.$("vol").disabled && E.text("vol-note").length > 0);
  });
});
test("the OLED preview is drawn for the screen's pixel ratio, only when its lines change", function () {
  return boot({ state: FIX.state_cat }).then(function (E) {
    var c = E.$("oled");
    assert.strictEqual(c.width, 768); assert.strictEqual(c.height, 384);
    var texts = (c._calls || []).filter(function (x) { return x[0] === "fillText"; }).map(function (x) { return x[1]; });
    assert.deepStrictEqual(texts.slice(-4), FIX.state_cat.oled);
    var n = c._calls.length;
    E.srv.set(function (s) { s.log.unshift({ t: "x", rev: s.rev + 1, what_zh: "别的", what_en: "other", cause: "server" }); });
    return E.go(400).then(function () {
      assert.strictEqual(c._calls.length, n, "not redrawn for an unrelated change");
      assert.ok(E.$("card-cat").classList.contains("active"));
      assert.ok(E.text("cat-weather").indexOf(FIX.state_cat.cat.weather_text) > 0);
      assert.ok(E.$("rgb-dot").classList.contains("breathe"));
      assert.ok(E.text("cat-breathe").length > 0);
    });
  });
});

test("stage-1 firmware (cap btn, oled, rgb; S still reports spk_gain 0): the volume is off and says why", function () {
  return boot({ state: FIX.state_sim }).then(function (E) {
    assert.strictEqual(FIX.state_sim.board.spk_gain, 0);
    assert.ok(E.$("vol").disabled);
    assert.strictEqual(E.text("vol-note"), "这块板子没有喇叭流(spk)，音量用不上。");
    assert.ok(E.text("vol-note").indexOf("往右拖") < 0, "never invites a drag that the server would refuse");
  });
});

test("a version change while the engine still decodes keeps the place (the page maps it, no restart at 0)", function () {
  var A = H.fakeAudio(); A.waitMode = true;
  var st = copy(FIX.state_none); st.playing = true; st.position_s = 30;
  return boot({ state: st, audio: A }).then(function (E) {
    E.$("mac-arm").click();
    return E.go(300).then(function () {
      assert.ok(A.waiting() && !A.playing(), "still decoding");
      E.srv.set(function (s) { s.recipe.timebase = "night"; });
      return E.go(300);
    }).then(function () {
      var ld = A.named("load").pop();
      assert.strictEqual(ld[1], "night");
      assert.ok(Math.abs(ld[2].position - 30 / 0.88) < 0.01, "mapped by tempo_ratio: " + ld[2].position);
      A.decoded();
      E.srv.set(function (s) { s.recipe.timebase = "orig"; });
      return E.go(300);
    }).then(function () {
      var ld = A.named("load").pop();
      assert.strictEqual(ld[1], "orig");
      assert.strictEqual(ld[2].position, undefined, "a running clock: the engine maps it itself");
    });
  });
});

test("send to Module 2: pending while the Mac works, then the failure the server records is shown", function () {
  var st = copy(FIX.state_after_take); st.m1.state = "idle"; st.m1.can_send = true;
  return boot({ state: st }).then(function (E) {
    assert.strictEqual(E.$("m1-send").disabled, false);
    E.$("m1-send").click();
    E.srv.set(function (s) { s.recorded.busy = true; });
    return E.go(400).then(function () {
      assert.strictEqual(E.text("m1-send-st"), "等服务器确认…");
      assert.ok(E.text("m1-send-why").indexOf("正在做") >= 0, E.text("m1-send-why"));
      E.srv.set(function (s) { s.recorded.busy = false; s.recorded.note = "RuntimeError: no finished take with notes"; });
      return E.go(400);
    }).then(function () {
      assert.strictEqual(E.text("m1-send-st"), "没做成：RuntimeError: no finished take with notes");
      E.$("m1-send").click();
      return E.go(400);
    }).then(function () {
      E.srv.set(function (s) { s.recorded.busy = true; s.recorded.note = null; });
      E.srv.set(function (s) { s.recorded = { exists: true, stamp: "20261128_202000", busy: false, chords: [] }; s.source = "recorded";
        s.sources.push({ id: "recorded", title: "recorded", kind: "recorded" }); });
      return E.go(400);
    }).then(function () {
      assert.strictEqual(E.text("m1-send-st"), "", "confirmed once the recorded melody is the source");
      assert.strictEqual(checkedId("src-sw", E), "recorded");
    });
  });
});

// ---------------------------------------------------------------- round 2
test("round 2 hint mac_not_armed: a bar under the top bar with the arm button; arming sends armed:true; the bar goes when the server stops", function () {
  var st = FIX.r2_state_mac_not_armed;
  assert.strictEqual(st.hint.why, "mac_not_armed");
  return boot({ state: st }).then(function (E) {
    var bar = E.$("hint-bar");
    assert.strictEqual(bar.hidden, false);
    assert.strictEqual(bar.parentNode.className, "page", "a full-width block of the page, right after the top bar");
    assert.strictEqual(E.text("hint-text"), text.t("hint_mac_not_armed"));
    assert.strictEqual(E.$("hint-arm").hidden, false);
    assert.strictEqual(E.$("hint-vol").hidden, true);
    E.$("hint-arm").click();
    return E.go(1500).then(function () {
      assert.strictEqual(E.A.named("ensure").length, 1);
      var now = E.srv.posted("/api/verify/now");
      assert.ok(now.length >= 1 && now.every(function (p) { return p[1].armed === true; }), JSON.stringify(now.map(function (p) { return p[1]; })));
      assert.strictEqual(E.$("hint-arm").hidden, true, "the bar never offers to switch sound off");
      E.srv.set(function (s) { s.hint = null; });
      return E.go(300);
    }).then(function () { assert.strictEqual(E.$("hint-bar").hidden, true); });
  });
});
test("round 2: the hint can change without a new rev, so the poll asks every 2 s while a hint shows, 5 s while playing", function () {
  return boot({ state: FIX.r2_state_mac_not_armed }).then(function (E) {
    assert.ok(/&wait=2$/.test(E.srv.lastPoll()), E.srv.lastPoll());
    // the server drops the hint without bumping rev: the next short poll brings it
    E.srv.state.hint = null;
    return E.go(2600).then(function () {
      assert.strictEqual(E.$("hint-bar").hidden, true, "gone within a few seconds");
      assert.ok(/&wait=5$/.test(E.srv.lastPoll()), "still playing: " + E.srv.lastPoll());
      E.srv.set(function (s) { s.playing = false; });
      return E.go(6000, 500);
    }).then(function () { assert.ok(/&wait=20$/.test(E.srv.lastPoll()), E.srv.lastPoll()); });
  });
});

test("round 2 hint gain_zero: the button takes the owner to the stream volume; muted_recording only explains", function () {
  return boot({ state: FIX.r2_state_gain_zero }).then(function (E) {
    assert.strictEqual(FIX.r2_state_gain_zero.hint.why, "gain_zero");
    assert.strictEqual(E.text("hint-text"), text.t("hint_gain_zero"));
    assert.strictEqual(E.$("hint-vol").hidden, false);
    assert.strictEqual(E.$("hint-arm").hidden, true);
    E.$("hint-vol").click();
    assert.ok(E.doc.activeElement === E.$("vol"), "focus on the volume slider");
    assert.strictEqual(E.$("vol").valueWrites, 0);
    E.srv.set(function (s) { s.hint = { zh: "在放，但板子在录音", en: "recording", why: "muted_recording" }; });
    return E.go(300).then(function () {
      assert.strictEqual(E.text("hint-text"), text.t("hint_muted_recording"));
      assert.ok(E.$("hint-vol").hidden && E.$("hint-arm").hidden, "no button: nothing to press");
      E.srv.set(function (s) { s.hint = { zh: "别的原因", en: "other", why: "something_new" }; });
      return E.go(300);
    }).then(function () {
      assert.strictEqual(E.text("hint-text"), "别的原因", "an unknown cause shows the server's words");
    });
  });
});
test("round 2: armed but paused, the tab still reports armed:true every few seconds, echoing the server's position", function () {
  var st = copy(FIX.r2_state_none); st.position_s = 42.5; st.playing = false;
  return boot({ state: st }).then(function (E) {
    E.$("mac-arm").click();
    return E.go(10000, 500).then(function () {
      var now = E.srv.posted("/api/verify/now");
      assert.ok(now.length >= 3 && now.length <= 5, "about every 3 s: " + now.length);
      now.forEach(function (p) { assert.strictEqual(p[1].armed, true); assert.strictEqual(p[1].playing, false); assert.strictEqual(p[1].position_s, 42.5); });
    });
  });
});
test("round 2 two volume controls: the board's own take volume in Module 1, its thumb never moved by a poll, the board's value shown", function () {
  var st = FIX.r2_state_sim_vol;
  assert.strictEqual(st.m1.volume, 35); assert.strictEqual(st.m1.volume_board, 30);
  return boot({ state: st }).then(function (E) {
    var v = E.$("m1-vol");
    assert.ok(E.$("card-m1").contains(v), "in the Module 1 card");
    assert.strictEqual(v.value, "20"); assert.strictEqual(v.valueWrites, 0);
    assert.strictEqual(E.text("m1-vol-note"), "滑块停在 20，服务器记着的是 35；再拖一下才会发出去。 板子自己报告的是 30。");
    assert.ok(E.$("tb-spk").textContent.indexOf("歌从板子喇叭出来的音量") === 0);
    assert.ok(E.$("card-m1").textContent.indexOf("板子自己放录音的音量") > 0);
    v.value = "50"; v.fire("input"); v.fire("change");
    return E.go(400).then(function () {
      var p = E.srv.posted("/api/verify/intent").map(function (x) { return x[1]; });
      assert.deepStrictEqual(p, [{ m1: { volume: 50 } }], "only the take volume was sent, never the stream volume");
      assert.strictEqual(E.text("m1-vol-st"), "等服务器确认…");
      E.srv.set(function (s) { s.m1.volume = 50; s.m1.volume_board = 50; });
      return E.go(400);
    }).then(function () {
      assert.strictEqual(E.text("m1-vol-st"), "");
      assert.strictEqual(E.text("m1-vol-note"), "服务器记着的：50");
      E.srv.set(function (s) { s.m1.volume = 20; });            // e.g. a server restart: back to its default
      return E.go(400);
    }).then(function () {
      assert.strictEqual(v.valueWrites, 1, "only the owner's own write");
      assert.strictEqual(E.$("vol").valueWrites, 0);
      assert.ok(E.text("m1-vol-note").indexOf("滑块停在 50，服务器记着的是 20") === 0);
    });
  });
});
test("round 2 library source: artist, origin and the server's notes; Module 3 worded as the melody's timbre", function () {
  return boot({ state: FIX.r2_state_library }).then(function (E) {
    var si = FIX.r2_state_library.source_info;
    assert.strictEqual(si.kind, "library");
    var n = E.text("src-note");
    assert.ok(n.indexOf("明月天涯 · 五音Jw · 来源：数据集(dataset") === 0, n);
    assert.ok(n.indexOf(si.notes_zh[0].slice(0, 20)) > 0, "the server's notes");
    assert.ok(n.indexOf("没有原曲伴奏") < 0, "not the bundle songs' sentence");
    assert.strictEqual(E.text("m3-steps-note"), text.t("m3_library"));
    assert.ok(kids("m3-steps", E).every(function (x) { return x.textContent.indexOf("旋律：") === 0; }));
    assert.strictEqual(checkedId("src-sw", E), "pop909_501");
    noJunk(E, "library");
  });
});
test("round 2: past six sources the switch becomes one compact list that follows the server and posts the choice", function () {
  var st = copy(FIX.r2_state_library);
  for (var i = 0; i < 6; i++) st.sources.push({ id: "lib_" + i, title: "曲子 " + i, kind: "library", artist: "A", origin: "dataset" });
  return boot({ state: st }).then(function (E) {
    var q = E.$("src-sw").children[0], sel = E.$("src-sw").children[1];   // 11-29: a search box sits above the list
    assert.strictEqual(q.tagName, "INPUT");
    assert.strictEqual(sel.tagName, "SELECT");
    assert.strictEqual(sel.children.length, 9);
    assert.ok(sel.children[sel.children.length - 1].textContent.indexOf("器乐") > 0, "each row names its kind");
    assert.strictEqual(sel.value, "pop909_501");
    sel.focus(); sel.value = "lib_3"; sel.fire("change");
    return E.go(400).then(function () {
      assert.deepStrictEqual(E.srv.posted("/api/verify/intent")[0][1], { source: "lib_3" });
      assert.strictEqual(sel.value, "lib_3", "not reset while the owner is in it");
      sel.blur();
      E.srv.set(function (s) { s.source = "lib_3"; });
      return E.go(400);
    }).then(function () {
      assert.strictEqual(sel.value, "lib_3");
      assert.strictEqual(E.text("src-st"), "");
    });
  });
});
test("round 2 output_wanted: the owner's choice is shown next to the output actually used", function () {
  var st = FIX.r2_state_off;
  assert.ok(st.output === "mac" && st.output_wanted === "board");
  return boot({ state: st }).then(function (E) {
    assert.ok(E.text("out-note").indexOf("你选的是「板子喇叭」，现在实际从「这台 Mac」出声：板子还没连上") === 0, E.text("out-note"));
    assert.strictEqual(checkedId("out-sw", E), "mac");
  });
});
test("round 2 connect: the simulator button is in its own row, and a second connect click while one is unanswered is not sent", function () {
  return boot().then(function (E) {
    assert.ok(E.$("conn-sim").parentNode !== E.$("conn-auto").parentNode, "not side by side");
    assert.strictEqual(E.$("conn-sim").parentNode.className, "sim-row");
    E.$("conn-auto").click();
    return E.go(100).then(function () {
      E.$("conn-sim").click();                 // e.g. the layout moved and the pointer landed on it
      return E.go(100);
    }).then(function () {
      var c = E.srv.posted("/api/verify/connect");
      assert.deepStrictEqual(c.map(function (x) { return x[1]; }), [{ target: "auto" }]);
      assert.ok(E.text("conn-st").indexOf("这一下没有发出去") > 0, E.text("conn-st"));
      E.srv.set(function (s) { s.board.connected = true; s.board.target = "auto"; });
      return E.go(300);
    }).then(function () {
      E.$("conn-none").click();
      return E.go(300);
    }).then(function () {
      assert.strictEqual(E.srv.posted("/api/verify/connect").length, 2, "after the answer, a new click goes through");
    });
  });
});
test("round 2 kept take: Module 1 says the short recording kept the previous take", function () {
  var st = copy(FIX.r2_state_sim_vol); st.m1.kept = true; st.m1.board_notes = 5; st.m1.state = "idle";
  return boot({ state: st }).then(function (E) {
    assert.ok(E.text("m1-state").indexOf("这次录得太短，一个音也没听到，所以板子留着上一段（5 个音）。") > 0, E.text("m1-state"));
  });
});

// ---------------------------------------------------------------- the page's Chinese text before connecting
function dumpText() {
  return boot().then(function (E) {
    console.log("\n---- visible Chinese text of /verify before connecting (real bundle, S's real first state) ----");
    E.doc.visibleText().forEach(function (l) { console.log(l); });
    console.log("---- (placeholders of the note fields: " + text.t("fl_ph") + ") ----\n");
  });
}

var failed = 0;
if (process.env.ONLY) tests = tests.filter(function (t) { return t.name.indexOf(process.env.ONLY) >= 0; });
tests.reduce(function (p, t) {
  return p.then(function () { return t.fn(); }).then(function () { console.log("ok   " + t.name); },
    function (e) { failed++; console.log("FAIL " + t.name + "\n     " + (e && e.stack || e)); });
}, Promise.resolve()).then(function () {
  if (process.env.DUMP_TEXT) return dumpText();
}).then(function () {
  if (failed) { console.log(failed + " failed"); process.exit(1); }
  console.log("verify_ui_test: OK (" + tests.length + " tests)");
  process.exit(0);
});
