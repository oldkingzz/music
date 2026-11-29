/* Node tests for web/verify/v_core.js: state reading, the long poll, pending marks, the flaw-note store, the api.
 * Run: node host/tests/verify_core_test.js   (prints OK, exit 0; non-zero on failure). No packages.
 * Uses fake timers and a fake fetch; real-shaped states come from verify_fixtures_test.js (S's real server).
 */
"use strict";
var path = require("path");
var assert = require("assert");
var H = require("./verify_dom_test.js");
var FIX = require("./verify_fixtures_test.js");
var vc = require(path.join(H.WEB, "verify", "v_core.js"));

var tests = [];
function test(name, fn) { tests.push({ name: name, fn: fn }); }

// ---------------------------------------------------------------- readState
test("readState: {} and {rev:1} and junk give a full, typed state", function () {
  [null, undefined, {}, { rev: 1 }, { rev: "x", board: 5, steps: { m2: [null, 3, "piano_cello", { id: "" }] }, log: [null, {}, { what_zh: "a" }] }].forEach(function (raw) {
    var s = vc.readState(raw);
    assert.strictEqual(typeof s.board.connected, "boolean");
    assert.ok(Array.isArray(s.sources) && Array.isArray(s.log) && Array.isArray(s.board.cap));
    assert.strictEqual(s.oled.length, 4);
    assert.strictEqual(s.m1.state, "idle");
    assert.strictEqual(s.board.spk.gain, null);
    s.steps.m2.forEach(function (it) { assert.ok(it.id); });
  });
  assert.strictEqual(vc.readState({ rev: 1 }).rev, 1);
  assert.deepStrictEqual(vc.readState({ steps: { m2: [null, 3, "piano_cello", { id: "" }] } }).steps.m2.map(function (x) { return x.id; }), ["piano_cello"]);
});

test("readState on S's real answers: gain from board.spk_gain, the simulator named, steps, log", function () {
  var s = vc.readState(FIX.state_sim);
  assert.strictEqual(s.board.connected, true);
  assert.strictEqual(s.board.simulator, true);
  assert.strictEqual(s.board.spk.gain, 0, "board.spk_gain read as the gain");
  assert.deepStrictEqual(s.board.cap, ["btn", "oled", "rgb"]);
  var n = vc.readState(FIX.state_none);
  assert.strictEqual(n.board.connected, false);
  assert.strictEqual(n.steps.m2.length, FIX.state_none.steps.m2.length);
  assert.strictEqual(n.steps.m2[0].id, "none");
  assert.strictEqual(n.audio.engine, FIX.state_none.audio.engine);
  assert.strictEqual(vc.readState({ audio: { engine: "not_available", note: "x" } }).audio.engine, "not_available");
  var e = vc.readState(FIX.state_end);
  assert.ok(e.steps.m3.every(function (x) { return x.timebase && x.vocal; }), "m3 steps carry timebase and vocal");
  assert.deepStrictEqual(e.m1.notes, FIX.state_end.m1.notes);
  assert.strictEqual(e.m1.fake_mic, true);
  assert.ok(e.board.last_gesture && e.board.last_gesture.gesture === "long" && e.board.last_gesture.t === FIX.state_end.board.last_gesture.at);
  // S sends the log newest first with a rev on every line: the page keeps newest first
  var L = vc.logNewestFirst(e.log);
  assert.strictEqual(L[0].rev, Math.max.apply(null, e.log.map(function (x) { return x.rev; })));
  // oldest-first input with revs is put newest first too
  assert.strictEqual(vc.logNewestFirst(e.log.slice().reverse())[0].rev, L[0].rev);
});

test("readState: cap as a set-like object or a string; the gain is the server's, the board's own report kept apart", function () {
  assert.deepStrictEqual(vc.readState({ board: { cap: "btn,oled spk" } }).board.cap, ["btn", "oled", "spk"]);
  assert.deepStrictEqual(vc.readState({ board: { cap: { btn: true, rgb: true, spk: false } } }).board.cap, ["btn", "rgb"]);
  var g = vc.readState({ board: { spk_gain: 10, spk: { gain: 12 } } }).board.spk;
  assert.strictEqual(g.gain, 10, "confirmed against the server's value (the board's report is stale while no stream is open)");
  assert.strictEqual(g.board_gain, 12);
  assert.strictEqual(vc.readState({ board: { spk: { gain: 7 } } }).board.spk.gain, 7, "the board's report when the server gives none");
  assert.strictEqual(vc.readState({ board: { spk_gain: 10, spk: null } }).board.spk.gain, 10);
});

test("readState round 2: hint, output_wanted, m1 volume / kept, library sources and source_info", function () {
  var s = vc.readState(FIX.r2_state_mac_not_armed);
  assert.deepStrictEqual(Object.keys(s.hint).sort(), ["en", "why", "zh"]);
  assert.strictEqual(s.hint.why, "mac_not_armed");
  assert.strictEqual(vc.readState(FIX.r2_state_none).hint, null);
  assert.strictEqual(vc.readState({ hint: {} }).hint, null);
  var off = vc.readState(FIX.r2_state_off);
  assert.strictEqual(off.output, "mac"); assert.strictEqual(off.output_wanted, "board");
  var v = vc.readState(FIX.r2_state_sim_vol).m1;
  assert.strictEqual(v.volume, 35); assert.strictEqual(v.volume_board, 30); assert.strictEqual(v.kept, false);
  var lib = vc.readState(FIX.r2_state_library);
  var src = lib.sources.filter(function (x) { return x.id === "pop909_501"; })[0];
  assert.strictEqual(src.kind, "library"); assert.strictEqual(src.artist, "五音Jw"); assert.strictEqual(src.origin, "dataset");
  assert.strictEqual(lib.source_info.kind, "library");
  assert.ok(lib.source_info.notes_zh.length >= 1 && lib.source_info.notes_en.length >= 1);
});

test("level, fmtClock, fmtTime", function () {
  assert.deepStrictEqual(vc.level(-30), { frac: 0.5, db: -30 });
  assert.strictEqual(vc.level(null), null);
  assert.strictEqual(vc.level(0.5).frac, 0.5);
  assert.strictEqual(vc.fmtClock("19:50:56"), "19:50:56");
  assert.strictEqual(vc.fmtClock(null), "");
  assert.strictEqual(vc.fmtClock("garbage"), "");
  assert.strictEqual(vc.fmtTime(91.1), "1:31");
});

// ---------------------------------------------------------------- poller
function pollerRig(answers) {
  var T = H.fakeTime(0), calls = [], states = [], errs = [];
  var p = vc.makePoller({
    setTimeout: T.setTimeout, clearTimeout: T.clear, now: function () { return T.now; },
    fetch: function (since, wait) {
      calls.push([since, wait]);
      var a = answers(calls.length, since, wait);
      return a;
    },
    onState: function (raw, info) { states.push([raw && raw.rev, info]); },
    onError: function (e, info) { errs.push([String(e.message), info.retry_ms]); }
  });
  return { T: T, p: p, calls: calls, states: states, errs: errs };
}
test("poller: first request answers at once (no since), then since=<rev>&wait=20; a fast unchanged answer does not spin", function () {
  var R = pollerRig(function (n, since) { return Promise.resolve({ rev: 5 }); });
  R.p.start();
  return H.advance(R.T, 5000).then(function () {
    assert.deepStrictEqual(R.calls[0], [null, 0]);
    assert.deepStrictEqual(R.calls[1], [5, 20]);
    // the fake answers at once with the same rev: at most one request per second
    assert.ok(R.calls.length <= 7, "no spin: " + R.calls.length);
    R.p.stop();
  });
});
test("poller: rev going backwards is a restart; after an error the next request asks for the full state", function () {
  var seq = [{ rev: 9 }, { rev: 10 }, "err", { rev: 2 }, { rev: 3 }];
  var R = pollerRig(function (n) { var a = seq[Math.min(n - 1, seq.length - 1)]; return a === "err" ? Promise.reject(new TypeError("Failed to fetch")) : Promise.resolve(a); });
  R.p.start();
  return H.advance(R.T, 4000).then(function () {
    assert.strictEqual(R.errs.length, 1);
    assert.strictEqual(R.errs[0][1], 1000, "first back-off 1 s");
    var after = R.calls[3];
    assert.deepStrictEqual(after, [null, 0], "full state after the error");
    var restart = R.states.filter(function (s) { return s[1].restarted; });
    assert.strictEqual(restart.length, 1);
    assert.strictEqual(restart[0][0], 2);
    R.p.stop();
  });
});
test("poller: errors back off 1, 2, 4, 8, 15, 15 s; a success resets", function () {
  var fail = true;
  var R = pollerRig(function () { return fail ? Promise.reject(new Error("down")) : Promise.resolve({ rev: 1 }); });
  R.p.start();
  return H.advance(R.T, 46000, 500).then(function () {
    assert.deepStrictEqual(R.errs.slice(0, 6).map(function (e) { return e[1]; }), [1000, 2000, 4000, 8000, 15000, 15000]);
    fail = false;
    return H.advance(R.T, 16000, 500);
  }).then(function () {
    assert.strictEqual(R.p.errors(), 0);
    assert.ok(R.states.length >= 1 && R.states[0][1].recovered);
    R.p.stop();
  });
});
test("poller: stop() ignores an answer that comes later and makes no new request; start() begins with the full state", function () {
  var pending = null;
  var R = pollerRig(function (n) { if (n === 2) return new Promise(function (res) { pending = res; }); return Promise.resolve({ rev: 4 }); });
  R.p.start();
  return H.advance(R.T, 500).then(function () {
    assert.strictEqual(R.calls.length, 2);
    R.p.stop();
    pending({ rev: 7 });
    return H.advance(R.T, 3000);
  }).then(function () {
    assert.strictEqual(R.states.length, 1, "the late answer was ignored");
    assert.strictEqual(R.calls.length, 2, "nothing asked while stopped");
    R.p.start();
    return H.advance(R.T, 300);
  }).then(function () {
    assert.deepStrictEqual(R.calls[2], [null, 0]);
    R.p.stop();
  });
});
test("poller: kick() asks at once while backing off", function () {
  var fail = true;
  var R = pollerRig(function () { return fail ? Promise.reject(new Error("down")) : Promise.resolve({ rev: 1 }); });
  R.p.start();
  return H.advance(R.T, 7500, 500).then(function () {
    fail = false;
    var n = R.calls.length;
    R.p.kick();
    return H.advance(R.T, 100).then(function () { assert.strictEqual(R.calls.length, n + 1); R.p.stop(); });
  });
});

// ---------------------------------------------------------------- api
function fakeFetch(map) {
  var calls = [];
  function f(url, init) {
    calls.push([url, init]);
    var r = map(url, init);
    if (r && r.hang) return new Promise(function (res, rej) { if (init && init.signal) init.signal.addEventListener("abort", function () { rej(new Error("AbortError")); }); });
    return Promise.resolve({ ok: r.status < 300, status: r.status, text: function () { return Promise.resolve(r.body); } });
  }
  f.calls = calls;
  return f;
}
test("api: JSON, server error text, plain text list, keepalive, own timeout aborts the request", function () {
  var T = H.fakeTime(0);
  var g = { AbortController: H.FakeAbortController, setTimeout: T.setTimeout, clearTimeout: T.clear };
  g.fetch = fakeFetch(function (url) {
    if (url === "/a") return { status: 200, body: "{\"x\":1}" };
    if (url === "/bad") return { status: 400, body: "{\"error\":\"the board is not connected\"}" };
    if (url === "/text") return { status: 200, body: "Duet /verify flaw notes\n- a: yes\n" };
    if (url === "/textjson") return { status: 200, body: "{\"text\":\"T\"}" };
    if (url === "/hang") return { hang: true };
    return { status: 404, body: "" };
  });
  var api = vc.makeApi(g);
  var out = {};
  return api.get("/a").then(function (j) { out.a = j; return api.get("/bad").then(null, function (e) { out.bad = e.message; out.badStatus = e.status; }); })
    .then(function () { return api.getText("/text"); }).then(function (t) { out.text = t; return api.getText("/textjson"); })
    .then(function (t) { out.tj = t; return api.post("/a", { y: 2 }, { keepalive: true }); })
    .then(function () {
      var last = g.fetch.calls[g.fetch.calls.length - 1];
      assert.strictEqual(last[1].keepalive, true);
      assert.strictEqual(last[1].body, "{\"y\":2}");
      var p = api.get("/hang", { timeoutMs: 30000 });
      var err = null;
      p.then(null, function (e) { err = e; });
      return H.advance(T, 31000, 1000).then(function () {
        assert.ok(err && err.timeout, "own timeout");
        var call = g.fetch.calls[g.fetch.calls.length - 1];
        assert.ok(call[1].signal.aborted, "the request itself was aborted");
      });
    }).then(function () {
      assert.deepStrictEqual(out.a, { x: 1 });
      assert.strictEqual(out.bad, "the board is not connected");
      assert.strictEqual(out.badStatus, 400);
      assert.ok(out.text.indexOf("- a: yes") > 0);
      assert.strictEqual(out.tj, "T");
    });
});

// ---------------------------------------------------------------- pending
function pendRig() {
  var T = H.fakeTime(0), changes = [], confirms = [];
  var P = vc.makePending({ setTimeout: T.setTimeout, clearTimeout: T.clear, onChange: function (k, s) { changes.push([k, s]); },
    onConfirm: function (k, d) { confirms.push([k, d]); } });
  return { T: T, P: P, changes: changes, confirms: confirms };
}
test("pending: confirmed by content, not by any newer rev", function () {
  var R = pendRig();
  R.P.add("src", { rev0: 10, match: function (s) { return s.source === "b"; }, data: "b" });
  R.P.posted("src", true, null, { ok: true, rev: 11 });
  R.P.observe({ rev: 11, source: "a" });
  assert.strictEqual(R.P.status("src"), "pending");
  R.P.observe({ rev: 12, source: "b" });
  assert.strictEqual(R.P.status("src"), null);
  assert.deepStrictEqual(R.confirms, [["src", "b"]]);
});
test("pending: fallback by rev waits for the POST answer; a state that came before the answer is looked at again", function () {
  var R = pendRig();
  R.P.add("g-double", { rev0: 5 });
  R.P.observe({ rev: 6 });                       // the poll was faster than the POST answer
  assert.strictEqual(R.P.status("g-double"), "pending");
  R.P.posted("g-double", true, null, { ok: true, rev: 6 });
  assert.strictEqual(R.P.status("g-double"), null, "confirmed once the answer arrived");
});
test("pending: no answer -> unconfirmed after 6 s, then cleared; a failed POST says so", function () {
  var R = pendRig();
  R.P.add("g-long", { rev0: 1 });
  R.T.advanceSync(6100);
  assert.strictEqual(R.P.status("g-long"), "unconfirmed");
  R.T.advanceSync(9000);
  assert.strictEqual(R.P.status("g-long"), null);
  R.P.add("play", { rev0: 1 });
  R.P.posted("play", false, new Error("the board is not connected"));
  assert.strictEqual(R.P.status("play"), "failed");
  assert.strictEqual(R.P.error("play"), "the board is not connected");
  R.P.observe({ rev: 9 });
  assert.strictEqual(R.P.status("play"), "failed", "a later state does not hide the failure");
});
test("pending: a second click on the same slot counts, latest wins", function () {
  var R = pendRig();
  R.P.add("g-double", { rev0: 1 });
  R.P.add("g-double", { rev0: 1 });
  assert.strictEqual(R.P.count("g-double"), 2);
  R.T.advanceSync(5000);
  assert.strictEqual(R.P.status("g-double"), "pending", "the first timer was replaced");
});

// ---------------------------------------------------------------- notes
function notesRig(opts) {
  opts = opts || {};
  var T = H.fakeTime(0), saves = [], st = [], fail = { on: !!opts.fail }, storage = opts.storage || H.fakeStorage();
  var hold = { on: false, list: [] };
  var N = vc.makeNotes({
    save: function (c, body, keep) {
      saves.push([c, JSON.parse(JSON.stringify(body)), keep]);
      if (hold.on) return new Promise(function (res) { hold.list.push(res); });
      return fail.on ? Promise.reject(new Error("HTTP 500")) : Promise.resolve({ ok: true });
    },
    storage: storage, setTimeout: T.setTimeout, clearTimeout: T.clear, onStatus: function (c, s) { st.push([c, s]); },
    labels: function (c, checks) { var o = {}; Object.keys(checks).forEach(function (k) { o[k] = "L:" + k; }); return o; }
  });
  return { T: T, N: N, saves: saves, st: st, fail: fail, storage: storage, hold: hold };
}
test("notes: typing is debounced into one save of what changed (text, or checks with labels); an untick is sent as false", function () {
  var R = notesRig();
  R.N.edit("m1", { text: "a" }); R.T.advanceSync(300);
  R.N.edit("m1", { text: "ab" }); R.T.advanceSync(300);
  R.N.edit("m1", { text: "abc" });
  assert.strictEqual(R.saves.length, 0);
  R.T.advanceSync(800);
  return H.flush().then(function () {
    assert.strictEqual(R.saves.length, 1);
    assert.deepStrictEqual(R.saves[0][1], { card: "m1", text: "abc" });
    R.N.edit("m1", { checks: { btn: true } }, true);
    R.T.advanceSync(200);
    return H.flush();
  }).then(function () {
    assert.deepStrictEqual(R.saves[1][1], { card: "m1", checks: { btn: true }, labels: { btn: "L:btn" } }, "only the check: a stale tab's text is not resent");
    R.N.edit("m1", { checks: { btn: false } }, true);
    R.T.advanceSync(200);
    return H.flush();
  }).then(function () {
    assert.strictEqual(R.saves[2][1].checks.btn, false, "false is sent: the server merges checks");
    assert.strictEqual(R.N.get("m1").status, "saved");
    assert.strictEqual(R.storage.getItem(R.N.DRAFT_KEY), null, "no draft left once saved");
  });
});
test("notes: one save in flight per card; text typed during it is saved after it (latest wins)", function () {
  var R = notesRig();
  R.hold.on = true;
  R.N.edit("m2", { text: "one" }); R.T.advanceSync(800);
  return H.flush().then(function () {
    assert.strictEqual(R.saves.length, 1);
    R.N.edit("m2", { text: "one two" }); R.T.advanceSync(800);
    return H.flush();
  }).then(function () {
    assert.strictEqual(R.saves.length, 1, "no second save while the first is in flight");
    R.hold.on = false;
    R.hold.list.shift()({ ok: true });
    return H.flush();
  }).then(function () {
    R.T.advanceSync(100);
    return H.flush();
  }).then(function () {
    assert.strictEqual(R.saves.length, 2);
    assert.strictEqual(R.saves[1][1].text, "one two");
    assert.strictEqual(R.N.get("m2").status, "saved");
  });
});
test("notes: a failed save keeps the draft in storage and retries; a reload restores the draft and it wins over the server", function () {
  var R = notesRig({ fail: true });
  R.N.edit("m3", { text: "voice A squashed", checks: { level: true } }); R.T.advanceSync(800);
  return H.flush().then(function () {
    assert.strictEqual(R.N.get("m3").status, "failed");
    var d = JSON.parse(R.storage.getItem(R.N.DRAFT_KEY));
    assert.strictEqual(d.m3.text, "voice A squashed");
    R.T.advanceSync(3100);
    return H.flush();
  }).then(function () {
    assert.strictEqual(R.saves.length, 2, "retried after 3 s");
    // reload: a new store over the same storage; the server still has an older text
    var R2 = notesRig({ storage: R.storage });
    var restored = R2.N.restoreDrafts();
    assert.deepStrictEqual(restored, ["m3"]);
    var changed = R2.N.load({ cards: { m3: { checks: { level: false }, text: "old" }, m1: { checks: { btn: true }, text: "fine" } } });
    assert.deepStrictEqual(changed, ["m1"], "the server's m3 does not overwrite the draft");
    assert.strictEqual(R2.N.get("m3").text, "voice A squashed");
    assert.strictEqual(R2.N.get("m1").checks.btn, true);
    R2.T.advanceSync(400);
    return H.flush().then(function () {
      assert.strictEqual(R2.saves.length, 1);
      assert.strictEqual(R2.saves[0][1].text, "voice A squashed");
      assert.strictEqual(R2.N.get("m3").status, "saved");
    });
  });
});
test("notes: flushAll sends unsaved cards at once with keepalive; storage that throws is survived", function () {
  var bad = { getItem: function () { throw new Error("blocked"); }, setItem: function () { throw new Error("blocked"); }, removeItem: function () { throw new Error("blocked"); } };
  var R = notesRig({ storage: bad });
  R.N.edit("cat", { text: "flicker" });
  R.N.flushAll(true);
  return H.flush().then(function () {
    assert.strictEqual(R.saves.length, 1);
    assert.strictEqual(R.saves[0][2], true, "keepalive");
  });
});

// ---------------------------------------------------------------- run
var failed = 0;
tests.reduce(function (p, t) {
  return p.then(function () { return t.fn(); }).then(function () { console.log("ok   " + t.name); },
    function (e) { failed++; console.log("FAIL " + t.name + "\n     " + (e && e.stack || e)); });
}, Promise.resolve()).then(function () {
  if (failed) { console.log(failed + " failed"); process.exit(1); }
  console.log("verify_core_test: OK (" + tests.length + " tests)");
});
