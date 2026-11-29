/* Duet /verify page: window.DuetV.core — pure helpers, no DOM, no audio. Testable under plain Node.
 *
 *   readState(raw)         the server's state (VERIFY_CONTRACT 4.2) with every field present and typed; missing
 *                          optional fields get safe defaults, so a half-finished server never breaks the page
 *   stepItem(x)            one entry of steps.m2 / steps.m3 (a plain id or an object) as {id, label_zh, label_en, recipe}
 *   makeApi(g)             JSON over fetch, with abort + timeout for the long poll, raw text, keepalive posts
 *   makePoller(opts)       the long poll of GET /api/verify/state: since / wait, restart detection, back-off,
 *                          its own timeout, a minimum gap (no spin), stop / start for pagehide / pageshow
 *   makePending(opts)      pending marks for page clicks: confirmed by the server's state (by content when the
 *                          caller can say what to look for, else by a newer rev), "unconfirmed" after a timeout,
 *                          "failed" when the POST failed. Never an optimistic change of what is shown.
 *   makeNotes(opts)        the owner's flaw notes: local draft first (survives reload and failed saves),
 *                          debounced whole-card saves, one save in flight per card, latest wins, retry with back-off
 *
 * Node: module.exports = core.
 */
(function (root) {
  "use strict";
  var DuetV = root.DuetV = root.DuetV || {};

  function arr(x) { return Array.isArray(x) ? x : []; }
  function num(x, d) { if (x === null || x === undefined || x === "") return d; x = Number(x); return (x === x && isFinite(x)) ? x : d; }
  function str(x, d) { return (typeof x === "string") ? x : (typeof x === "number" && isFinite(x) ? String(x) : (d === undefined ? "" : d)); }
  function bool(x) { return x === true || x === 1 || x === "1" || x === "true"; }
  function obj(x) { return (x && typeof x === "object" && !Array.isArray(x)) ? x : {}; }
  function clamp(x, a, b) { return x < a ? a : (x > b ? b : x); }

  // ------------------------------------------------------------------ state
  var CAPS = ["btn", "oled", "rgb", "spk"];
  function readCaps(c) {
    if (Array.isArray(c)) return c.map(function (x) { return str(x); }).filter(Boolean);
    if (typeof c === "string") return c.split(/[\s,;|]+/).filter(Boolean);
    if (c && typeof c === "object") return Object.keys(c).filter(function (k) { return c[k]; });
    return [];
  }
  function readGesture(g) {
    if (!g) return null;
    if (typeof g === "string") return { gesture: g, immediate: false, simulated: null, acted: null, t: null, t_ms: null };
    if (typeof g !== "object" || !g.gesture) return null;
    return { gesture: str(g.gesture), immediate: bool(g.immediate), simulated: g.simulated === undefined ? null : bool(g.simulated),
      acted: g.acted === undefined ? null : bool(g.acted), t: g.t !== undefined ? g.t : (g.at !== undefined ? g.at : null), t_ms: num(g.t_ms, null),
      cause: str(g.cause, "") };
  }
  function readList(x) {
    // notes / harmony: strings or {name, midi} objects or numbers (midi); kept as display strings
    return arr(x).map(function (n) {
      if (typeof n === "string") return n;
      if (typeof n === "number" && isFinite(n)) return midiName(n);
      if (n && typeof n === "object") {
        if (typeof n.name === "string" && n.name) return n.name;
        if (typeof n.note === "string" && n.note) return n.note;
        if (n.midi !== undefined && isFinite(Number(n.midi))) return midiName(Number(n.midi));
      }
      return null;
    }).filter(function (s) { return s !== null && s !== "" && s !== "-"; });
  }
  var NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  function midiName(m) { m = Math.round(m); return NAMES[((m % 12) + 12) % 12] + (Math.floor(m / 12) - 1); }

  function readState(raw) {
    var r = obj(raw);
    var b = obj(r.board), sp = obj(b.spk), m1 = obj(r.m1), rec = obj(r.recorded), cat = obj(r.cat), au = obj(r.audio);
    var st = obj(r.steps), rgb = obj(r.rgb), rc = obj(r.recipe);
    // the volume the board runs at: board.spk.gain (the board's own report) or board.spk_gain (the server's)
    var spk = {
      present: !!r.board && b.spk !== undefined && b.spk !== null,
      level_ms: num(sp.level_ms, null), played: num(sp.played, null), underruns: num(sp.underruns, null),
      muted: sp.muted === undefined ? null : bool(sp.muted),
      // gain: the server's (board.spk_gain, sent to the board); board_gain: the board's own report, which only
      // refreshes while a stream is open (spk events), so it may be stale
      gain: num(b.spk_gain, num(r.spk_gain, num(sp.gain, null))), board_gain: num(sp.gain, null),
      open: sp.open === undefined ? null : bool(sp.open), fs: num(sp.fs, num(b.spk_fs, null))
    };
    var pl = obj(r.player);
    var oled = arr(r.oled).slice(0, 4).map(function (l) { return str(l).slice(0, 21); });
    while (oled.length < 4) oled.push("");
    var mod = r.module;
    if (mod === "1" || mod === "2" || mod === "3") mod = Number(mod);
    if (mod !== 1 && mod !== 2 && mod !== 3 && mod !== "cat") mod = null;
    var out = arr(r.output_available || r.outputs_available).map(function (x) { return str(x); }).filter(Boolean);
    return {
      ok: !!raw && typeof raw === "object",
      rev: num(r.rev, null),
      board: {
        connected: bool(b.connected), target: str(b.target, null), port: str(b.port, null), ver: str(b.ver, ""), fw: str(b.fw, ""),
        simulator: b.simulator === true || b.kind === "simulator" || isSimTarget(b.target), reason: str(b.reason, ""),
        cap: readCaps(b.cap), host_present: b.host_present === undefined ? null : bool(b.host_present),
        last_gesture: readGesture(b.last_gesture), spk: spk, note_zh: str(b.note_zh, ""), note_en: str(b.note_en, ""),
        error: str(b.error, ""),
        missing: arr(b.missing).map(function (x) { return str(x); }).filter(Boolean),
        readback: readReadback(b.readback)
      },
      module: mod,
      source: str(r.source, null),
      sources: arr(r.sources).map(function (s) {
        if (typeof s === "string") return { id: s, title: s, kind: s === "recorded" ? "recorded" : "bundle", song: null };
        s = obj(s);
        return { id: str(s.id), title: str(s.title, "") || str(s.id), title_zh: str(s.title_zh, ""), title_en: str(s.title_en, ""),
          kind: (s.kind === "recorded" || s.kind === "library") ? s.kind : "bundle", artist: str(s.artist, ""), origin: str(s.origin, ""),
          song: (s.song && typeof s.song === "object") ? s.song : null, raw: s };
      }).filter(function (s) { return s.id; }),
      recipe: { timebase: str(rc.timebase, null), vocal: str(rc.vocal, null), accompaniment: rc.accompaniment === null ? null : str(rc.accompaniment, null),
        rain: bool(rc.rain) },
      steps: { m2: arr(st.m2).map(stepItem).filter(Boolean), m3: arr(st.m3).map(stepItem).filter(Boolean),
        m2_index: num(st.m2_index, -1), m3_index: num(st.m3_index, -1),
        m3_applies: st.m3_applies === undefined ? null : bool(st.m3_applies),
        note_zh: str(st.note_zh, ""), note_en: str(st.note_en, ""), m3_note_zh: str(st.m3_note_zh, ""), m3_note_en: str(st.m3_note_en, "") },
      playing: bool(r.playing), position_s: Math.max(0, num(r.position_s, 0)), duration_s: Math.max(0, num(r.duration_s, 0)),
      output: (r.output === "board" || r.output === "mac") ? r.output : null,
      output_wanted: (r.output_wanted === "board" || r.output_wanted === "mac") ? r.output_wanted : null,
      // something plays but cannot be heard (S round 2): {zh, en, why} or null
      hint: (r.hint && typeof r.hint === "object" && (r.hint.zh || r.hint.en || r.hint.why)) ? { zh: str(r.hint.zh, ""), en: str(r.hint.en, ""), why: str(r.hint.why, "") } : null,
      source_info: readSourceInfo(r.source_info),
      outputs_available: out, output_board_why: str(r.output_board_why, ""),
      player: r.player && typeof r.player === "object" ? { playing: bool(pl.playing), position_s: num(pl.position_s, null),
        level_ms: num(pl.level_ms, null), underruns: num(pl.underruns, null), muted: pl.muted === undefined ? null : bool(pl.muted),
        error: str(pl.error, "") } : null,
      m1: { state: str(m1.state, "idle") || "idle", level: num(m1.level, null), notes: readList(m1.notes), harmony: readList(m1.harmony),
        transpose: num(m1.transpose, 0), tempo: num(m1.tempo, 100), can_send: bool(m1.can_send), can_send_why: str(m1.can_send_why, ""),
        can_send_why_zh: str(m1.can_send_why_zh, ""), can_send_why_en: str(m1.can_send_why_en, ""),
        volume: num(m1.volume, null), volume_board: num(m1.volume_board, null), kept: bool(m1.kept), board_notes: num(m1.board_notes, null),
        fake_mic: m1.fake_mic === undefined || m1.fake_mic === null ? null : bool(m1.fake_mic),
        note_zh: str(m1.note_zh, ""), note_en: str(m1.note_en, "") },
      recorded: { exists: bool(rec.exists), stamp: str(rec.stamp, ""), key: str(rec.key, ""), bpm: num(rec.bpm, null),
        chords: readList(rec.chords), note: str(rec.note, ""), busy: bool(rec.busy), song: (rec.song && typeof rec.song === "object") ? rec.song : null },
      cat: { on: bool(cat.on), time_text: str(cat.time_text, ""), weather_text: str(cat.weather_text, ""),
        trial: readTrial(cat.trial) },
      oled: oled, oled_breathe: bool(r.oled_breathe),
      rgb: { r: clamp(num(rgb.r, 0), 0, 255), g: clamp(num(rgb.g, 0), 0, 255), b: clamp(num(rgb.b, 0), 0, 255),
        mode: (rgb.mode === "steady" || rgb.mode === "breathe") ? rgb.mode : "off" },
      audio: { engine: au.engine === "ready" ? "ready" : (au.engine === "not_available" ? "not_available" : null), note: str(au.note, ""),
        note_zh: str(au.note_zh, ""), note_en: str(au.note_en, ""), error: str(au.error, "") },
      log: arr(r.log).map(function (e) {
        e = obj(e);
        var cause = (e.cause === "board" || e.cause === "page" || e.cause === "server") ? e.cause : "server";
        return { t: e.t === undefined ? null : e.t, rev: num(e.rev, null), what_zh: str(e.what_zh, ""), what_en: str(e.what_en, ""), cause: cause,
          simulated: bool(e.simulated) };
      }).filter(function (e) { return e.what_zh || e.what_en; })
    };
  }

  function readSourceInfo(x) {
    if (!x || typeof x !== "object") return null;
    function lines(v) { return Array.isArray(v) ? v.map(function (l) { return str(l); }).filter(Boolean) : (typeof v === "string" && v ? [v] : []); }
    return { id: str(x.id, ""), kind: str(x.kind, ""), title: str(x.title, ""), title_zh: str(x.title_zh, ""), title_en: str(x.title_en, ""),
      artist: str(x.artist, ""), origin: str(x.origin, ""), notes_zh: lines(x.notes_zh), notes_en: lines(x.notes_en) };
  }
  function readTrial(x) {
    if (!x || typeof x !== "object") return null;
    return { what: str(x.what, ""), ok: x.ok === undefined ? null : bool(x.ok), count: num(x.count, null), threshold: num(x.threshold, null),
      bloom_ready: bool(x.bloom_ready), mode: str(x.mode, ""), error: str(x.error, "") };
  }
  // what the board itself reports it shows (FW's board_state through S): null when it has not reported
  function readReadback(rb) {
    if (!rb || typeof rb !== "object") return null;
    var lines = Array.isArray(rb.screen_lines) ? rb.screen_lines.slice(0, 4).map(function (l) { return str(l); }) : null;
    function rgb3(x) { return Array.isArray(x) && x.length >= 3 ? x.slice(0, 3).map(function (v) { return clamp(num(v, 0), 0, 255); }) : null; }
    return { screen_lines: lines, screen_source: str(rb.screen_source, ""), oled_hw: rb.oled_hw === undefined || rb.oled_hw === null ? null : bool(rb.oled_hw),
      screen_breathe: bool(rb.screen_breathe), rgb_shown: rgb3(rb.rgb_shown), rgb_target: rgb3(rb.rgb_target), rgb_mode: str(rb.rgb_mode, ""),
      text_crc_ok: rb.text_crc_ok === undefined ? null : bool(rb.text_crc_ok) };
  }

  function stepItem(x) {
    if (x === null || x === undefined) return null;
    if (typeof x === "string") return { id: x, label_zh: "", label_en: "", recipe: null, aligned: null, kind: "", timebase: null, vocal: null };
    if (typeof x !== "object") return null;
    var id = str(x.id, "") || str(x.accompaniment, "") || str(x.vocal, "") || str(x.timebase, "");
    if (!id && x.accompaniment === null) id = "none";
    if (!id) return null;
    return { id: id, label_zh: str(x.label_zh, ""), label_en: str(x.label_en, ""), timebase: str(x.timebase, null), vocal: str(x.vocal, null),
      recipe: (x.recipe && typeof x.recipe === "object") ? x.recipe : null,
      aligned: x.aligned === undefined ? null : x.aligned !== false, kind: str(x.kind, "") };
  }

  // ------------------------------------------------------------------ api
  function makeApi(g) {
    function hasFetch() { return typeof g.fetch === "function"; }
    function parse(r) {
      return r.text().then(function (t) {
        var j = null;
        try { j = t ? JSON.parse(t) : null; } catch (e) { j = null; }
        if (!r.ok) { var e = new Error((j && j.error) ? String(j.error) : ("HTTP " + r.status)); e.status = r.status; e.body = j; throw e; }
        if (j === null) throw new Error("not JSON");
        return j;
      });
    }
    // get(path, {timeoutMs, signal}) — the timeout aborts the request itself (when AbortController exists)
    function get(path, o) {
      o = o || {};
      if (!hasFetch()) return Promise.reject(new Error("no fetch"));
      var AC = g.AbortController, ctl = AC ? new AC() : null, timer = null, timedOut = false;
      var ext = o.signal;
      if (ext && ctl) {
        if (ext.aborted) ctl.abort();
        else if (ext.addEventListener) ext.addEventListener("abort", function () { ctl.abort(); });
      }
      var init = { cache: "no-store" };
      if (ctl) init.signal = ctl.signal;
      var p = Promise.resolve(g.fetch(path, init)).then(parse);
      if (!o.timeoutMs) return p;
      var setT = o.setTimeout || g.setTimeout, clearT = o.clearTimeout || g.clearTimeout;
      return new Promise(function (res, rej) {
        timer = setT(function () { timedOut = true; if (ctl) ctl.abort(); var e = new Error("timeout"); e.timeout = true; rej(e); }, o.timeoutMs);
        p.then(function (v) { clearT(timer); if (!timedOut) res(v); }, function (e) { clearT(timer); if (!timedOut) rej(e); });
      });
    }
    function getText(path) {
      if (!hasFetch()) return Promise.reject(new Error("no fetch"));
      return Promise.resolve(g.fetch(path, { cache: "no-store" })).then(function (r) {
        return r.text().then(function (t) {
          if (!r.ok) { var j = null; try { j = JSON.parse(t); } catch (e) { j = null; } throw new Error((j && j.error) ? String(j.error) : ("HTTP " + r.status)); }
          // the list may come as plain text or as JSON {text: "..."}
          var s = String(t || "");
          if (/^\s*[{[]/.test(s)) { try { var jj = JSON.parse(s); if (jj && typeof jj.text === "string") return jj.text; if (typeof jj === "string") return jj; } catch (e) { /* plain */ } }
          return s;
        });
      });
    }
    function post(path, body, o) {
      o = o || {};
      if (!hasFetch()) return Promise.reject(new Error("no fetch"));
      var init = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) };
      if (o.keepalive) init.keepalive = true;
      return Promise.resolve(g.fetch(path, init)).then(parse);
    }
    return { get: get, getText: getText, post: post };
  }

  // ------------------------------------------------------------------ long poll
  // opts: fetch(since, wait) -> Promise<raw state> (since === null: answer at once), onState(raw, info),
  //       onError(err, info), setTimeout, clearTimeout, now, wait() -> seconds, minGapMs
  // info: {restarted, first, errors, quick}
  var BACKOFF = [1000, 2000, 4000, 8000, 15000];
  function makePoller(o) {
    var setT = o.setTimeout, clearT = o.clearTimeout, now = o.now || function () { return Date.now(); };
    var minGap = num(o.minGapMs, 250);
    var running = false, timer = null, inflight = null, gen = 0;
    var rev = null, errors = 0, fresh = true, lastStart = -1e12;
    function waitS() { var w = o.wait ? o.wait() : 20; return clamp(num(w, 20), 0, 20); }
    function schedule(ms) {
      if (!running) return;
      if (timer !== null) clearT(timer);
      timer = setT(function () { timer = null; once(); }, Math.max(0, ms));
    }
    function once() {
      if (!running || inflight) return;
      var my = ++gen;
      var since = fresh ? null : rev, w = fresh ? 0 : waitS();
      var t0 = now();
      lastStart = t0;
      inflight = { gen: my };
      Promise.resolve().then(function () { return o.fetch(since, w); }).then(function (raw) {
        if (my !== gen) return;               // stopped (pagehide) or superseded: ignore
        inflight = null;
        var r = raw && typeof raw === "object" ? num(raw.rev, null) : null;
        // a rev lower than the last one seen: the server restarted (also after an error, when since is not sent)
        var restarted = rev !== null && r !== null && r < rev;
        var first = fresh;
        var changed = r === null || r !== rev || first;
        if (r !== null) rev = r;
        var hadErrors = errors;
        errors = 0; fresh = false;
        try { o.onState(raw, { restarted: restarted, first: first, recovered: hadErrors > 0, changed: changed }); } catch (e) { if (o.onListenerError) o.onListenerError(e); }
        // no spin: an answer that came back fast without anything new waits a while before asking again
        var took = now() - t0;
        var gap = (!changed && took < 1000 && w > 0) ? 1000 : minGap;
        schedule(Math.max(0, gap - Math.min(gap, took)));
      }, function (err) {
        if (my !== gen) return;
        inflight = null;
        errors++;
        fresh = true;                         // after an error, ask for the full state at once
        var delay = BACKOFF[Math.min(BACKOFF.length - 1, errors - 1)];
        try { if (o.onError) o.onError(err, { errors: errors, retry_ms: delay }); } catch (e) { if (o.onListenerError) o.onListenerError(e); }
        schedule(delay);
      });
    }
    function start() { if (running) return; running = true; fresh = true; schedule(0); }
    function stop() {
      running = false; gen++;
      if (timer !== null) { clearT(timer); timer = null; }
      if (inflight && o.abort) { try { o.abort(); } catch (e) { /* gone */ } }
      inflight = null;
    }
    // ask again now (tab visible again while backing off)
    function kick() { if (running && !inflight && timer !== null) schedule(0); }
    return { start: start, stop: stop, kick: kick, rev: function () { return rev; }, errors: function () { return errors; },
      running: function () { return running; }, inflight: function () { return !!inflight; } };
  }

  // ------------------------------------------------------------------ pending marks
  // add(key, {match(state) -> bool | null, rev0, timeoutMs}) after a click; posted(key, ok, err) when the POST
  // answers; observe(state) on every state from the poll. status(key) -> null | "pending" | "unconfirmed" | "failed"
  function makePending(o) {
    o = o || {};
    var setT = o.setTimeout, clearT = o.clearTimeout, onChange = o.onChange || function () {};
    var onConfirm = o.onConfirm || function () {};
    var TIMEOUT = num(o.timeoutMs, 6000), SHOW = num(o.showMs, 8000);
    var items = {}, last = null;
    function clearTimer(it) { if (it && it.timer !== null && it.timer !== undefined) { clearT(it.timer); it.timer = null; } }
    function add(key, spec) {
      spec = spec || {};
      clearTimer(items[key]);
      var it = { key: key, status: "pending", match: spec.match || null, rev0: spec.rev0 === undefined ? null : spec.rev0,
        posted: false, err: null, timer: null, n: (items[key] && items[key].status === "pending") ? items[key].n + 1 : 1, data: spec.data };
      items[key] = it;
      it.timer = setT(function () {
        if (items[key] !== it || it.status !== "pending") return;
        it.status = "unconfirmed";
        it.timer = setT(function () { if (items[key] === it) { delete items[key]; onChange(key, null); } }, SHOW);
        onChange(key, "unconfirmed");
      }, num(spec.timeoutMs, TIMEOUT));
      onChange(key, "pending");
      return it;
    }
    function posted(key, ok, err, reply) {
      var it = items[key];
      if (!it || it.status !== "pending") return;
      if (!ok) {
        clearTimer(it);
        it.status = "failed"; it.err = err ? String(err.message || err) : "?";
        it.kind = (err && err.status) ? "http" : "network";
        it.timer = setT(function () { if (items[key] === it) { delete items[key]; onChange(key, null); } }, SHOW);
        onChange(key, "failed");
        return;
      }
      it.posted = true;
      if (reply && typeof reply === "object" && reply.rev !== undefined && it.revReply === undefined) it.revReply = num(reply.rev, null);
      // the poll may have brought the new state before this POST answered: look at it again
      if (last) observe(last);
    }
    function confirmed(it, s) {
      if (it.match) {
        var m = it.match(s, it);
        if (m === true) return true;
        if (m === false) return false;
        if (m && typeof m === "object" && m.failed) return m;
      }
      // fallback: a newer state than the one shown at the click, after the POST was answered
      return it.posted && s.rev !== null && it.rev0 !== null && s.rev > it.rev0 && (it.revReply === undefined || it.revReply === null || s.rev >= it.revReply);
    }
    function observe(s) {
      last = s;
      Object.keys(items).forEach(function (k) {
        var it = items[k];
        if (it.status !== "pending") return;
        var ok = false;
        try { ok = confirmed(it, s); } catch (e) { ok = false; }
        if (ok && typeof ok === "object") {          // the state says it failed: show why, like a failed POST
          clearTimer(it);
          it.status = "failed"; it.err = String(ok.failed); it.kind = "state";
          it.timer = setT(function () { if (items[k] === it) { delete items[k]; onChange(k, null); } }, SHOW * 2);
          onChange(k, "failed");
        } else if (ok) { clearTimer(it); delete items[k]; onConfirm(k, it.data, s); onChange(k, null); }
      });
    }
    function status(key) { return items[key] ? items[key].status : null; }
    function error(key) { return items[key] ? items[key].err : null; }
    function keys() { return Object.keys(items); }
    function count(key) { return items[key] ? items[key].n : 0; }
    function data(key) { return items[key] ? items[key].data : undefined; }
    function failKind(key) { return items[key] ? items[key].kind || null : null; }
    return { add: add, posted: posted, observe: observe, status: status, error: error, keys: keys, count: count, data: data, failKind: failKind };
  }

  // ------------------------------------------------------------------ flaw notes
  // opts: save(card, body, keepalive) -> Promise, storage (localStorage-like or null), setTimeout, clearTimeout,
  //       onStatus(card, status, err) with status "saving" | "saved" | "failed" | "draft" | "idle", debounceMs,
  //       labels(card, checks) -> {name: words} sent with the checks (the server's text list prints them).
  // A save sends only what this page changed since its last successful save (the server merges checks and
  // replaces the text only when it is sent), so a second, stale tab does not overwrite the other's notes.
  var DRAFT_KEY = "duet_verify_notes_v1";
  var RETRY = [3000, 6000, 12000, 30000];
  function makeNotes(o) {
    var setT = o.setTimeout, clearT = o.clearTimeout, onStatus = o.onStatus || function () {};
    var DEB = num(o.debounceMs, 700);
    var cards = {};
    function card(c) {
      if (!cards[c]) cards[c] = { checks: {}, text: "", pend: {}, pendText: false, inflight: null, again: false, timer: null, fails: 0, status: "idle", err: null };
      return cards[c];
    }
    function dirty(k) { return k.pendText || Object.keys(k.pend).length > 0; }
    function readDrafts() {
      if (!o.storage) return {};
      try { var s = o.storage.getItem(DRAFT_KEY); var j = s ? JSON.parse(s) : {}; return (j && typeof j === "object") ? j : {}; } catch (e) { return {}; }
    }
    function writeDrafts() {
      if (!o.storage) return;
      var out = {};
      Object.keys(cards).forEach(function (c) { var k = cards[c]; if (dirty(k)) out[c] = { checks: k.checks, text: k.text, pend: Object.keys(k.pend), pendText: k.pendText }; });
      try { if (Object.keys(out).length) o.storage.setItem(DRAFT_KEY, JSON.stringify(out)); else o.storage.removeItem(DRAFT_KEY); } catch (e) { /* private mode */ }
    }
    function setStatus(c, s, err) { var k = card(c); k.status = s; k.err = err || null; onStatus(c, s, k.err); }
    function schedule(c, ms) {
      var k = card(c);
      if (k.timer !== null) clearT(k.timer);
      k.timer = setT(function () { k.timer = null; flush(c); }, ms);
    }
    function edit(c, patch, immediate) {
      var k = card(c);
      if (patch.checks) Object.keys(patch.checks).forEach(function (n) {
        var v = patch.checks[n];
        k.checks[n] = (v === undefined) ? null : v;     // false / null are sent too: the server merges checks
        k.pend[n] = true;
      });
      if (typeof patch.text === "string") { k.text = patch.text; k.pendText = true; }
      writeDrafts();
      setStatus(c, "draft");
      schedule(c, immediate ? 150 : DEB);
    }
    function flush(c, keepalive) {
      var k = card(c);
      if (!dirty(k)) return Promise.resolve(true);
      if (k.timer !== null) { clearT(k.timer); k.timer = null; }
      if (k.inflight) { k.again = true; return k.inflight; }
      var body = { card: c }, sentChecks = {};
      Object.keys(k.pend).forEach(function (n) { sentChecks[n] = k.checks[n] === undefined ? null : k.checks[n]; });
      if (Object.keys(sentChecks).length) body.checks = copyChecks(sentChecks);
      var sentText = k.text;
      if (k.pendText) body.text = sentText;
      if (o.labels && body.checks) { var lb = o.labels(c, body.checks); if (lb && Object.keys(lb).length) body.labels = lb; }
      setStatus(c, "saving");
      var p = Promise.resolve().then(function () { return o.save(c, body, !!keepalive); }).then(function () {
        k.inflight = null; k.fails = 0;
        Object.keys(sentChecks).forEach(function (n) { if (k.checks[n] === sentChecks[n]) delete k.pend[n]; });
        if (body.text !== undefined && k.text === sentText) k.pendText = false;
        writeDrafts();
        if (!dirty(k)) setStatus(c, "saved");
        else schedule(c, 50);                 // changed during the save: save the newer value too
        k.again = false;
        return true;
      }, function (e) {
        k.inflight = null; k.fails++; k.again = false;
        setStatus(c, "failed", String(e && e.message || e));
        schedule(c, RETRY[Math.min(RETRY.length - 1, k.fails - 1)]);
        return false;
      });
      k.inflight = p;
      return p;
    }
    function flushAll(keepalive) {
      return Promise.all(Object.keys(cards).map(function (c) { return flush(c, keepalive); }));
    }
    function copyChecks(ch) { var o2 = {}; Object.keys(ch).forEach(function (n) { o2[n] = ch[n]; }); return o2; }
    // server answer from GET /api/verify/notes: {cards:{m1:{checks,text}}} or {notes:{...}} or {m1:{...}} or a list
    function readServer(j) {
      var out = {};
      if (!j || typeof j !== "object") return out;
      var src = j.cards || j.notes || j;
      if (Array.isArray(src)) src.forEach(function (n) { if (n && n.card) out[String(n.card)] = n; });
      else Object.keys(src).forEach(function (c) { var n = src[c]; if (n && typeof n === "object" && !Array.isArray(n) && (n.checks || n.text !== undefined)) out[c] = n; });
      return out;
    }
    // Adopt the server's notes for every card that has no unsaved local edit; local drafts win and are saved.
    // Returns the cards whose shown value should be refreshed.
    function load(j) {
      var srv = readServer(j), changed = [];
      Object.keys(srv).forEach(function (c) {
        var k = card(c);
        if (dirty(k) || k.inflight) return;
        var n = srv[c];
        k.checks = {};
        var ch = obj(n.checks);
        Object.keys(ch).forEach(function (x) { if (ch[x] !== undefined) k.checks[x] = ch[x]; });
        k.text = str(n.text, "");
        changed.push(c);
      });
      return changed;
    }
    function restoreDrafts() {
      var d = readDrafts(), out = [];
      Object.keys(d).forEach(function (c) {
        var n = d[c] || {};
        var k = card(c);
        k.checks = obj(n.checks); k.text = str(n.text, "");
        var names = Array.isArray(n.pend) ? n.pend : Object.keys(k.checks);
        names.forEach(function (x) { k.pend[String(x)] = true; });
        k.pendText = n.pendText === undefined ? true : !!n.pendText;
        if (!dirty(k)) return;
        out.push(c);
        setStatus(c, "draft");
        schedule(c, 300);
      });
      return out;
    }
    function get(c) { var k = card(c); return { checks: copyChecks(k.checks), text: k.text, dirty: dirty(k), status: k.status, err: k.err }; }
    function anyUnsaved() { return Object.keys(cards).some(function (c) { return dirty(cards[c]); }); }
    return { edit: edit, flush: flush, flushAll: flushAll, load: load, restoreDrafts: restoreDrafts, get: get, anyUnsaved: anyUnsaved, DRAFT_KEY: DRAFT_KEY };
  }

  // ------------------------------------------------------------------ small formatting
  function pad2(n) { return (n < 10 ? "0" : "") + n; }
  function fmtClock(t) {
    // t: seconds since epoch, ms since epoch, an ISO string, or "HH:MM:SS"
    if (t === null || t === undefined || t === "") return "";
    if (typeof t === "string" && /^\d{1,2}:\d{2}(:\d{2})?$/.test(t)) return t;
    var d = null;
    if (typeof t === "number" && isFinite(t)) d = new Date(t > 1e11 ? t : t * 1000);
    else if (typeof t === "string") { var x = Date.parse(t); if (x === x) d = new Date(x); }
    if (!d || !(d.getTime() === d.getTime())) return "";
    return pad2(d.getHours()) + ":" + pad2(d.getMinutes()) + ":" + pad2(d.getSeconds());
  }
  function tValue(t) {
    if (typeof t === "number" && isFinite(t)) return t > 1e11 ? t / 1000 : t;
    if (typeof t === "string") { var x = Date.parse(t); if (x === x) return x / 1000; }
    return null;
  }
  // newest first: by rev when every line has one, else by time when every time parses, else as the server sent it
  function logNewestFirst(log) {
    var L = arr(log).slice();
    if (L.length && L.every(function (e) { return typeof e.rev === "number" && isFinite(e.rev); })) {
      return L.map(function (e, i) { return [e, i]; }).sort(function (a, b) { return (b[0].rev - a[0].rev) || (a[1] - b[1]); }).map(function (x) { return x[0]; });
    }
    var vals = L.map(function (e) { return tValue(e.t); });
    if (L.length && vals.every(function (v) { return v !== null; })) {
      var idx = L.map(function (e, i) { return i; });
      idx.sort(function (a, b) { return (vals[b] - vals[a]) || (b - a); });
      return idx.map(function (i) { return L[i]; });
    }
    return L;
  }
  function fmtTime(s) {
    s = Math.max(0, Math.floor(num(s, 0)));
    return Math.floor(s / 60) + ":" + pad2(s % 60);
  }
  // level: dBFS (<= 0) or a fraction 0..1 -> {frac, db}
  function level(x) {
    x = num(x, null);
    if (x === null) return null;
    if (x <= 0) return { frac: clamp((x + 60) / 60, 0, 1), db: Math.round(x) };
    if (x <= 1) return { frac: x, db: x > 0 ? Math.round(20 * Math.log(x) / Math.LN10) : null };
    return { frac: clamp(x / 100, 0, 1), db: null };
  }
  function isSimTarget(t) { return typeof t === "string" && /^sim/.test(t); }

  var core = {
    arr: arr, num: num, str: str, obj: obj, clamp: clamp, readState: readState, stepItem: stepItem, readCaps: readCaps,
    makeApi: makeApi, makePoller: makePoller, makePending: makePending, makeNotes: makeNotes,
    fmtClock: fmtClock, fmtTime: fmtTime, logNewestFirst: logNewestFirst, level: level, midiName: midiName,
    isSimTarget: isSimTarget, CAPS: CAPS, BACKOFF: BACKOFF
  };
  DuetV.core = core;
  if (typeof module !== "undefined" && module.exports) module.exports = core;
})(typeof window !== "undefined" ? window : globalThis);
