/* Duet /verify page: window.DuetV.ui — the test bench (VERIFY_CONTRACT section 7).
 *
 * The page keeps no state of its own about module, source, recipe or position: it draws what
 * GET /api/verify/state returns (a long poll, since / wait) and posts gestures and intents. A page click shows a
 * pending mark until a state from the poll confirms it (or says "not confirmed" / "not sent"); nothing is changed
 * on screen before the server says so.
 *
 * What the page does keep, on purpose:
 *   - the volume slider's thumb: written only by the owner's own input, never by a poll (the board's reported
 *     volume is shown next to it in words);
 *   - the transpose / tempo sliders of Module 1 (parameters of the next replay request);
 *   - "this Mac may sound" (macArmed): sound only after a press in this tab; another tab taking over stops it;
 *   - the flaw notes while typed: a local draft (browser storage) until the server says saved.
 *
 * Mac output reuses /product's engine (DuetP.audio, DuetP.core; read only). The engine follows the server's
 * source / recipe / play state; this tab reports its position to POST /api/verify/now about once a second.
 *
 * Under Node nothing starts by itself: tests call DuetV.ui.make(env).init().
 */
(function (root) {
  "use strict";
  var DuetV = root.DuetV = root.DuetV || {};

  var IDS = [
    "top", "srv-line", "lang-group", "lang-zh", "lang-en",
    "conn-line", "conn-detail", "conn-host", "conn-gesture", "conn-auto", "conn-sim", "conn-none", "conn-st",
    "out-sw", "out-st", "out-note", "mac-arm", "mac-note",
    "src-sw", "src-st", "src-note", "play", "play-state", "play-time", "pos-bar", "pos-fill", "play-st", "recipe-line",
    "vol", "vol-num", "vol-note", "vol-st", "hint-bar", "hint-text", "hint-arm", "hint-vol", "m1-vol", "m1-vol-num", "m1-vol-note", "m1-vol-st", "spk-line", "engine-line",
    "card-m1", "m1-here", "m1-state", "m1-meter", "m1-level", "m1-notes", "m1-harm", "g-single", "g-single-st",
    "m1-tr", "m1-tr-num", "m1-te", "m1-te-num", "m1-replay", "m1-replay-why", "m1-replay-st", "m1-last",
    "m1-send", "m1-send-why", "m1-send-st",
    "card-m2", "m2-here", "m2-state", "m2-steps", "m2-steps-note", "m2-st", "g-double", "g-double-st",
    "card-m3", "m3-here", "m3-state", "m3-na", "m3-steps", "m3-steps-note", "m3-st", "m3-tb-wrap", "m3-tb-sw", "m3-tb-st",
    "g-triple", "g-triple-st",
    "card-cat", "cat-here", "cat-state", "cat-time", "cat-weather", "oled", "cat-breathe", "cat-readback", "cat-trial", "rgb-dot", "rgb-text", "cat-note", "cat-slow",
    "cat-stop", "cat-st", "cat-link", "g-long", "g-long-st",
    "log-list", "log-empty", "copy-btn", "copy-msg", "copy-box", "copy-box-label"
  ];
  var CARDS = ["top", "m1", "m2", "m3", "cat"];
  var WAIT_S = 20, WAIT_STREAM_S = 1, WAIT_HINT_S = 2, WAIT_PLAYING_S = 5, NOW_MS = 1000, TICK_MS = 500, REPEAT_GUARD_MS = 300, VOL_DEBOUNCE_MS = 150;

  function make(env) {
    var doc = env.document, win = env.window || {};
    var vc = env.vcore, text = env.text, pc = env.pcore || null, audio = env.audio || null;
    var api = env.api || vc.makeApi(win);
    var nowMs = env.now || function () { return Date.now(); };
    var setT = env.setTimeout || setTimeout, clearT = env.clearTimeout || clearTimeout;
    var setI = env.setInterval || setInterval;
    var nav = env.navigator || win.navigator || {};
    var storage = env.storage === undefined ? safeStorage(win) : env.storage;
    var TAB = "t" + Math.floor(nowMs() % 1e9).toString(36) + Math.floor(Math.random() * 1e6).toString(36);
    var EL = {}, missing = [];

    var S = {
      lang: text.langFromSearch(env.location ? env.location.search : ""),
      raw: null, st: null, gotAt: 0, srvErr: null, srvRetryMs: 0, restarted: false, noVerify: null,
      songs: {}, songLoading: {}, recSong: null, recKey: null,
      macArmed: false, macOther: false, macErr: null,
      eng: { song: null, tb: null, tbObj: null, rkey: null, playing: false },
      connMsg: null, volLocal: 0, volDragging: false, volTimer: null,
      lastClick: {}, copyText: null, selfChecked: false, notesErr: null, notesAt: 0,
      oledKey: null, logKey: null, timers: {}, aborter: null, errCount: 0
    };

    function t(k, v) { return text.t(k, v, S.lang); }
    function L(item) {
      if (!item) return "";
      var v = item["label_" + S.lang];
      return String(v || item.label_zh || item.label_en || item.title || item.id || "");
    }
    function mk(tag, cls, txt) { var e = doc.createElement(tag); if (cls) e.className = cls; if (txt !== undefined && txt !== null) e.textContent = String(txt); return e; }
    function clear(el) { if (!el) return; while (el.firstChild) el.removeChild(el.firstChild); }
    function setText(id, s) { var e = EL[id]; s = s === undefined || s === null ? "" : String(s); if (e && e.textContent !== s) e.textContent = s; }
    function show(id, on) { var e = EL[id]; if (e && e.hidden !== !on) e.hidden = !on; }
    function setAttr(id, k, v) { var e = EL[id]; if (e && e.getAttribute(k) !== String(v)) e.setAttribute(k, String(v)); }
    function setDisabled(id, d) { var e = EL[id]; if (e && e.disabled !== !!d) e.disabled = !!d; }
    function setWidth(id, frac) { var e = EL[id]; if (!e) return; var w = Math.round(vc.clamp(frac, 0, 1) * 1000) / 10 + "%"; if (e.style.width !== w) e.style.width = w; }
    function errMsg(e) { return String(e && e.message || e || "?"); }
    function active() { return doc.activeElement || null; }

    // ---------------------------------------------------------------- init
    function init() {
      IDS.forEach(function (id) { var e = doc.getElementById(id); if (e) EL[id] = e; else missing.push(id); });
      if (EL.vol) S.volLocal = vc.num(EL.vol.value, 0);
      if (EL["m1-vol"]) S.m1VolLocal = vc.num(EL["m1-vol"].value, 20);
      applyStatic();
      bind();
      initNotes();
      startPoll();
      S.timers.now = setI(reportNow, NOW_MS);
      S.timers.tick = setI(function () { if (!doc.hidden) { renderTransport(); renderMac(); } }, TICK_MS);
      setT(writeSelfCheck, 3000);
      return ui;
    }

    function applyStatic() {
      doc.title = t("doc_title");
      if (doc.documentElement) doc.documentElement.lang = S.lang === "en" ? "en" : "zh-CN";
      var nodes = doc.querySelectorAll ? doc.querySelectorAll("[data-t]") : [];
      for (var i = 0; i < nodes.length; i++) nodes[i].textContent = t(nodes[i].getAttribute("data-t"));
      var ph = doc.querySelectorAll ? doc.querySelectorAll("[data-tph]") : [];
      for (var j = 0; j < ph.length; j++) ph[j].setAttribute("placeholder", t(ph[j].getAttribute("data-tph")));
      setAttr("lang-group", "aria-label", t("lang_group"));
      setAttr("lang-zh", "aria-pressed", S.lang === "zh" ? "true" : "false");
      setAttr("lang-en", "aria-pressed", S.lang === "en" ? "true" : "false");
      setAttr("pos-bar", "aria-label", t("bar_label"));
      setAttr("oled", "aria-label", t("oled_k"));
      S.oledKey = null; S.logKey = null;
      renderAll();
      CARDS.forEach(renderNoteStatus);
    }

    // ---------------------------------------------------------------- events
    function on(id, ev, f) { var e = EL[id]; if (e && e.addEventListener) e.addEventListener(ev, f); }
    // a click that repeats within 300 ms on the same control is a key repeat or a bounce, not a new intent
    function guard(id) {
      var n = nowMs();
      if (S.lastClick[id] !== undefined && n - S.lastClick[id] < REPEAT_GUARD_MS) return false;
      S.lastClick[id] = n;
      return true;
    }
    function bind() {
      on("lang-zh", "click", function () { setLang("zh"); });
      on("lang-en", "click", function () { setLang("en"); });
      on("conn-auto", "click", function () { if (guard("conn-auto")) connect("auto"); });
      on("conn-sim", "click", function () { if (guard("conn-sim")) connect("sim-live"); });
      on("conn-none", "click", function () { if (guard("conn-none")) connect("none"); });
      ["single", "double", "triple", "long"].forEach(function (g) {
        on("g-" + g, "click", function () { if (guard("g-" + g)) gesture(g); });
      });
      on("play", "click", function () {
        if (!guard("play") || !S.st) return;
        var want = !S.st.playing;
        intent("play", { play: want }, function (s) { return s.playing === want; }, want ? "play" : "pause");
      });
      on("pos-bar", "click", function (ev) {
        var r = EL["pos-bar"].getBoundingClientRect ? EL["pos-bar"].getBoundingClientRect() : null;
        var d = duration();
        if (!r || !r.width || !d) return;
        seekTo(vc.clamp((ev.clientX - r.left) / r.width, 0, 1) * d);
      });
      on("pos-bar", "keydown", function (ev) {
        var step = ev.key === "ArrowRight" ? 5 : (ev.key === "ArrowLeft" ? -5 : 0);
        if (!step) return;
        if (ev.preventDefault) ev.preventDefault();
        if (!guard("pos-key")) return;
        seekTo(Math.max(0, position() + step));
      });
      on("mac-arm", "click", function () { if (guard("mac-arm")) toggleMac(); });
      // the hint bar's action: only ever switches sound ON (never toggles it off)
      on("hint-arm", "click", function () { if (guard("hint-arm") && !S.macArmed) toggleMac(); });
      on("hint-vol", "click", function () {
        var v = EL.vol;
        if (v && v.scrollIntoView) { try { v.scrollIntoView({ block: "center" }); } catch (e) { v.scrollIntoView(); } }
        if (v && v.focus) v.focus();
      });
      // the board's own take volume: the same rule as the stream volume (only the owner moves the thumb)
      on("m1-vol", "input", function () { S.m1VolLocal = vc.num(EL["m1-vol"].value, 0); S.m1VolDragging = true; renderM1Volume(); });
      on("m1-vol", "change", function () {
        S.m1VolLocal = vc.num(EL["m1-vol"].value, 0); S.m1VolDragging = false;
        if (S.m1VolTimer) clearT(S.m1VolTimer);
        S.m1VolTimer = setT(function () {
          S.m1VolTimer = null;
          var v = S.m1VolLocal;
          intent("m1-vol", { m1: { volume: v } }, function (s) { return s.m1.volume === v; }, v);
        }, VOL_DEBOUNCE_MS);
        renderM1Volume();
      });
      // volume: the thumb is the owner's; a poll never writes .value
      on("vol", "input", function () { S.volLocal = vc.num(EL.vol.value, 0); S.volDragging = true; renderVolume(); });
      on("vol", "change", function () {
        S.volLocal = vc.num(EL.vol.value, 0); S.volDragging = false;
        if (S.volTimer !== null) clearT(S.volTimer);
        S.volTimer = setT(function () {
          S.volTimer = null;
          var v = S.volLocal;
          intent("vol", { spk_gain: v }, function (s) { return s.board.spk.gain === v; }, v);
        }, VOL_DEBOUNCE_MS);
        renderVolume();
      });
      on("m1-tr", "input", renderM1Sliders);
      on("m1-te", "input", renderM1Sliders);
      on("m1-tr", "change", renderM1Sliders);
      on("m1-te", "change", renderM1Sliders);
      on("m1-replay", "click", function () {
        if (!guard("m1-replay")) return;
        intent("m1-replay", { m1: { transpose: vc.num(EL["m1-tr"].value, 0), tempo: vc.num(EL["m1-te"].value, 100), replay: true } }, null);
      });
      on("m1-send", "click", function () {
        if (!guard("m1-send")) return;
        var r0 = rev0(), stamp0 = S.st ? S.st.recorded.stamp : "";
        intent("m1-send", { send_to_m2: true }, function (s, it) {
          // done: a NEW recorded melody (another stamp) is the source
          if (s.source === "recorded" && s.recorded.exists && !s.recorded.busy && s.rev > r0 && s.recorded.stamp !== stamp0) return true;
          if (!it.posted || s.recorded.busy || s.rev <= r0) return false;
          if (it.revReply !== undefined && it.revReply !== null && s.rev < it.revReply) return false;   // older than the answer
          // the server answered and is not working on it: it failed or refused; say why
          if (s.recorded.note) return { failed: s.recorded.note };
          if (!s.m1.can_send) return { failed: s.m1.can_send_why || t("m1_send_na") };
          return false;
        }, null, 60000);
      });
      on("cat-note", "click", function () { if (guard("cat-note")) intent("cat", { cat: { note: true } }, null, "note"); });
      on("cat-slow", "click", function () { if (guard("cat-slow")) intent("cat", { cat: { slow_start: true } }, null, "slow"); });
      on("cat-stop", "click", function () { if (guard("cat-stop")) intent("cat", { cat: { stop: true } }, null, "stop"); });
      on("copy-btn", "click", copyList);
      bindNotes();
      // pagehide: stop the long poll (abort it) and send unsaved notes with keepalive; pageshow (back from the
      // page cache): start again. visibilitychange: ask again at once when the tab comes back.
      if (win.addEventListener) {
        win.addEventListener("pagehide", function () {
          stopPoll();
          if (notes) notes.flushAll(true);
        });
        win.addEventListener("pageshow", function (ev) { if (ev && ev.persisted) startPoll(); });
      }
      if (doc.addEventListener) doc.addEventListener("visibilitychange", function () {
        if (doc.hidden) { if (notes) notes.flushAll(false); return; }
        if (S.poller) S.poller.kick();
        if (nowMs() - S.notesAt > 30000) loadNotes();
        renderAll();
      });
      // two tabs: only one may sound on the Mac
      try {
        var BC = env.BroadcastChannel !== undefined ? env.BroadcastChannel : win.BroadcastChannel;
        if (BC) {
          S.bc = new BC("duet-verify-mac");
          S.bc.onmessage = function (ev) {
            var m = ev && ev.data;
            if (m && m.type === "arm" && m.tab !== TAB && S.macArmed) { S.macArmed = false; S.macOther = true; syncEngine(); renderMac(); }
          };
        }
      } catch (e) { S.bc = null; }
    }

    function setLang(l) {
      S.lang = l === "en" ? "en" : "zh";
      try {
        if (env.history && env.history.replaceState && env.location) {
          var path = env.location.pathname || "/verify";
          env.history.replaceState(null, "", S.lang === "en" ? path + "?lang=en" : path);
        }
      } catch (e) { /* the switch still works */ }
      applyStatic();
    }

    // ---------------------------------------------------------------- long poll
    function stateUrl(since, wait) {
      return since === null ? "/api/verify/state" : "/api/verify/state?since=" + encodeURIComponent(since) + "&wait=" + wait;
    }
    function startPoll() {
      if (S.poller && S.poller.running()) return;
      S.poller = vc.makePoller({
        setTimeout: setT, clearTimeout: clearT, now: nowMs,
        wait: function () {
          // a stream that is open: ask often enough to see the buffer level move, even if the server does not
          // bump rev for it
          var s = S.st;
          if (s && s.output === "board" && s.board.spk.open) return WAIT_STREAM_S;
          // the server's hint can appear or go away without a new rev (it depends on time since the last armed
          // report): ask more often while a hint shows or something plays, so the bar follows within seconds
          if (s && s.hint) return WAIT_HINT_S;
          if (s && s.playing) return WAIT_PLAYING_S;
          return WAIT_S;
        },
        fetch: function (since, wait) {
          var AC = win.AbortController;
          S.aborter = AC ? new AC() : null;
          return api.get(stateUrl(since, wait), { timeoutMs: (wait + 10) * 1000, signal: S.aborter ? S.aborter.signal : null,
            setTimeout: setT, clearTimeout: clearT });
        },
        abort: function () { if (S.aborter) S.aborter.abort(); },
        onState: onState,
        onError: function (e, info) {
          S.srvErr = errMsg(e); S.srvRetryMs = info.retry_ms;
          S.noVerify = (e && e.status === 404) ? errMsg(e) : null;
          renderServer();
        },
        onListenerError: function (e) { clientLog("render error " + errMsg(e)); }
      });
      S.poller.start();
    }
    function stopPoll() { if (S.poller) S.poller.stop(); }

    function onState(raw, info) {
      S.raw = raw;
      S.st = vc.readState(raw);
      S.gotAt = nowMs();
      S.srvErr = null; S.noVerify = null;
      if (info.restarted) S.restarted = true;
      else if (info.changed && !info.first) S.restarted = false;
      pending.observe(S.st);
      syncEngine();
      renderAll();
    }

    // ---------------------------------------------------------------- posting
    // One pending mark per slot (the status line `<slot>-st`); the latest click of a slot wins.
    var pending = vc.makePending({
      setTimeout: setT, clearTimeout: clearT,
      onChange: function () { renderPending(); },
      onConfirm: function (slot, data, s) {
        // a seek the page asked for, now confirmed: the Mac engine jumps there too
        if (slot === "play" && data && typeof data === "object" && data.seek !== undefined) engineSeek(data.seek);
      }
    });
    function rev0() { return S.st ? S.st.rev : null; }
    function post(slot, path, body, match, data, timeoutMs) {
      pending.add(slot, { match: match, rev0: rev0(), data: data, timeoutMs: timeoutMs });
      return api.post(path, body).then(function (reply) {
        if (reply && reply.ok === false && reply.error) { pending.posted(slot, false, new Error(String(reply.error))); return reply; }
        pending.posted(slot, true, null, reply);
        return reply;
      }, function (e) { pending.posted(slot, false, e); throw e; });
    }
    function gesture(g) {
      post("g-" + g, "/api/verify/gesture", { gesture: g, simulated: true }, null, g).then(null, function () { /* shown */ });
    }
    function intent(slot, body, match, data, timeoutMs) {
      return post(slot, "/api/verify/intent", body, match, data, timeoutMs).then(null, function () { /* shown */ });
    }
    function connect(target) {
      // one connect at a time: a second click (a layout shift moved another button under the pointer, a key
      // press on a focused button) while the first is unanswered is not sent
      if (pending.status("conn") === "pending") { S.connBusy = true; renderPending(); return; }
      S.connBusy = false;
      S.connMsg = { key: "conn_sent" };
      renderConn();
      var match = target === "none" ? function (s) { return !s.board.connected; }
        : (target === "sim-live" ? function (s) { return (s.board.connected && s.board.simulator) ? true : null; }
          : function (s) { return s.board.connected ? true : null; });
      post("conn", "/api/verify/connect", { target: target }, match, target, 15000).then(function (reply) {
        S.connMsg = { reply: reply };
        if (target === "none" || target === "sim-live" || target === "auto") { /* volume starts at 0 on the board: nothing to do here */ }
        renderConn();
      }, function (e) { S.connMsg = { error: errMsg(e) }; renderConn(); });
    }
    function seekTo(sec) {
      sec = Math.round(Math.max(0, sec) * 10) / 10;
      intent("play", { seek_s: sec }, function (s) { return Math.abs(s.position_s - sec) < 2.5 ? true : null; }, { seek: sec });
    }
    function clientLog(line) {
      try { return api.post("/api/verify/clientlog", { line: String(line).slice(0, 2000) }).then(null, function () { /* best effort */ }); }
      catch (e) { return null; }
    }

    // ---------------------------------------------------------------- songs (for Mac output and labels)
    // GET /api/verify/song?id=<source> gives a bundle-shaped song with a url on every file (bundle songs and the
    // recorded take alike). Cached per source id; the recorded one also per stamp (a new take is a new song).
    function songKey(id) { return id === "recorded" && S.st ? "recorded|" + S.st.recorded.stamp : String(id); }
    function loadSong(id) {
      if (!pc || !id) return;
      var key = songKey(id);
      if (S.songs[key] || S.songLoading[key]) return;
      S.songLoading[key] = true;
      api.get("/api/verify/song?id=" + encodeURIComponent(id)).then(function (j) {
        delete S.songLoading[key];
        S.songs[key] = { song: pc.normSong(j, "", j && j.sr) };
        syncEngine(); renderAll();
      }, function (e) {
        delete S.songLoading[key];
        S.songs[key] = { error: errMsg(e) };
        renderAll();
        setT(function () { if (S.songs[key] && S.songs[key].error) { delete S.songs[key]; loadSong(id); } }, 30000);
      });
    }
    function songFor(id) {
      if (!id || !S.st) return null;
      var src = null;
      S.st.sources.forEach(function (x) { if (x.id === id) src = x; });
      var given = (src && src.song) || (id === "recorded" ? S.st.recorded.song : null);
      if (given && pc) {
        var gk = JSON.stringify(given);
        if (S.recKey !== gk) { S.recKey = gk; S.recSong = pc.normSong(given, given.stamp || "", given.sr); }
        return S.recSong;
      }
      var c = S.songs[songKey(id)];
      if (!c) { loadSong(id); return null; }
      return c.song || null;
    }
    function songError(id) { var c = S.st ? S.songs[songKey(id)] : null; return c && c.error ? c.error : null; }
    function tbFor(song, id) {
      if (!song) return null;
      return (pc && pc.findById(song.timebases, id)) || song.timebases[0] || null;
    }
    function anyLabel(song, role, id) {
      // a vocal / accompaniment label from any timebase of the song
      if (!song || id === null || id === undefined) return "";
      for (var i = 0; i < song.timebases.length; i++) {
        var list = role === "vocal" ? song.timebases[i].vocals : song.timebases[i].accompaniments;
        for (var j = 0; j < list.length; j++) if (list[j].id === id) return list[j];
      }
      return null;
    }

    // ---------------------------------------------------------------- Mac engine
    function engineOk() { return !!(audio && pc); }
    function toggleMac() {
      if (S.macArmed) { S.macArmed = false; syncEngine(); renderMac(); return; }
      if (!engineOk()) { S.macErr = "p_audio.js"; renderMac(); return; }
      // inside the click: the browser lets the context start now
      var p;
      try { p = audio.ensure(); } catch (e) { p = Promise.reject(e); }
      S.macArmed = true; S.macOther = false; S.macErr = null;
      try { if (S.bc) S.bc.postMessage({ type: "arm", tab: TAB }); } catch (e) { /* one tab only */ }
      Promise.resolve(p).then(function () { syncEngine(); renderMac(); }, function (e) { S.macErr = errMsg(e); S.macArmed = false; renderMac(); });
      syncEngine();
      renderMac();
    }
    function recipeKey(r) { return [r.vocal, r.acc, r.rain ? 1 : 0].join("|"); }
    function engineSeek(pos) {
      if (!engineOk() || !S.eng.song) return;
      audio.seek(Math.max(0, vc.num(pos, 0)));
    }
    function syncEngine() {
      if (!engineOk()) return;
      var s = S.st, E = S.eng;
      var want = S.macArmed && s && s.output === "mac";
      if (!want) {
        if (E.playing) { audio.pause(); E.playing = false; reportNow(true); }
        return;
      }
      var song = songFor(s.source), tb = tbFor(song, s.recipe.timebase);
      if (!song || !tb) {
        if (E.playing) { audio.pause(); E.playing = false; }
        return;
      }
      var r = { vocal: s.recipe.vocal, acc: s.recipe.accompaniment, rain: !!s.recipe.rain };
      var rk = recipeKey(r);
      var sk = songKey(s.source);                                            // a new take is a new song
      if (E.song !== sk) {
        audio.load(tb, { position: s.position_s, recipe: r });
        E.song = sk; E.tb = tb.id; E.tbObj = tb; E.rkey = rk;
      } else if (E.tb !== tb.id) {
        // only a running clock lets the engine map the position itself; while it waits for a decode (or is
        // paused) load() would start the new version at 0, so the page maps it
        if (audio.playing()) audio.load(tb, { recipe: r });
        else audio.load(tb, { position: pc.mapPosition(audio.position(), E.tbObj, tb), recipe: r });
        E.tb = tb.id; E.tbObj = tb; E.rkey = rk;
      } else if (E.rkey !== rk) {
        audio.setRecipe(r);
        E.rkey = rk;
      }
      if (s.playing && !E.playing) {
        audio.seek(s.position_s);                                              // start where the server says
        audio.play(); E.playing = true; reportNow(true);
      } else if (!s.playing && E.playing) {
        audio.pause(); E.playing = false; reportNow(true);
      }
    }
    // Every second while this tab plays; every 3 s while it is armed but paused (the server shows "Mac not armed"
    // when no report with armed:true came in 10 s). While paused it echoes the server's own position, so a seek
    // made elsewhere is never overwritten by this tab's stale clock.
    function reportNow(force) {
      if (!engineOk() || !S.macArmed || !S.st || S.st.output !== "mac") return;
      S.nowTick = (S.nowTick || 0) + 1;
      var playing = !!S.eng.playing && !!S.eng.song;
      if (!force && !playing && S.nowTick % 3 !== 0) return;
      var armed = !!audio.running();
      var body = { position_s: playing ? Math.round(audio.position() * 1000) / 1000 : S.st.position_s, playing: playing && !!audio.playing(),
        armed: armed, waiting: !!(audio.waiting && audio.waiting()),
        duration_s: vc.num(audio.duration(), 0), source: S.st.source, timebase: S.eng.tb, engine: audio.state(), tab: TAB };
      api.post("/api/verify/now", body).then(null, function () { /* the next report tries again */ });
    }

    // ---------------------------------------------------------------- render
    function renderAll() {
      renderServer(); renderConn(); renderOutput(); renderMac(); renderSource(); renderTransport(); renderVolume();
      renderM1(); renderM1Volume(); renderM2(); renderM3(); renderCat(); renderLog(); renderHint(); renderPending();
    }
    // the bar under the top bar: shown exactly while the server sends a hint, with the one action that fixes it
    function renderHint() {
      var h = S.st ? S.st.hint : null;
      show("hint-bar", !!h);
      if (!h) { show("hint-arm", false); show("hint-vol", false); return; }
      var why = h.why, line;
      if (why === "mac_not_armed") line = S.macArmed && engineOk() && audio.running() ? t("hint_mac_armed_wait") : t("hint_mac_not_armed");
      else if (why === "gain_zero") line = t("hint_gain_zero");
      else if (why === "muted_recording") line = t("hint_muted_recording");
      else line = h[S.lang] || h.zh || h.en || why;
      setText("hint-text", line);
      show("hint-arm", why === "mac_not_armed" && !S.macArmed);
      show("hint-vol", why === "gain_zero");
    }
    function renderM1Volume() {
      var s = S.st, m = s ? s.m1 : null;
      setText("m1-vol-num", String(S.m1VolLocal));
      var g = m ? m.volume : null, bv = m ? m.volume_board : null, lines = [];
      if (S.m1VolDragging) lines.push(t("vol_drag", { v: S.m1VolLocal }));
      else if (g !== null && pending.status("m1-vol") !== "pending" && g !== S.m1VolLocal) lines.push(t("m1_vol_differ", { v: S.m1VolLocal, g: g }));
      else if (g !== null) lines.push(t("m1_vol_srv", { g: g }));
      if (bv !== null && g !== null && bv !== g && s.board.connected) lines.push(t("m1_vol_board", { b: bv }));
      setText("m1-vol-note", lines.join(" "));
    }

    function renderServer() {
      var s = S.st;
      if (S.srvErr) {
        setText("srv-line", S.noVerify ? t("srv_no_verify", { e: S.noVerify }) : t("srv_down", { e: S.srvErr, s: Math.round(S.srvRetryMs / 1000) }));
      } else if (!s) setText("srv-line", t("srv_waiting"));
      else if (S.restarted) setText("srv-line", t("srv_restarted"));
      else setText("srv-line", s.rev === null ? "" : t("srv_ok", { rev: s.rev }));
    }

    function capWords(caps) {
      var known = caps.filter(function (c) { return vc.CAPS.indexOf(c) >= 0; }).map(function (c) { return t("cap_" + c); });
      var other = caps.filter(function (c) { return vc.CAPS.indexOf(c) < 0; });
      return known.concat(other).join(t("sep_list"));
    }
    function gestureWords(g) {
      if (!g) return t("last_g_none");
      var key = "g_" + g.gesture;
      var name = text.DICT[key] ? t(key) : g.gesture;
      var who = g.simulated === true || g.cause === "page" ? t("who_page") : (g.simulated === false || g.cause === "board" ? t("who_board") : "");
      var tt = g.t !== null ? vc.fmtClock(g.t) : "";
      var parts = [who, tt].filter(Boolean).join(t("sep_comma")) + (g.immediate ? t("g_immediate") : "");
      return t("last_g", { g: name, who: parts ? t("paren", { x: parts }) : "" });
    }
    function renderConn() {
      var s = S.st, b = s ? s.board : null;
      if (!b || !b.connected) {
        setText("conn-line", t("conn_line_none"));
        var why = b ? (b.error || b.reason) : "";
        setText("conn-detail", why && why !== "not connected yet" ? t("conn_reason", { r: why }) : "");
        setText("conn-host", "");
      } else {
        var sim = b.simulator;
        setText("conn-line", sim ? t("conn_line_sim") : t("conn_line_real", { port: b.port || b.target || t("conn_port_unknown") }));
        var bits = [];
        if (b.ver || b.fw) bits.push(t("conn_ver", { v: [b.fw, b.ver].filter(Boolean).join(" ") }));
        bits.push(b.cap.length ? t("conn_caps", { c: capWords(b.cap) }) : t("conn_caps_none"));
        if (sim && b.target) bits.push(b.target);
        if (b.missing.length) bits.push(t("conn_missing", { m: b.missing.join(", ") }));
        setText("conn-detail", bits.join(" · "));
        setText("conn-host", b.host_present === null ? "" : (b.host_present ? t("host_yes") : t("host_no")));
      }
      setText("conn-gesture", b && (b.connected || b.last_gesture) ? gestureWords(b.last_gesture) : "");
      var m = S.connMsg, line = "";
      if (m && m.error) line = t("conn_fail", { e: m.error });
      else if (m && m.reply) line = replyWords(m.reply);
      if (pending.status("conn") === null) setText("conn-st", line);
    }
    // what the connect answer says it found: {board_ports:[…], simulator_built} (S's shape)
    function foundWords(f) {
      if (!f || typeof f !== "object" || Array.isArray(f)) return "";
      var bits = [];
      if (Array.isArray(f.board_ports)) bits.push(f.board_ports.length ? t("conn_found_ports", { p: f.board_ports.map(String).join(", ") }) : t("conn_found_none"));
      if (f.simulator_built !== undefined) bits.push(t(f.simulator_built ? "conn_sim_built" : "conn_sim_missing"));
      return bits.join(t("sep_semi"));
    }
    function replyWords(r) {
      if (!r || typeof r !== "object") return "";
      if (r.error) return [t("conn_fail", { e: String(r.error) }), foundWords(r.found)].filter(Boolean).join(" ");
      var m = r["message_" + S.lang] || r["note_" + S.lang] || r.message || r.message_zh || r.note_zh || r.message_en || r.note_en;
      if (typeof m === "string" && m) return t("conn_reply", { m: m });
      var f = r.found;
      if (typeof f === "string" && f) return t("conn_reply", { m: f });
      if (Array.isArray(f) && f.length) return t("conn_reply", { m: f.map(function (x) { return typeof x === "string" ? x : (x && (x.port || x.target || x.name)) || ""; }).filter(Boolean).join(", ") });
      return foundWords(f);
    }

    function renderOutput() {
      var s = S.st;
      var avail = s ? s.outputs_available : [];
      var items = ["board", "mac"].map(function (o) {
        return { id: o, label: t(o === "board" ? "out_board" : "out_mac"), checked: !!s && s.output === o,
          disabled: !!s && avail.length > 0 && avail.indexOf(o) < 0 };
      });
      syncSeg(EL["out-sw"], items, function (id) {
        if (!guard("out-" + id)) return;
        intent("out", { output: id }, function (st) { return st.output === id || st.output_wanted === id; }, id);
      }, "out");
      var notes = [];
      if (!s || !s.output) notes.push(t("out_note_none"));
      else notes.push(t(s.output === "board" ? "out_note_board" : "out_note_mac"));
      if (s && avail.length && avail.indexOf("board") < 0) {
        notes.push(t("out_board_na"));
        if (s.output_board_why) notes.push(t("conn_reason", { r: s.output_board_why }));
      }
      if (s && s.output_wanted && s.output && s.output_wanted !== s.output) {
        notes.unshift(t("out_wanted", { w: t(s.output_wanted === "board" ? "out_board" : "out_mac"), o: t(s.output === "board" ? "out_board" : "out_mac"),
          why: s.output_wanted === "board" ? t("out_wanted_why") : "" }));
      }
      setText("out-note", notes.join(" "));
    }

    function renderMac() {
      var s = S.st;
      setText("mac-arm", S.macArmed ? t("mac_disarm") : t("mac_arm"));
      setAttr("mac-arm", "aria-pressed", S.macArmed ? "true" : "false");
      var line;
      if (!engineOk()) line = t("mac_no_engine", { e: S.macErr || "p_audio.js" });
      else if (S.macErr) line = t("mac_no_audio", { e: S.macErr });
      else if (S.macOther && !S.macArmed) line = t("mac_other_tab");
      else if (!S.macArmed) line = t("mac_off");
      else if (!s || s.output !== "mac") line = t("mac_on_board");
      else {
        var song = songFor(s.source);
        var srcTitle = sourceTitle(s.source);
        var se = songError(s.source);
        if (!song && !se) line = t("mac_bundle_wait");
        else if (!song) line = t("mac_no_song", { s: srcTitle }) + " (" + se + ")";
        else if (audio.state() !== "running") line = t("mac_locked");
        else if (audio.waiting && audio.waiting()) line = t("mac_loading");
        else if (audio.playing()) line = t("mac_on_playing", { p: vc.fmtTime(audio.position()), d: vc.fmtTime(audio.duration()) });
        else line = t("mac_on_idle");
        var snap = audio.snapshot ? audio.snapshot() : null;
        if (snap && snap.errors && snap.errors.length) line += " " + t("mac_err", { e: snap.errors[0].error });
        var tb = tbFor(song, s.recipe.timebase);
        var acc = tb && pc ? pc.findById(tb.accompaniments, s.recipe.accompaniment) : null;
        if (acc && acc.aligned === false) line += " " + t("mac_unaligned", { name: L(acc) });
      }
      setText("mac-note", line);
      renderHint();
    }

    function sourceTitle(id) {
      if (!S.st || !id) return "";
      var src = null;
      S.st.sources.forEach(function (x) { if (x.id === id) src = x; });
      if (id === "recorded" || (src && src.kind === "recorded")) return S.st.recorded.stamp ? t("src_recorded_stamp", { s: S.st.recorded.stamp }) : t("src_recorded");
      if (src && (src["title_" + S.lang] || src.title)) return src["title_" + S.lang] || src.title;
      var song = songFor(id);
      return song ? song.title : id;
    }
    function renderSource() {
      var s = S.st;
      var items = s ? s.sources.map(function (x) {
        return { id: x.id, label: sourceTitle(x.id), checked: s.source === x.id };
      }) : [];
      var pickSrc = function (id) {
        if (!guard("src-" + id)) return;
        intent("src", { source: id }, function (st) { return st.source === id; }, id);
      };
      if (items.length > 6) {                                              // many library songs: a searchable list
        items = s.sources.map(function (x) {
          var kind = x.kind === "recorded" ? t("src_kind_rec") : (x.origin === "dataset" ? t("src_kind_inst") : t("src_kind_voice"));
          var lab = sourceTitle(x.id) + (x.artist ? " · " + x.artist : "") + " · " + kind;
          return { id: x.id, label: lab, checked: s.source === x.id };
        });
        syncSelect(EL["src-sw"], items, pickSrc);
      }
      else syncSeg(EL["src-sw"], items, pickSrc, "src");
      var notes = [];
      var si = s ? s.source_info : null, cur = null;
      if (s) s.sources.forEach(function (x) { if (x.id === s.source) cur = x; });
      if (cur && cur.kind !== "recorded") {
        var artist = (si && si.id === cur.id && si.artist) || cur.artist, origin = (si && si.id === cur.id && si.origin) || cur.origin;
        if (artist || origin) notes.push(t("src_meta", { t: sourceTitle(cur.id), a: artist || t("dash"), o: originWords(origin) }));
      }
      if (si && s && si.id === s.source) { var sn = si["notes_" + S.lang].length ? si["notes_" + S.lang] : si.notes_zh; if (sn.length) notes.push(sn.join(" ")); }
      if (s && !s.sources.length) notes.push(t("src_none"));
      if (s && !s.sources.some(function (x) { return x.kind === "recorded"; })) notes.push(t("src_recorded_wait"));
      if (s && s.source === "recorded") notes.push(t("src_recorded_note"));
      var song = s ? songFor(s.source) : null;
      if (song && s.source !== "recorded" && !(cur && cur.kind === "library") && !song.timebases.some(function (tb) { return tb.accompaniments.some(function (a) { return a.kind === "original"; }); })) notes.push(t("src_no_orig_acc"));
      setText("src-note", notes.join(" "));
      // the recipe in words
      setText("recipe-line", s ? recipeWords(s, song) : "");
    }
    function originWords(o) { return o && text.DICT["origin_" + o] ? t("origin_" + o) : (o || t("dash")); }
    function noAcc(a) { return a === null || a === "none"; }
    function recipeWords(s, song) {
      var tb = tbFor(song, s.recipe.timebase);
      var v = song ? anyLabel(song, "vocal", s.recipe.vocal) : null;
      var none = noAcc(s.recipe.accompaniment);
      var a = none ? null : (song ? anyLabel(song, "acc", s.recipe.accompaniment) : null);
      var parts = [];
      parts.push(v ? L(v) + (v.kind === "synth" ? t("paren", { x: t("kind_synth") }) : "") : (s.recipe.vocal || ""));
      parts.push(none ? t("recipe_none_acc") : (a ? L(a) : (s.recipe.accompaniment || "")));
      parts.push(tb && tb.id === s.recipe.timebase ? L(tb) : (s.recipe.timebase || ""));
      return parts.filter(Boolean).join(" · ");
    }
    function duration() {
      var s = S.st;
      if (s && s.output === "mac" && S.macArmed && engineOk() && S.eng.song && audio.duration() > 0) return audio.duration();
      return s ? s.duration_s : 0;
    }
    function position() {
      var s = S.st;
      if (!s) return 0;
      if (s.output === "mac" && S.macArmed && engineOk() && S.eng.playing) return audio.position();
      var p = s.position_s;
      if (s.playing && S.gotAt) p += (nowMs() - S.gotAt) / 1000;       // between polls, the clock moves on
      var d = s.duration_s;
      if (d > 0) p = p % d;
      return p;
    }
    function renderTransport() {
      var s = S.st;
      setText("play", s && s.playing ? t("pause") : t("play"));
      setText("play-state", s ? (s.playing ? t("st_playing") : t("st_paused")) : "");
      var d = duration(), p = position();
      setText("play-time", s ? vc.fmtTime(p) + " / " + vc.fmtTime(d) : "");
      setWidth("pos-fill", d > 0 ? p / d : 0);
      setAttr("pos-bar", "aria-valuenow", d > 0 ? Math.round(p / d * 100) : 0);
    }

    function renderVolume() {
      var s = S.st, b = s ? s.board : null;
      // only a firmware with the spk capability has a stream volume (S reports spk_gain 0 even without it)
      var hasSpk = !!b && b.connected && b.cap.indexOf("spk") >= 0;
      setDisabled("vol", !hasSpk);
      setText("vol-num", String(S.volLocal));
      var g = b ? b.spk.gain : null;
      var lines = [];
      if (!b || !b.connected) lines.push(t("vol_not_connected"));
      else if (!hasSpk) lines.push(t("vol_na"));
      else {
        if (g === 0) lines.push(t("vol_zero"));
        if (S.volDragging) lines.push(t("vol_drag", { v: S.volLocal }));
        else if (g === null) lines.push(t("vol_unknown"));
        else if (pending.status("vol") !== "pending" && g !== S.volLocal) lines.push(t("vol_differ", { v: S.volLocal, g: g }));
        else if (g !== 0) lines.push(t("vol_board", { g: g }));
        var bg = b.spk.board_gain;
        if (bg !== null && g !== null && bg !== g) lines.push(t("vol_board_own", { b: bg }));
      }
      setText("vol-note", lines.join(" "));
      // stream state
      var sp = b ? b.spk : null, sl = [];
      if (!b || !b.connected) sl = [];
      else if (!sp || (!sp.present && sp.level_ms === null && sp.open === null)) sl.push(t("spk_none"));
      else {
        if (sp.open === false) sl.push(t("spk_closed"));
        else sl.push(t("spk_line", { l: fmtNum(sp.level_ms), u: fmtNum(sp.underruns), p: fmtNum(sp.played) }));
        if (sp.muted) sl.push(t("spk_muted"));
      }
      var pl = s ? s.player : null;
      if (pl && s.output === "board") {
        if (pl.level_ms !== null || pl.underruns !== null) sl.push(t("spk_player", { l: fmtNum(pl.level_ms), u: fmtNum(pl.underruns) }));
        if (pl.error) sl.push(t("spk_player_err", { e: pl.error }));
      }
      setText("spk-line", sl.join(" "));
      var au = s ? s.audio : null, el = "";
      if (au) {
        if (au.engine === "not_available") el = t("engine_na");
        else if (au.engine === "ready") el = t("engine_ready");
        else el = t("engine_unknown");
        var n = au["note_" + S.lang] || au.note || au.error;
        if (n) el += " " + t("engine_note", { n: n });
      }
      setText("engine-line", el);
    }
    function fmtNum(x) { return x === null || x === undefined ? t("dash") : String(Math.round(x)); }

    // ---------------------------------------------------------------- cards
    function markActive(card, on) {
      var c = EL["card-" + card];
      if (c && c.classList) c.classList.toggle("active", !!on);
      show(card + "-here", !!on);
    }
    function renderM1Sliders() {
      var tr = vc.num(EL["m1-tr"] && EL["m1-tr"].value, 0), te = vc.num(EL["m1-te"] && EL["m1-te"].value, 100);
      setText("m1-tr-num", t("m1_tr_v", { v: tr > 0 ? "+" + tr : String(tr) }));
      setText("m1-te-num", t("m1_te_v", { v: te }));
    }
    function renderM1() {
      var s = S.st, m = s ? s.m1 : null;
      markActive("m1", s && s.module === 1);
      var st = m ? m.state : "idle";
      var key = { idle: "m1_st_idle", recording: "m1_st_recording", playing: "m1_st_playing", done: "m1_st_done" }[st];
      var line = key ? t(key) : t("m1_st_other", { s: st });
      var mn = m ? (m["note_" + S.lang] || m.note_zh) : "";
      if (m && m.fake_mic && st !== "idle") line += " " + t("m1_fake_mic");
      if (m && m.kept) line += " " + t("m1_kept", { n: m.board_notes !== null ? m.board_notes : m.notes.length });
      setText("m1-state", mn ? line + " " + mn : line);
      var lv = m ? vc.level(m.level) : null;
      setWidth("m1-meter", lv ? lv.frac : 0);
      setText("m1-level", !lv ? t("m1_level_none") : (lv.db !== null ? t("m1_level", { db: lv.db }) : t("m1_level_pct", { p: Math.round(lv.frac * 100) })));
      setText("m1-notes", m && m.notes.length ? m.notes.slice(-24).join(" ") : t("none_yet"));
      setText("m1-harm", m && m.harmony.length ? m.harmony.slice(-24).join(" ") : t("none_yet"));
      setText("g-single", t(st === "recording" ? "gb_single_rec" : (st === "playing" ? "gb_single_play" : "gb_single_idle")));
      renderM1Sliders();
      var hasTake = !!m && (m.can_send || m.notes.length > 0 || st === "done" || (s && s.recorded.exists));
      setDisabled("m1-replay", !hasTake);
      setText("m1-replay-why", hasTake ? "" : t("m1_replay_na"));
      setText("m1-last", m && hasTake ? t("m1_last", { tr: t("m1_tr_v", { v: m.transpose > 0 ? "+" + m.transpose : String(m.transpose) }), te: t("m1_te_v", { v: m.tempo }) }) : "");
      var canSend = !!m && m.can_send;
      setDisabled("m1-send", !canSend);
      setText("m1-send-why", s && s.recorded.busy ? t("m1_send_busy") : (!canSend ? ((m && (m["can_send_why_" + S.lang] || (S.lang === "zh" ? "" : m.can_send_why))) ? t("m1_send_na") + " " + (m["can_send_why_" + S.lang] || m.can_send_why) : t("m1_send_na")) : (s.audio.engine === "not_available" ? t("m1_send_engine_na") : "")));
    }

    function stepLabelM2(item, song) {
      if (item.label_zh || item.label_en) return { main: L(item), sub: "" };      // the server's label says it all
      if (item.id === "none") return { main: t("step_none"), sub: t("step_none_sub") };
      var a = anyLabel(song, "acc", item.id);
      if (a) return { main: L(a), sub: a.aligned === false ? t("step_unaligned") : "" };
      return { main: item.id, sub: "" };
    }
    function stepLabelM3(item, song) {
      if (item.label_zh || item.label_en) return { main: L(item), sub: "" };
      var v = anyLabel(song, "vocal", item.id);
      if (v) return { main: L(v), sub: "" };
      var tb = song ? (pc ? pc.findById(song.timebases, item.id) : null) : null;
      if (tb) return { main: L(tb), sub: "" };
      return { main: item.id, sub: "" };
    }
    function recipeMatches(want, s) {
      if (!want) return null;
      var ok = true;
      ["timebase", "vocal", "accompaniment"].forEach(function (k) { if (want[k] !== undefined && want[k] !== s.recipe[k]) ok = false; });
      if (want.rain !== undefined && !!want.rain !== !!s.recipe.rain) ok = false;
      return ok;
    }
    function renderSteps(boxId, slot, items, cur, labelFn, song) {
      var rows = items.map(function (it, i) {
        var lab = labelFn(it, song);
        return { id: it.id + "#" + i, label: lab.main, sub: lab.sub, cur: i === cur, clickable: !!it.recipe, recipe: it.recipe };
      });
      syncSteps(EL[boxId], rows, function (row) {
        if (!guard(slot + "-" + row.id)) return;
        var want = row.recipe;
        intent(slot, { recipe: want }, function (st) { return recipeMatches(want, st); }, row.id);
      }, slot);
      return rows;
    }
    function renderM2() {
      var s = S.st;
      markActive("m2", s && s.module === 2);
      var song = s ? songFor(s.source) : null;
      var items = s ? s.steps.m2 : [];
      var cur = s ? s.steps.m2_index : -1;
      if (s && cur < 0) items.forEach(function (it, i) { if (it.id === (noAcc(s.recipe.accompaniment) ? "none" : s.recipe.accompaniment)) cur = i; });
      var rows = renderSteps("m2-steps", "m2", items, cur, stepLabelM2, song);
      var a = s ? (noAcc(s.recipe.accompaniment) ? null : anyLabel(song, "acc", s.recipe.accompaniment)) : null;
      setText("m2-state", s ? t("m2_now", { r: noAcc(s.recipe.accompaniment) ? t("step_none") : (a ? L(a) : (s.recipe.accompaniment || t("dash"))) }) : "");
      var notes = [];
      if (s && !items.length) notes.push(t("steps_empty"));
      if (rows.some(function (r) { return r.clickable; })) notes.push(t("steps_click"));
      if (s && s.source === "recorded") notes.push(t("m2_recorded"));
      if (s && (s.steps["note_" + S.lang])) notes.push(s.steps["note_" + S.lang]);
      setText("m2-steps-note", notes.join(" "));
    }
    function renderM3() {
      var s = S.st;
      markActive("m3", s && s.module === 3);
      var song = s ? songFor(s.source) : null;
      var na = !!s && (s.source === "recorded" || s.steps.m3_applies === false);
      show("m3-na", na);
      var items = s && !na ? s.steps.m3 : [];
      var cur = s ? s.steps.m3_index : -1;
      if (s && cur < 0) items.forEach(function (it, i) {
        if (it.timebase !== null && it.vocal !== null ? (it.timebase === s.recipe.timebase && it.vocal === s.recipe.vocal) : it.id === s.recipe.vocal) cur = i;
      });
      renderSteps("m3-steps", "m3", items, cur, stepLabelM3, song);
      var tb = tbFor(song, s ? s.recipe.timebase : null);
      var v = s ? anyLabel(song, "vocal", s.recipe.vocal) : null;
      setText("m3-state", s ? t("m3_now", { v: v ? L(v) : (s.recipe.vocal || t("dash")), tb: tb ? L(tb) : (s.recipe.timebase || t("dash")) }) : "");
      var m3n = s ? (s.steps["m3_note_" + S.lang] || "") : "";
      var lib = false;
      if (s) s.sources.forEach(function (x) { if (x.id === s.source && x.kind === "library") lib = true; });
      setText("m3-steps-note", s && !na && !items.length ? [t("steps_empty"), m3n].filter(Boolean).join(" ") : (lib ? t("m3_library") : ""));
      // the timebases of the current song
      var tbs = song && !na ? song.timebases : [];
      show("m3-tb-wrap", tbs.length > 1);
      syncSeg(EL["m3-tb-sw"], tbs.map(function (x) { return { id: x.id, label: L(x), checked: !!s && s.recipe.timebase === x.id }; }), function (id) {
        if (!guard("m3tb-" + id) || !S.st) return;
        var target = pc.findById(song.timebases, id);
        if (!target) return;
        var pk = pc.pickInTimebase(target, { vocal: S.st.recipe.vocal, accompaniment: S.st.recipe.accompaniment });
        var want = { timebase: id, vocal: pk.vocal, accompaniment: pk.accompaniment, rain: !!S.st.recipe.rain };
        intent("m3-tb", { recipe: want }, function (st) { return st.recipe.timebase === id; }, id);
      }, "m3-tb");
    }

    function renderCat() {
      var s = S.st;
      markActive("cat", s && s.module === "cat");
      setText("cat-state", s ? (s.cat.on ? t("cat_on") : t("cat_off")) : "");
      setText("cat-time", s ? t("cat_time", { t: s.cat.time_text || t("cat_unknown") }) : "");
      setText("cat-weather", s ? t("cat_weather", { w: s.cat.weather_text || t("cat_unknown") }) : "");
      drawOled(s ? s.oled : ["", "", "", ""]);
      setText("cat-breathe", s && s.oled_breathe ? t("oled_breathe_on") : "");
      setText("cat-trial", s ? trialWords(s.cat.trial) : "");
      setText("cat-readback", s ? readbackWords(s) : "");
      var rgb = s ? s.rgb : { r: 0, g: 0, b: 0, mode: "off" };
      var dot = EL["rgb-dot"];
      if (dot) {
        var soft = pc && pc.softLight ? pc.softLight([rgb.r, rgb.g, rgb.b]) : null;
        var bg = rgb.mode !== "off" && soft ? soft : "";
        if (dot.style.background !== bg) dot.style.background = bg;
        if (dot.classList) dot.classList.toggle("breathe", rgb.mode === "breathe");
      }
      setText("rgb-text", t("rgb_k", { m: t("rgb_" + rgb.mode) }) + (rgb.mode !== "off" ? t("rgb_vals", { r: rgb.r, g: rgb.g, b: rgb.b }) : ""));
    }
    // the server's answer to the last quick trial (cat.trial): {what, ok, count, threshold, mode, error}
    function trialWords(tr) {
      if (!tr) return "";
      if (tr.ok === false) return t("cat_tr_fail", { e: tr.error || "?" });
      if (tr.what === "note") return t("cat_tr_note", { n: tr.count === null ? t("dash") : tr.count, k: tr.threshold === null ? t("dash") : tr.threshold }) + (tr.bloom_ready ? " " + t("cat_tr_bloom") : "");
      if (tr.what === "slow_start") return t("cat_tr_slow", { m: tr.mode || t("dash") });
      if (tr.what === "stop") return t("cat_tr_stop");
      return "";
    }
    // what the board says it shows, next to what the server sent: the owner cannot always see the board
    function readbackWords(s) {
      var b = s.board, rb = b.readback;
      if (!b.connected) return "";
      if (!rb) return t("rb_none");
      var out = [];
      if (rb.screen_lines) {
        out.push(t("rb_screen", { l: rb.screen_lines.join(" | ") }) + (rb.screen_source === "own" ? t("rb_screen_own") : ""));
        if (rb.screen_source !== "own" && rb.screen_lines.join("\n") !== s.oled.join("\n")) out.push(t("rb_differ"));
      }
      if (rb.oled_hw === false) out.push(t("rb_oled_hw_no"));
      else if (rb.oled_hw === true) out.push(t("rb_oled_hw_yes"));
      if (rb.text_crc_ok === false) out.push(t("rb_crc_bad"));
      if (rb.rgb_shown) out.push(t("rb_rgb", { r: rb.rgb_shown[0], g: rb.rgb_shown[1], b: rb.rgb_shown[2], m: t("rgb_" + (rb.rgb_mode === "steady" || rb.rgb_mode === "breathe" ? rb.rgb_mode : "off")) }));
      return out.join(" ");
    }
    function sizeCanvas(c, cssW, cssH) {
      var dpr = Math.max(1, Math.min(3, vc.num(win.devicePixelRatio, 1)));
      var w = Math.round(cssW * dpr), h = Math.round(cssH * dpr);
      if (c.width !== w) c.width = w;
      if (c.height !== h) c.height = h;
      return dpr;
    }
    function drawOled(lines) {
      var c = EL.oled;
      var key = JSON.stringify(lines) + "|" + vc.num(win.devicePixelRatio, 1);
      if (!c || !c.getContext || key === S.oledKey) return;
      S.oledKey = key;
      var dpr = sizeCanvas(c, 384, 192);
      var g = c.getContext("2d");
      if (!g) return;
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.fillStyle = "#000000";
      g.fillRect(0, 0, 384, 192);
      g.fillStyle = "#F2EEE6";
      g.font = "26px ui-monospace, Menlo, Consolas, monospace";
      g.textBaseline = "middle";
      for (var i = 0; i < 4; i++) g.fillText(String(lines[i] || "").slice(0, 21), 12, 24 + i * 48);
    }

    function renderLog() {
      var s = S.st, box = EL["log-list"];
      var log = s ? vc.logNewestFirst(s.log).slice(0, 80) : [];
      show("log-empty", !log.length);
      var key = S.lang + JSON.stringify(log);
      if (!box || key === S.logKey) return;
      S.logKey = key;
      clear(box);
      log.forEach(function (e) {
        var li = mk("li");
        li.appendChild(mk("span", "t", vc.fmtClock(e.t)));
        li.appendChild(mk("span", "chip cause cause-" + e.cause, t("cause_" + e.cause)));
        li.appendChild(mk("span", "w", e["what_" + S.lang] || e.what_zh || e.what_en));
        box.appendChild(li);
      });
    }

    // ---------------------------------------------------------------- rows of buttons that keep focus
    // Buttons are reused while the list of ids stays the same (focus and hover stay where they are); a new
    // list rebuilds the row and puts focus back on the button with the same id.
    function syncSeg(box, items, onPick, slot) {
      if (!box) return;
      var ids = items.map(function (x) { return x.id; }).join("\n");
      if (box._ids !== ids) {
        var a = active(), focusId = (a && a.parentNode === box) ? a.getAttribute("data-id") : null;
        clear(box);
        items.forEach(function (x) {
          var b = mk("button");
          b.setAttribute("type", "button"); b.setAttribute("role", "radio"); b.setAttribute("data-id", x.id);
          b.addEventListener("click", function () { if (!b.disabled) onPick(b.getAttribute("data-id")); });
          box.appendChild(b);
          if (focusId === x.id && b.focus) b.focus();
        });
        box._ids = ids;
      }
      items.forEach(function (x, i) {
        var b = box.children[i];
        if (!b) return;
        if (b.textContent !== x.label) b.textContent = x.label;
        if (b.getAttribute("aria-checked") !== (x.checked ? "true" : "false")) b.setAttribute("aria-checked", x.checked ? "true" : "false");
        if (b.disabled !== !!x.disabled) b.disabled = !!x.disabled;
      });
      box._slot = slot;
    }
    // a <select> for a long source list; its value follows the server except while the owner is in it
    function syncSelect(box, items, onPick) {
      if (!box) return;
      var sel = box.children[1], q = box.children[0];
      if (!sel || sel.tagName !== "SELECT") {
        clear(box); box._ids = null;
        q = mk("input", "src-search");
        q.setAttribute("type", "search"); q.setAttribute("placeholder", t("src_search")); q.setAttribute("aria-label", t("src_search"));
        q.addEventListener("input", function () { renderSource(); });
        box.appendChild(q);
        sel = mk("select", "src-select");
        sel.setAttribute("aria-label", t("src_h"));
        sel.setAttribute("size", "7");
        sel.addEventListener("change", function () { onPick(sel.value); });
        box.appendChild(sel);
      }
      var needle = (q.value || "").trim().toLowerCase();
      var shown = needle ? items.filter(function (x) { return x.checked || (x.label + " " + x.id).toLowerCase().indexOf(needle) >= 0; }) : items;
      var ids = shown.map(function (x) { return x.id + "\u0000" + x.label; }).join("\n");
      if (sel._ids !== ids) {
        clear(sel);
        shown.forEach(function (x) { var o = mk("option", null, x.label); o.setAttribute("value", x.id); o.value = x.id; sel.appendChild(o); });
        sel._ids = ids;
      }
      var cur = null;
      items.forEach(function (x) { if (x.checked) cur = x.id; });
      if (cur !== null && sel !== active() && sel.value !== cur) sel.value = cur;
    }
    function syncSteps(box, rows, onPick, slot) {
      if (!box) return;
      var ids = rows.map(function (x) { return x.id + (x.clickable ? "+" : ""); }).join("\n");
      if (box._ids !== ids) {
        var a = active(), focusId = (a && a.parentNode === box) ? a.getAttribute("data-id") : null;
        clear(box);
        rows.forEach(function (r) {
          var el = mk(r.clickable ? "button" : "span", "step");
          el.setAttribute("data-id", r.id);
          if (r.clickable) {
            el.setAttribute("type", "button");
            el.addEventListener("click", function () { var row = box._rows && box._rows[el.getAttribute("data-id")]; if (row) onPick(row); });
          }
          box.appendChild(el);
          if (focusId === r.id && el.focus) el.focus();
        });
        box._ids = ids;
      }
      box._rows = {};
      rows.forEach(function (r, i) {
        box._rows[r.id] = r;
        var el = box.children[i];
        if (!el) return;
        var want = r.label + "\u0000" + r.sub;
        if (el._t !== want) {
          clear(el); el.textContent = "";
          el.appendChild(doc.createTextNode(r.label));
          if (r.sub) el.appendChild(mk("span", "sub-l", r.sub));
          el._t = want;
        }
        if (el.classList) el.classList.toggle("cur", !!r.cur);
        var cur = r.cur ? "step" : "false";
        if (el.getAttribute("aria-current") !== cur) el.setAttribute("aria-current", cur);
      });
      box._slot = slot;
    }

    // ---------------------------------------------------------------- pending marks
    var SLOT_BOX = { out: "out-sw", src: "src-sw", m2: "m2-steps", m3: "m3-steps", "m3-tb": "m3-tb-sw" };
    var SLOT_BTN = { "g-single": "g-single", "g-double": "g-double", "g-triple": "g-triple", "g-long": "g-long", play: "play",
      vol: "vol", "m1-vol": "m1-vol", "m1-replay": "m1-replay", "m1-send": "m1-send", conn: null, cat: null };
    var SLOTS = ["g-single", "g-double", "g-triple", "g-long", "out", "src", "play", "vol", "m1-vol", "conn", "m1-replay", "m1-send", "m2", "m3", "m3-tb", "cat"];
    function renderPending() {
      SLOTS.forEach(function (slot) {
        var st = pending.status(slot), data = pending.data(slot);
        var line = "";
        if (st === "pending") line = pending.count(slot) > 1 ? t("pend_n", { n: pending.count(slot) }) : t("pend");
        if (slot === "conn" && st === "pending" && S.connBusy) line += " " + t("conn_busy");
        if (slot === "conn" && st !== "pending") S.connBusy = false;
        else if (st === "unconfirmed") line = t("unconfirmed");
        else if (st === "failed") {
          var why = pending.error(slot);
          line = t(pending.failKind(slot) === "http" ? "refused" : (pending.failKind(slot) === "state" ? "send_failed" : "failed"), { e: why });
        }
        var stEl = EL[slot + "-st"];
        if (slot === "conn" && !st) { renderConnLineOnly(); }
        else if (stEl) {
          if (stEl.textContent !== line) stEl.textContent = line;
          stEl.className = "pend-st" + (st ? " st-" + st : "");
        }
        var on = st === "pending";
        var btnId = SLOT_BTN[slot];
        if (btnId && EL[btnId] && EL[btnId].classList) {
          EL[btnId].classList.toggle("pending", on);
          if (EL[btnId].getAttribute("aria-busy") !== (on ? "true" : "false")) EL[btnId].setAttribute("aria-busy", on ? "true" : "false");
        }
        if (slot === "cat") ["cat-note", "cat-slow", "cat-stop"].forEach(function (id) {
          var mine = on && ((id === "cat-note" && data === "note") || (id === "cat-slow" && data === "slow") || (id === "cat-stop" && data === "stop"));
          if (EL[id] && EL[id].classList) EL[id].classList.toggle("pending", mine);
        });
        if (slot === "conn") ["conn-auto", "conn-sim", "conn-none"].forEach(function (id) {
          var mine = on && ((id === "conn-auto" && data === "auto") || (id === "conn-sim" && data === "sim-live") || (id === "conn-none" && data === "none"));
          if (EL[id] && EL[id].classList) EL[id].classList.toggle("pending", mine);
        });
        var box = EL[SLOT_BOX[slot]];
        if (box) Array.prototype.forEach.call(box.children, function (b) {
          if (!b.classList) return;
          var id = b.getAttribute("data-id");
          b.classList.toggle("pending", on && (id === data));
        });
      });
    }
    function renderConnLineOnly() {
      var m = S.connMsg, line = "";
      if (m && m.error) line = t("conn_fail", { e: m.error });
      else if (m && m.reply) line = replyWords(m.reply);
      var el = EL["conn-st"];
      if (el) { if (el.textContent !== line) el.textContent = line; el.className = "pend-st"; }
    }

    // ---------------------------------------------------------------- flaw notes
    var notes = null;
    function initNotes() {
      notes = vc.makeNotes({
        save: function (card, body, keepalive) { return api.post("/api/verify/notes", body, { keepalive: keepalive }); },
        storage: storage, setTimeout: setT, clearTimeout: clearT,
        // the server's text list prints a label for each check: send the words the owner saw
        labels: function (card, checks) {
          var out = {};
          Object.keys(checks).forEach(function (k) { var key = "fl_" + card + "_" + k; if (text.DICT[key]) out[k] = t(key); });
          return out;
        },
        onStatus: function (card) { renderNoteStatus(card); }
      });
      notes.restoreDrafts().forEach(fillCard);
      loadNotes();
    }
    function loadNotes() {
      S.notesAt = nowMs();
      api.get("/api/verify/notes").then(function (j) {
        S.notesErr = null;
        notes.load(j).forEach(fillCard);
        CARDS.forEach(renderNoteStatus);
      }, function (e) { S.notesErr = errMsg(e); CARDS.forEach(renderNoteStatus); });
    }
    function fieldsOf(card) {
      var box = doc.getElementById("flaw-" + card);
      if (!box || !box.querySelectorAll) return [];
      return Array.prototype.slice.call(box.querySelectorAll("[data-card]")).filter(function (c) {
        return c.getAttribute("data-card") === card && (c.tagName === "INPUT" || c.tagName === "TEXTAREA");
      });
    }
    // Write a card's saved values into its fields, never into a field the owner is in or composing in.
    function fillCard(card) {
      var n = notes.get(card);
      fieldsOf(card).forEach(function (el) {
        if (el === active() || el._composing) return;
        if (el.tagName === "TEXTAREA") { if (el.value !== n.text) el.value = n.text; return; }
        var k = el.getAttribute("data-check");
        if (el.type === "radio") el.checked = n.checks[k] === el.value;
        else el.checked = !!n.checks[k];
      });
    }
    function bindNotes() {
      CARDS.forEach(function (card) {
        fieldsOf(card).forEach(function (el) {
          if (el.tagName === "TEXTAREA") {
            el.addEventListener("compositionstart", function () { el._composing = true; });
            el.addEventListener("compositionend", function () { el._composing = false; notes.edit(card, { text: el.value }); });
            el.addEventListener("input", function (ev) {
              if (el._composing || (ev && ev.isComposing)) return;
              notes.edit(card, { text: el.value });
            });
            el.addEventListener("blur", function () { notes.flush(card); });
          } else {
            el.addEventListener("change", function () {
              var k = el.getAttribute("data-check"), patch = {};
              patch[k] = el.type === "radio" ? (el.checked ? el.value : null) : !!el.checked;
              notes.edit(card, { checks: patch }, true);
            });
          }
        });
      });
    }
    function renderNoteStatus(card) {
      var el = EL["fl-" + card + "-st"] || doc.getElementById("fl-" + card + "-st");
      if (!el || !notes) return;
      var n = notes.get(card), line = "";
      if (n.status === "saving") line = t("fl_saving");
      else if (n.status === "saved") line = t("fl_saved");
      else if (n.status === "draft") line = t("fl_draft");
      else if (n.status === "failed") line = t("fl_failed", { e: n.err || "?" });
      else if (S.notesErr && card === "top") line = t("fl_load_fail", { e: S.notesErr });
      if (el.textContent !== line) el.textContent = line;
      el.className = "save-st" + (n.status === "failed" ? " st-failed" : "");
    }

    // ---------------------------------------------------------------- copy the flaw list
    function copyList() {
      if (!guard("copy-btn")) return;
      var Blob = env.Blob || win.Blob, CI = env.ClipboardItem || win.ClipboardItem, clip = nav.clipboard;
      setText("copy-msg", notes.anyUnsaved() ? t("copy_saving") : "");
      var textP = notes.flushAll(false).then(function () { return api.getText("/api/verify/notes?format=text"); });
      var viaItem = false, done = false;
      function ok() { if (done) return; done = true; setText("copy-msg", S.copyText && S.copyText.trim() ? t("copy_ok") : t("copy_empty")); }
      function manual(e) {
        if (done) return; done = true;
        showBox();
        selectBox();
        var copied = false;
        try { copied = !!(doc.execCommand && doc.execCommand("copy")); } catch (x) { copied = false; }
        setText("copy-msg", copied ? t("copy_ok") : t("copy_manual", { e: errMsg(e) }));
      }
      // Clipboard API inside the click: a ClipboardItem whose content is the pending text keeps the user
      // activation (Safari needs that); else writeText once the text is here.
      if (clip && typeof clip.write === "function" && CI && Blob) {
        try {
          var item = new CI({ "text/plain": textP.then(function (s) { return new Blob([s], { type: "text/plain" }); }) });
          viaItem = true;
          Promise.resolve(clip.write([item])).then(ok, function (e) {
            if (clip.writeText && S.copyText !== null) Promise.resolve(clip.writeText(S.copyText)).then(ok, manual); else manual(e);
          });
        } catch (e) { viaItem = false; }
      }
      textP.then(function (s) {
        S.copyText = String(s || "");
        showBox();
        if (!viaItem) {
          if (clip && typeof clip.writeText === "function") Promise.resolve(clip.writeText(S.copyText)).then(ok, manual);
          else manual(new Error(t("copy_no_clip")));
        }
      }, function (e) { done = true; setText("copy-msg", t("copy_fail", { e: errMsg(e) })); });
    }
    function showBox() {
      var b = EL["copy-box"];
      if (!b) return;
      if (S.copyText !== null && b.value !== S.copyText) b.value = S.copyText;
      show("copy-box", true); show("copy-box-label", true);
    }
    function selectBox() { var b = EL["copy-box"]; try { if (b && b.focus) b.focus(); if (b && b.select) b.select(); } catch (e) { /* fine */ } }

    // ---------------------------------------------------------------- self check
    function writeSelfCheck() {
      if (S.selfChecked) return;
      S.selfChecked = true;
      var c = EL.oled, cv = c ? { css: [vc.num(c.clientWidth, 0), vc.num(c.clientHeight, 0)], backing: [vc.num(c.width, 0), vc.num(c.height, 0)] } : null;
      var line = "selfcheck verify " + JSON.stringify({
        ua: String(nav.userAgent || ""), dpr: vc.num(win.devicePixelRatio, null), viewport: [vc.num(win.innerWidth, null), vc.num(win.innerHeight, null)],
        oled: cv, lang: S.lang, rev: S.st ? S.st.rev : null, srv_error: S.srvErr, engine: engineOk() ? audio.state() : "missing",
        songs: Object.keys(S.songs).length, clipboard: !!(nav.clipboard), missing_ids: missing.slice(0, 30), tab: TAB
      });
      clientLog(line);
    }
    function onWindowError(msg) {
      S.errCount++;
      if (S.errCount <= 5) clientLog("error " + String(msg).slice(0, 500));
    }

    var ui = {
      init: init, missing: missing, S: S, onWindowError: onWindowError, renderAll: renderAll, notes: function () { return notes; },
      pending: pending, stopPoll: stopPoll, startPoll: startPoll, TAB: TAB
    };
    return ui;
  }

  function safeStorage(win) {
    try { var s = win.localStorage; if (s) { s.getItem("x"); return s; } } catch (e) { /* blocked */ }
    return null;
  }

  DuetV.ui = { make: make, IDS: IDS };
  if (typeof module !== "undefined" && module.exports) module.exports = DuetV.ui;

  // ---------------------------------------------------------------- browser start
  if (typeof window !== "undefined" && window.document && !window.__DUET_V_NO_AUTOSTART) {
    var V = window.DuetV, P = window.DuetP || {};
    var page = make({
      document: window.document, window: window, vcore: V.core, text: V.text, pcore: P.core || null, audio: P.audio || null,
      location: window.location, history: window.history, navigator: window.navigator
    });
    window.addEventListener("error", function (ev) { page.onWindowError((ev && ev.message) || "error"); });
    window.addEventListener("unhandledrejection", function (ev) { page.onWindowError("unhandled " + ((ev && ev.reason && ev.reason.message) || ev.reason || "")); });
    page.init();
    V.page = page;
  }
})(typeof window !== "undefined" ? window : globalThis);
