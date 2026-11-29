/* Duet product page: window.DuetP.ui — builds and runs /product (contract section 6).
 *
 * Talks to the server only through DuetP.api, to sound only through DuetP.audio, and reads every string from
 * DuetP.text. Pure helpers come from DuetP.core.
 *
 * Polling (no busy loops): context every 60 s (and the day ledger with it); activity every 2 s only while the
 * card-3 ramp runs; device frame about once a second while the tab is visible; day ledger after each event.
 * The clock and the hourly chime read the wall clock on every 1 s tick and on visibilitychange, so a throttled
 * background tab can neither drift the clock nor chime twice.
 *
 * Under Node nothing starts by itself: tests call DuetP.ui.make(env).init().
 */
(function (root) {
  "use strict";
  var DuetP = root.DuetP = root.DuetP || {};

  var IDS = [
    "top", "song-title", "song-meta", "song-pick-wrap", "song-pick", "ground", "g-weekday", "g-time", "g-place",
    "g-weather", "g-dark", "lang-group", "lang-zh", "lang-en", "insp-btn", "play-btn", "gesture-hint",
    "voice-sw", "voice-note", "backing-sw", "backing-note", "tb-wrap", "tb-sw", "tb-note",
    "now", "now-state", "now-recipe", "now-chord", "now-time", "bar", "bar-chorus", "bar-chorus-label", "bar-fill", "now-source",
    "inspector", "insp-plugins", "mixer", "tension-canvas", "tension-empty", "api-rows", "sources",
    "card-ground", "c1-state", "c1-suggest", "c1-suggest-why", "c1-use", "c1-chime", "c1-now", "c1-rain", "c1-why",
    "c1-rain-why-wrap", "c1-rain-why",
    "card-small", "c2-count", "c2-marks", "c2-status", "c2-done", "c2-settle", "c2-why",
    "card-start", "c3-btn", "c3-mode", "c3-rate", "c3-activity", "c3-stop", "c3-demo", "c3-why",
    "card-company", "c4-good", "c4-change", "c4-count", "c4-echo", "c4-echo-date", "c4-bring", "c4-no-echo", "c4-why",
    "device", "oled-canvas", "rgb-light", "rgb-text", "dev-btn", "dev-caption", "dev-fw"
  ];
  var CONTEXT_MS = 60000, DEVICE_MS = 1000, ACTIVITY_MS = 2000, TICK_MS = 1000, NOW_MS = 250, RAMP_TICK_MS = 1000;
  var FADE_S = 4;

  function make(env) {
    var doc = env.document, win = env.window || {};
    var api = env.api, audio = env.audio, core = env.core, text = env.text;
    var nowMs = env.now || function () { return Date.now(); };
    var setT = env.setTimeout || setTimeout, clearT = env.clearTimeout || clearTimeout;
    var setI = env.setInterval || setInterval, clearI = env.clearInterval || clearInterval;
    var EL = {}, missing = [];

    var S = {
      lang: text.langFromSearch(env.location ? env.location.search : ""),
      info: null, bundle: null, song: null, tb: null, analysis: null,
      recipe: { vocal: null, acc: null }, rainMode: "auto", userChose: false, suggestionApplied: false,
      context: null, ctxError: null, day: null, memory: null, device: null, deviceError: false, plugins: null,
      why: { c1: null, c1rain: null, c2: null, c3: null, c4: null }, switchMsg: null, tbMsg: null,
      phraseIdx: 0, chimeOn: true, inspOpen: false, mix: { solo: {}, mute: {} },
      mom: null, activity: null, demo: false, seenEvents: null, myEvents: 0, gestured: false,
      timers: {}, selfChecked: false, lastHoldEnd: -1e9, fatal: null
    };
    var chime = core.makeChime({});
    var hold = null;

    function t(k, v) { return text.t(k, v, S.lang); }
    function L(item) { return core.label(item, S.lang); }
    function clear(el) { if (!el) return; while (el.firstChild) el.removeChild(el.firstChild); }
    function mk(tag, cls, txt) {
      var e = doc.createElement(tag);
      if (cls) e.className = cls;
      if (txt !== undefined && txt !== null) e.textContent = String(txt);
      return e;
    }
    function setText(id, s) { var e = EL[id]; if (e && e.textContent !== s) e.textContent = s; }
    function show(id, on) { var e = EL[id]; if (e) e.hidden = !on; }
    function clockNow() { return core.clockText(new Date(nowMs())); }
    function setWhy(slot, key, vars) { S.why[slot] = key ? { key: key, vars: vars || {} } : null; renderWhy(); }
    function whyText(w, dflt) { return w ? t(w.key, w.vars) : t(dflt); }
    function errMsg(e) { return String(e && e.message || e || "?"); }

    // ---------------------------------------------------------------- init
    function init() {
      IDS.forEach(function (id) { var e = doc.getElementById(id); if (e) EL[id] = e; else missing.push(id); });
      applyStatic();
      bind();
      if (audio.onChange) audio.onChange(function () { renderSwitchNotes(); renderTransport(); renderNow(); });
      loadInfo();
      loadContext();
      loadDay();
      loadMemory();
      loadDevice();
      S.timers.tick = setI(tick, TICK_MS);
      S.timers.ctx = setI(function () { loadContext(); loadDay(); if (!S.bundle) loadInfo(); else checkBundle(); }, CONTEXT_MS);
      stopStaleMomentum();
      S.timers.dev = setI(function () { if (!doc.hidden) loadDevice(); }, DEVICE_MS);
      S.timers.now = setI(function () { if (!doc.hidden) { renderNow(); renderTensionPlayhead(); } }, NOW_MS);
      if (doc.addEventListener) doc.addEventListener("visibilitychange", function () { if (!doc.hidden) { tick(); loadDevice(); } });
      tick();
      setT(writeSelfCheck, 4000);
      return ui;
    }

    function applyStatic() {
      doc.title = t("doc_title");
      if (doc.documentElement) doc.documentElement.lang = S.lang === "en" ? "en" : "zh-CN";
      var nodes = doc.querySelectorAll ? doc.querySelectorAll("[data-t]") : [];
      for (var i = 0; i < nodes.length; i++) {
        var k = nodes[i].getAttribute("data-t");
        nodes[i].textContent = t(k);
      }
      if (EL["lang-group"]) EL["lang-group"].setAttribute("aria-label", t("lang_group"));
      if (EL["lang-zh"]) EL["lang-zh"].setAttribute("aria-pressed", S.lang === "zh" ? "true" : "false");
      if (EL["lang-en"]) EL["lang-en"].setAttribute("aria-pressed", S.lang === "en" ? "true" : "false");
      if (EL["c3-btn"]) EL["c3-btn"].setAttribute("aria-label", t("c3_btn_aria"));
      if (EL["bar"]) EL["bar"].setAttribute("aria-label", t("bar_label"));
      if (EL["oled-canvas"]) EL["oled-canvas"].setAttribute("aria-label", t("dev_oled"));
      if (EL["c2-marks"]) EL["c2-marks"].setAttribute("aria-label", t("c2_marks"));
      renderAll();
    }
    function renderAll() {
      renderTop(); renderSwitches(); renderTransport(); renderNow(); renderCard1(); renderCard2(); renderCard3();
      renderCard4(); renderDevice(); renderWhy(); if (S.inspOpen) renderInspector();
      setText("insp-btn", S.inspOpen ? t("insp_close") : t("insp_open"));
    }

    // ---------------------------------------------------------------- events
    function on(id, ev, f) { var e = EL[id]; if (e && e.addEventListener) e.addEventListener(ev, f); }
    function bind() {
      // first gesture anywhere unlocks sound (the context is created inside the gesture)
      var unlock = function () {
        if (!S.gestured) { S.gestured = true; }
        ensureAudio();
      };
      // (the browser counts mousedown / mouse pointerdown / keydown / touch pointerup / touchend as a gesture:
      // listen to all of them so a touch screen unlocks on the finger lifting)
      if (doc.addEventListener) ["pointerdown", "pointerup", "touchend", "keydown", "click"].forEach(function (ev) { doc.addEventListener(ev, unlock, true); });
      on("lang-zh", "click", function () { setLang("zh"); });
      on("lang-en", "click", function () { setLang("en"); });
      on("insp-btn", "click", function () { S.inspOpen = !S.inspOpen; show("inspector", S.inspOpen);
        if (EL["insp-btn"]) EL["insp-btn"].setAttribute("aria-expanded", S.inspOpen ? "true" : "false");
        setText("insp-btn", S.inspOpen ? t("insp_close") : t("insp_open"));
        if (S.inspOpen) { loadPlugins(); renderInspector(); } });
      on("play-btn", "click", togglePlay);
      on("song-pick", "change", function () { chooseSong(EL["song-pick"].value); });
      on("bar", "click", function (ev) {
        var r = EL.bar.getBoundingClientRect ? EL.bar.getBoundingClientRect() : null;
        if (!r || !r.width) return;
        seekTo((ev.clientX - r.left) / r.width * duration());
      });
      on("bar", "keydown", function (ev) {
        var step = ev.key === "ArrowRight" ? 5 : (ev.key === "ArrowLeft" ? -5 : 0);
        if (!step) return;
        if (ev.preventDefault) ev.preventDefault();
        seekTo(audio.position() + step);
      });
      on("c1-use", "click", function () { applySuggestion(true); });
      on("c1-chime", "click", function () { S.chimeOn = !S.chimeOn; renderCard1(); });
      on("c1-now", "click", function () { ensureAudio().then(function () { playLine("manual"); }, function () { playLine("manual"); }); });
      on("c1-rain", "click", function () {
        S.rainMode = S.rainMode === "auto" ? "on" : (S.rainMode === "on" ? "off" : "auto");
        applyRain(); renderCard1();
      });
      on("c2-done", "click", function () { ensureAudio().then(postDone, postDone); });
      on("c2-settle", "click", function () { ensureAudio().then(settle, settle); });
      on("c3-stop", "click", function () { stopMomentum("stop"); });
      on("c3-demo", "change", function () { S.demo = !!EL["c3-demo"].checked; });
      on("c4-good", "click", function () { feedback("good"); });
      on("c4-change", "click", function () { feedback("change"); });
      on("c4-bring", "click", bringEcho);
      hold = core.makeHold({
        setTimeout: setT, clearTimeout: clearT,
        onPress: function (kind, src) { startMomentum(kind === "long" ? "low" : "start", src); },
        onState: function (st) {
          var down = st === "down" || st === "long-fired";
          [EL["c3-btn"], EL["dev-btn"]].forEach(function (b) { if (b && b.classList) b.classList.toggle("down", down && S.holdFrom === b); });
          if (st === "up" || st === "cancel") S.lastHoldEnd = nowMs();
        }
      });
      bindHold(EL["c3-btn"], false);
      bindHold(EL["dev-btn"], true);
    }

    // press-and-hold on one element: mouse, touch, pen and keyboard through one classifier
    function bindHold(el, isDevice) {
      if (!el || !el.addEventListener) return;
      el.addEventListener("pointerdown", function (ev) {
        if (ev.isPrimary === false) return;
        if (ev.button !== undefined && ev.button !== 0) return;   // right button: context menu, never a press
        if (ev.ctrlKey) return;                                     // ctrl-click on a Mac is a right click
        S.holdFrom = el; S.holdDevice = isDevice;
        // no explicit pointer capture: a mouse that leaves the button cancels the press (touch is captured
        // implicitly by the browser, so a finger sliding off does not end it early)
        S.holdKey = false;
        if (audio.unlockRamp) audio.unlockRamp();      // inside the press: lets a long press sound on Safari
        hold.down(isDevice ? "device" : (ev.pointerType || "mouse"));
      });
      el.addEventListener("pointerup", function () { if (S.holdFrom === el) hold.up(); });
      el.addEventListener("pointercancel", function () { hold.cancel(); });
      el.addEventListener("lostpointercapture", function () { if (hold.isDown() && S.holdFrom === el && !S.holdKey) hold.cancel(); });
      el.addEventListener("pointerleave", function () { if (hold.isDown() && S.holdFrom === el && !S.holdKey) hold.cancel(); });
      el.addEventListener("contextmenu", function (ev) { if (ev.preventDefault) ev.preventDefault(); });
      el.addEventListener("keydown", function (ev) {
        if (ev.key !== " " && ev.key !== "Enter" && ev.key !== "Spacebar") return;
        if (ev.preventDefault) ev.preventDefault();
        if (ev.repeat) return;
        S.holdFrom = el; S.holdDevice = isDevice; S.holdKey = true;
        if (audio.unlockRamp) audio.unlockRamp();
        hold.down(isDevice ? "device" : "key");
      });
      el.addEventListener("keyup", function (ev) {
        if (ev.key !== " " && ev.key !== "Enter" && ev.key !== "Spacebar") return;
        if (ev.preventDefault) ev.preventDefault();
        S.holdKey = false;
        if (S.holdFrom === el) hold.up();
      });
      el.addEventListener("blur", function () { if (hold.isDown() && S.holdFrom === el) { S.holdKey = false; hold.cancel(); } });
      // the click that follows pointerup / keyup is already handled; a bare click (assistive tech) is a short press
      el.addEventListener("click", function (ev) {
        if (ev.preventDefault) ev.preventDefault();
        if (hold.isDown() || nowMs() - S.lastHoldEnd < 800) return;
        S.holdFrom = el; S.holdDevice = isDevice;
        startMomentum("start", isDevice ? "device" : "key");
      });
    }

    function setLang(l) {
      S.lang = l === "en" ? "en" : "zh";
      try {
        if (env.history && env.history.replaceState && env.location) {
          var path = env.location.pathname || "/product";
          env.history.replaceState(null, "", S.lang === "en" ? path + "?lang=en" : path);
        }
      } catch (e) { /* the switch still works */ }
      applyStatic();
    }

    function ensureAudio() {
      var p;
      try { p = audio.ensure(); } catch (e) { p = Promise.reject(e); }
      return Promise.resolve(p).then(function (x) { renderTransport(); return x; }, function (e) { renderTransport(); throw e; });
    }

    // ---------------------------------------------------------------- bundle
    function loadInfo() {
      return api.get("/api/product/info").then(function (j) {
        S.info = j; S.fatal = null;
        S.bundle = core.normBundle(j && j.bundle);
        if (!S.bundle.songs.length) { S.song = null; S.tb = null; renderAll(); return; }
        chooseSong(S.bundle.songs[0].id, true);
      }, function (e) { S.fatal = errMsg(e); renderAll(); });
    }
    function chooseSong(id, first) {
      var song = core.findById(S.bundle.songs, id) || S.bundle.songs[0];
      if (!song) return;
      if (S.song && S.song.id === song.id && !first) return;
      S.song = song; S.analysis = null; S.phraseIdx = 0; S.seenEvents = null; S.tbMsg = null;
      var tb = song.timebases[0];
      var pk = core.pickInTimebase(tb, { vocal: S.recipe.vocal, accompaniment: S.recipe.acc });
      S.tb = tb; S.recipe = { vocal: pk.vocal, acc: pk.accompaniment };
      // solo / mute keys name files of the old song: clear them. Playback continues: the engine keeps the old song
      // sounding until the new one is decoded, then starts it from its beginning.
      S.mix = { solo: {}, mute: {} }; if (audio.setMix) audio.setMix(S.mix);
      audio.load(tb, { position: 0, recipe: { vocal: S.recipe.vocal, acc: S.recipe.acc, rain: rainOn() } });
      prefetchCurrent();
      api.get("/api/product/analysis?song=" + encodeURIComponent(song.id)).then(function (a) {
        if (S.song === song) { S.analysis = a || {}; renderAll(); }
      }, function () { if (S.song === song) { S.analysis = {}; renderAll(); } });
      if (S.context && !S.userChose) applySuggestion(false);
      if (!first) loadContext();
      renderAll();
    }
    function prefetchCurrent() {
      if (!S.tb || !audio.prefetch) return;
      var v = core.findById(S.tb.vocals, S.recipe.vocal), a = core.findById(S.tb.accompaniments, S.recipe.acc);
      if (v) audio.prefetch(v.url);
      if (a) audio.prefetch(a.url);
    }
    function curAcc() { return S.tb ? core.findById(S.tb.accompaniments, S.recipe.acc) : null; }
    function curVocal() { return S.tb ? core.findById(S.tb.vocals, S.recipe.vocal) : null; }
    function duration() { return (S.tb && S.tb.duration_s) || audio.duration() || 0; }

    function chooseVoice(id) {
      S.userChose = true; S.recipe.vocal = id; S.tbMsg = null;
      audio.setRecipe({ vocal: id });
      renderAll();
    }
    function chooseBacking(id) {
      S.userChose = true; S.recipe.acc = id; S.tbMsg = null;
      audio.setRecipe({ acc: id, rain: rainOn() });
      renderAll();
    }
    // switch timebase keeping the musical place; vocal / backing kept when the new timebase has them
    function chooseTimebase(id, byUser) {
      if (!S.song) return;
      var tb = core.findById(S.song.timebases, id);
      if (!tb || tb === S.tb) return;
      if (byUser) S.userChose = true;
      var old = S.tb;
      var pk = core.pickInTimebase(tb, { vocal: S.recipe.vocal, accompaniment: S.recipe.acc });
      S.tbMsg = null;
      if (pk.vocalFellBack) S.tbMsg = t("tb_fell_back", { name: L(core.findById(old.vocals, S.recipe.vocal)), to: L(core.findById(tb.vocals, pk.vocal)) });
      else if (pk.accFellBack) S.tbMsg = t("tb_fell_back", { name: L(core.findById(old.accompaniments, S.recipe.acc)), to: L(core.findById(tb.accompaniments, pk.accompaniment)) });
      S.tb = tb; S.recipe = { vocal: pk.vocal, acc: pk.accompaniment };
      var recipe = { vocal: pk.vocal, acc: pk.accompaniment, rain: rainOn() };
      if (audio.playing()) {
        audio.load(tb, { recipe: recipe, mapFn: function (p) { return core.mapPosition(p, old, tb); } });
      } else {
        audio.load(tb, { recipe: recipe, position: core.mapPosition(audio.position(), old, tb) });
      }
      S.mix = { solo: {}, mute: {} }; audio.setMix(S.mix);
      renderAll();
    }
    // apply a recipe {timebase, vocal, accompaniment} if it exists in the loaded bundle
    function applyRecipe(r, byUser) {
      if (!r || !S.song) return false;
      if (r.timebase && core.findById(S.song.timebases, r.timebase) && r.timebase !== S.tb.id) chooseTimebase(r.timebase, byUser);
      var v = core.findById(S.tb.vocals, r.vocal), a = core.findById(S.tb.accompaniments, r.accompaniment);
      if (v) S.recipe.vocal = v.id;
      if (a) S.recipe.acc = a.id;
      if (byUser) S.userChose = true;
      if (v && a) S.tbMsg = null;
      audio.setRecipe({ vocal: S.recipe.vocal, acc: S.recipe.acc, rain: rainOn() });
      prefetchCurrent();
      renderAll();
      return true;
    }
    // At load the suggestion only picks voice and backing inside the version on screen (so every singer stays one
    // press away); its timebase is offered in card 1 ("用这个建议"). Pressing that applies all of it.
    function applySuggestion(byUser) {
      var sg = S.context && S.context.suggestion;
      if (!sg) return;
      if (!byUser && (S.userChose || S.suggestionApplied)) return;
      // the suggestion arrived after Play was pressed: never change the singer under the owner's ears
      if (!byUser && (audio.playing() || audio.waiting())) { S.suggestionApplied = true; renderCard1(); return; }
      var r = byUser ? sg : { timebase: S.tb ? S.tb.id : null, vocal: sg.vocal, accompaniment: sg.accompaniment };
      if (applyRecipe(r, byUser)) S.suggestionApplied = true;
    }

    // ---------------------------------------------------------------- transport
    function togglePlay() {
      if (audio.playing() || audio.waiting()) { audio.pause(); renderTransport(); return; }
      ensureAudio().then(function () {
        if (S.mom) stopMomentum("main");       // one thing owns the speaker
        audio.play();
        renderTransport();
      }, function () { renderTransport(); });
    }
    function seekTo(p) {
      var d = duration();
      if (!(d > 0)) return;
      p = Math.max(0, Math.min(d - 0.05, p));
      audio.seek(p);
      renderNow();
    }

    // ---------------------------------------------------------------- render: top
    function renderTop() {
      if (S.fatal) {
        setText("song-title", "Duet");
        setText("song-meta", t("info_error", { e: S.fatal }));
      } else if (!S.song) {
        setText("song-title", "Duet");
        setText("song-meta", S.bundle ? t("no_song") : "");
      } else {
        var s = S.song;
        setText("song-title", s.title);
        var meta = [s.artist, s.license ? t("licence", { l: s.license }) : ""].filter(Boolean).join(" · ");
        setText("song-meta", meta);
      }
      var multi = S.bundle && S.bundle.songs.length > 1;
      show("song-pick-wrap", !!multi);
      if (multi && EL["song-pick"]) {
        var sel = EL["song-pick"];
        clear(sel);
        S.bundle.songs.forEach(function (s) {
          var o = mk("option", null, s.title); o.value = s.id; if (S.song && s.id === S.song.id) o.selected = true;
          sel.appendChild(o);
        });
      }
      renderGround();
    }
    function renderGround() {
      var d = new Date(nowMs());
      setText("g-weekday", t("wd_" + d.getDay()));
      setText("g-time", core.clockText(d));
      var c = S.context;
      if (!c) { setText("g-place", S.ctxError ? t("ctx_error") : ""); setText("g-weather", t("weather_unknown")); setText("g-dark", t("dark_unknown")); return; }
      setText("g-place", c["location_label_" + S.lang] || c.location_label_zh || c.location_label_en || "");
      var w = c.weather;
      if (w && w.ok) {
        var word = w["label_" + S.lang] || w.label_zh || w.label_en || "";
        setText("g-weather", typeof w.temp_c === "number" ? t("weather_temp", { w: word, c: Math.round(w.temp_c) }) : word);
      } else setText("g-weather", t("weather_unknown"));
      setText("g-dark", c.is_dark === true ? t("dark_yes") : (c.is_dark === false ? t("dark_no") : t("dark_unknown")));
    }

    function segButton(item, checked, sub, onClick) {
      var b = mk("button");
      b.type = "button";
      b.setAttribute("role", "radio");
      b.setAttribute("aria-checked", checked ? "true" : "false");
      b.setAttribute("data-id", item.id);
      b.appendChild(doc.createTextNode ? doc.createTextNode(L(item)) : mk("span", null, L(item)));
      if (sub) b.appendChild(mk("span", "sub", sub));
      b.addEventListener("click", onClick);
      return b;
    }
    // The switches build themselves from whatever lists the current timebase has.
    var switchSig = null;
    function markChecked(box, id) {
      if (!box) return;
      Array.prototype.forEach.call(box.children, mark);
      function mark(b) { if (b.getAttribute) b.setAttribute("aria-checked", b.getAttribute("data-id") === id ? "true" : "false"); }
    }
    function renderSwitches() {
      var vs = EL["voice-sw"], bs = EL["backing-sw"], ts = EL["tb-sw"];
      var sig = S.tb ? [S.lang, S.song.id, S.tb.id, S.tb.vocals.map(function (v) { return v.id; }).join(","),
        S.tb.accompaniments.map(function (a) { return a.id; }).join(","), S.song.timebases.length].join("|") : null;
      if (sig && sig === switchSig) {
        markChecked(vs, S.recipe.vocal); markChecked(bs, S.recipe.acc); markChecked(ts, S.tb.id);
        renderSwitchNotes();
        return;
      }
      switchSig = sig;
      // a rebuild (another version or language) keeps keyboard focus on the same choice
      var fo = doc.activeElement, foBox = fo && fo.parentNode, foId = fo && fo.getAttribute ? fo.getAttribute("data-id") : null;
      var foWhich = foBox === vs ? "vs" : (foBox === bs ? "bs" : (foBox === ts ? "ts" : null));
      if (foWhich) S.timers.refocus = setT(function () {
        var box = { vs: vs, bs: bs, ts: ts }[foWhich];
        var kids = box ? box.children : [];
        var target = null;
        for (var i = 0; i < kids.length; i++) if (kids[i].getAttribute && kids[i].getAttribute("data-id") === foId) target = kids[i];
        target = target || kids[0];
        if (target && target.focus) target.focus();
      }, 0);
      clear(vs); clear(bs); clear(ts);
      if (!S.tb) { show("tb-wrap", false); renderSwitchNotes(); return; }
      var m = core.switchModel(S.tb);
      m.voices.forEach(function (v) {
        var sub = v.kind === "synth" ? t("kind_synth") : null;
        if (vs) vs.appendChild(segButton(v.item, v.id === S.recipe.vocal, sub, function () { ensureAudio(); chooseVoice(v.id); }));
      });
      m.backings.forEach(function (a) {
        if (bs) bs.appendChild(segButton(a.item, a.id === S.recipe.acc, null, function () { ensureAudio(); chooseBacking(a.id); }));
      });
      var tbs = S.song.timebases;
      show("tb-wrap", tbs.length > 1);
      if (tbs.length > 1) tbs.forEach(function (tb) {
        if (ts) ts.appendChild(segButton(tb, tb.id === S.tb.id, null, function () { ensureAudio(); chooseTimebase(tb.id, true); }));
      });
      renderSwitchNotes();
    }
    function renderSwitchNotes() {
      if (!S.tb) { setText("voice-note", ""); setText("backing-note", ""); setText("tb-note", ""); return; }
      var snap = audio.snapshot ? audio.snapshot() : { loading: [], errors: [] };
      function stateOf(item) {
        if (!item) return null;
        if (snap.errors.some(function (x) { return x.url === item.url; })) {
          var er = snap.errors.filter(function (x) { return x.url === item.url; })[0];
          return t("switch_error", { name: L(item), e: er.error });
        }
        if (snap.loading.indexOf(item.url) >= 0) return t("switch_loading", { name: L(item) });
        return null;
      }
      var vNote;
      var acc = curAcc();
      if (S.bundle && S.bundle.isFallback) vNote = t("voice_fallback");
      else if (acc && acc.aligned === false) vNote = t("voice_muted");
      else if (S.tb.vocals.some(function (v) { return v.kind === "converted"; })) vNote = t("voice_note") + " " + t("voice_note_vc");
      else {
        // converted voices may exist in another version of the song (the night version often has only the original)
        var other = S.song.timebases.filter(function (tb) { return tb !== S.tb && tb.vocals.some(function (v) { return v.kind === "converted"; }); })[0];
        vNote = other ? t("voice_note_elsewhere", { tb: L(other) }) : t("voice_note") + " " + t("voice_note_one");
      }
      var vs = stateOf(curVocal());
      setText("voice-note", vs ? vs + " " + vNote : vNote);
      var bNote = acc && acc.aligned === false
        ? t("backing_unaligned", { name: L(acc), s: Math.round(acc.duration_s || 0) || "?" })
        : t("backing_note");
      var bsx = stateOf(acc);
      setText("backing-note", bsx ? bsx + " " + bNote : bNote);
      setText("tb-note", S.tbMsg ? S.tbMsg + " " + t("tb_note") : t("tb_note"));
    }
    function renderTransport() {
      var p = EL["play-btn"];
      if (p) {
        var s = audio.playing() ? t("pause") : (audio.waiting() ? t("loading") : t("play"));
        if (p.textContent !== s) p.textContent = s;
        p.disabled = !S.tb;
      }
      var st = audio.state();
      show("gesture-hint", st === "none" || st === "suspended" || st === "interrupted");
    }

    // ---------------------------------------------------------------- render: now playing
    function recipeNodes(el) {
      clear(el);
      if (!S.tb) return;
      var v = curVocal(), a = curAcc();
      function part(txt, cls) { el.appendChild(mk("span", cls, txt)); }
      function dot() { el.appendChild(mk("span", "sep", " · ")); }
      if (a && a.aligned === false) { part(L(a), "r-backing"); }
      else {
        if (v) { part(L(v), "r-voice"); dot(); }
        if (a) part(L(a), "r-backing");
      }
      dot(); part(L(S.tb), "r-tb");
      if (rainOn()) { dot(); part(L(rainLayer()), "r-backing"); }
    }
    var lastRecipeKey = null;
    function renderNow() {
      var key = [S.lang, S.tb && S.tb.id, S.recipe.vocal, S.recipe.acc, rainOn()].join("|");
      if (key !== lastRecipeKey && EL["now-recipe"]) { lastRecipeKey = key; recipeNodes(EL["now-recipe"]); }
      setText("now-state", audio.playing() ? t("now_h") : (audio.waiting() ? t("loading") : (audio.position() > 0 ? t("now_paused") : t("now_idle"))));
      if (S.mom && !audio.playing()) setText("now-state", t("ramp_owns"));
      var d = duration(), pos = audio.position();
      var un = audio.unalignedPosition ? audio.unalignedPosition() : null;
      if (un) setText("now-time", t("unaligned_pos", { name: L(curAcc()), p: core.fmtTime(un.pos), d: core.fmtTime(un.dur) }));
      else setText("now-time", core.fmtTime(pos) + " / " + core.fmtTime(d));
      if (EL["bar-fill"] && d > 0) EL["bar-fill"].style.width = (Math.min(1, pos / d) * 100).toFixed(2) + "%";
      if (EL.bar) EL.bar.setAttribute("aria-valuenow", d > 0 ? String(Math.round(pos / d * 100)) : "0");
      var ch = S.analysis ? core.chordAt(S.analysis, core.toOrigTime(pos, S.tb)) : null;
      if (!ch && S.analysis) { var ch0 = core.arr(S.analysis.chords)[0]; if (ch0 && core.toOrigTime(pos, S.tb) < core.num(ch0.t, 0)) ch = ch0; }
      setText("now-chord", ch && ch.name ? t("chord", { name: core.transposeChord(ch.name, S.tb ? S.tb.semitones : 0) }) : t("chord_unknown"));
      var c = S.analysis ? core.chorus(S.analysis) : null;
      if (c && d > 0 && EL["bar-chorus"]) {
        var a0 = core.fromOrigTime(c[0], S.tb) / d, a1 = core.fromOrigTime(c[1], S.tb) / d;
        EL["bar-chorus"].style.left = (a0 * 100).toFixed(2) + "%";
        EL["bar-chorus"].style.width = (Math.max(0, a1 - a0) * 100).toFixed(2) + "%";
        show("bar-chorus", true);
      } else show("bar-chorus", false);
      var b = S.bundle;
      if (!b || !S.song) setText("now-source", S.fatal ? t("info_error", { e: S.fatal }) : t("no_song"));
      else if (b.isFallback) setText("now-source", t("src_fallback"));
      else setText("now-source", t("src_bundle", { rev: b.revision == null ? "?" : b.revision, date: String(b.created || "").slice(0, 16).replace("T", " ") }));
      if (S.newer && b && S.song) setText("now-source", EL["now-source"].textContent + " " + t("src_newer", { rev: S.newer.revision == null ? "?" : S.newer.revision }));
      renderTransport();
    }

    // ---------------------------------------------------------------- card 1: here and now
    function rainLayer() { return S.tb ? core.findById(S.tb.layers, "rain") : null; }
    function raining() { var w = S.context && S.context.weather; return !!(w && w.ok && w.raining); }
    function rainOn() {
      if (!rainLayer()) return false;
      if (S.rainMode === "on") return true;
      if (S.rainMode === "off") return false;
      return raining();
    }
    function applyRain() { audio.setRecipe({ rain: rainOn() }); renderNow(); }
    function loadContext() {
      // the suggestion is for the song on screen (?song=); an answer for a song no longer on screen is dropped
      var forSong = S.song ? S.song.id : null;
      return api.get("/api/product/context" + (forSong ? "?song=" + encodeURIComponent(forSong) : "")).then(function (c) {
        if (forSong && S.song && S.song.id !== forSong) return;
        var wasRain = rainOn();
        S.context = c; S.ctxError = null;
        if (!S.suggestionApplied && !S.userChose && S.song) applySuggestion(false);
        if (rainOn() !== wasRain) applyRain();
        renderGround(); renderCard1();
      }, function (e) { S.ctxError = errMsg(e); renderGround(); renderCard1(); });
    }
    function renderCard1() {
      var c = S.context;
      var bandWord = c && (c["time_band_" + S.lang] || (c.time_band && text.DICT["band_" + c.time_band] ? t("band_" + c.time_band) : c.time_band));
      setText("c1-state", bandWord ? t("c1_band", { b: bandWord }) : (S.ctxError ? t("ctx_error") : ""));
      var sg = c && c.suggestion;
      if (sg && S.song) {
        var tb = core.findById(S.song.timebases, sg.timebase) || S.tb;
        setText("c1-suggest", t("c1_suggest", { r: core.recipeWords(tb, sg.vocal, sg.accompaniment, S.lang, false) }));
        var reasons = core.arr(sg["reasons_" + S.lang] || sg.reasons_zh).join(S.lang === "en" ? "; " : "；");
        setText("c1-suggest-why", (reasons ? reasons : "") + (sg.learned ? (reasons ? " " : "") + t("c1_learned") : ""));
        show("c1-use", true);
      } else { setText("c1-suggest", ""); setText("c1-suggest-why", ""); show("c1-use", false); }
      setText("c1-chime", S.chimeOn ? t("c1_chime_on") : t("c1_chime_off"));
      if (EL["c1-chime"]) EL["c1-chime"].setAttribute("aria-pressed", S.chimeOn ? "true" : "false");
      var hasRain = !!rainLayer();
      show("c1-rain", hasRain);
      setText("c1-rain", S.rainMode === "on" ? t("c1_rain_on") : (S.rainMode === "off" ? t("c1_rain_off") : t("c1_rain_auto")));
      if (EL["c1-rain"]) EL["c1-rain"].setAttribute("aria-pressed", S.rainMode === "auto" ? "false" : "true");
      // rain: always a visible reason while it plays
      if (rainOn()) S.why.c1rain = S.rainMode === "on" ? { key: "c1_rain_why_manual" } : { key: "c1_rain_why_auto" };
      else S.why.c1rain = null;
      renderWhy();
    }
    // one line of the song on the box-synth voice; kind: "hour" | "manual"
    function playLine(kind, hour) {
      var a = S.analysis;
      if (!a || !core.phraseCount(a)) { setWhy("c1", "c1_no_melody"); return { played: false }; }
      var h = hour != null ? hour : new Date(nowMs()).getHours();
      var shift = core.registerShift(h);
      var idx = S.phraseIdx;
      var notes = core.phraseNotes(a, idx).map(function (n) { return { t: n.t, dur: n.dur, midi: core.fitRegister(n.midi, shift) }; });
      var time = kind === "hour" ? core.pad2(h) + ":00" : clockNow();
      var r = audio.phrase(notes, {});
      if (!r || !r.played) {
        setWhy("c1", kind === "hour" ? "c1_missed_locked" : "c1_missed_manual", { time: time });
        return { played: false, missed: true };
      }
      reportNow("chime", time);
      S.phraseIdx = (idx + 1) % Math.max(1, core.phraseCount(a));
      setWhy("c1", kind === "hour" ? "c1_why_chime" : "c1_why_manual", { time: time, n: idx + 1 });
      return { played: true };
    }
    function tick() {
      renderGround();
      reportNow();
      var ev = chime.check(nowMs(), { enabled: S.chimeOn, audioRunning: audio.running() });
      if (!ev) return;
      var time = core.pad2(ev.hour) + ":00";
      if (ev.kind === "fire") playLine("hour", ev.hour);
      else setWhy("c1", ev.reason === "late" ? "c1_missed_late" : "c1_missed_locked", { time: time });
    }

    // ---------------------------------------------------------------- card 2: small things add up
    function loadDay() {
      return api.get("/api/product/day").then(function (d) {
        var prev = S.seenEvents;
        S.day = d;
        var evs = core.arr(d && d.events);
        if (prev !== null && evs.length > prev + S.myEvents) {
          // something else (the shell tool, a git hook) finished a thing: play its note, with its reason
          var e = evs[evs.length - 1];
          var m = core.melodyNote(S.analysis, e.note_index);
          var r = m == null ? { played: false } : audio.note(core.fitRegister(m, 0), { dur: 0.6 });
          var when = String(e.t || "").slice(11, 16) || clockNow();
          if (r.played) setWhy("c2", "c2_why_other", { time: when, label: e.label || "?", n: evs.length });
          else if (m != null) setWhy("c2", "c2_missed_other", { time: when, label: e.label || "?", n: evs.length });
        }
        S.seenEvents = evs.length; S.myEvents = 0;
        renderCard2();
      }, function () { renderCard2(); });
    }
    function postDone() {
      S.myEvents++;
      return api.post("/api/product/event", { type: "done", label: "page button", simulated: false }).then(function (r) {
        var m = core.melodyNote(S.analysis, r && r.note_index);
        var count = r && r.count;
        if (m == null) setWhy("c2", "c2_no_melody");
        else {
          var res = audio.note(core.fitRegister(m, 0), { dur: 0.6 });
          if (res.played) setWhy("c2", "c2_why_event", { time: clockNow(), n: count });
          else setWhy("c2", "missed_note", { time: clockNow() });
          reportNow("note", count + "/" + ((r && r.threshold) || (S.day && S.day.threshold) || "?"));
        }
        if (S.day) { S.day.count = count; S.day.bloom_ready = !!(r && r.bloom_ready); if (r && r.threshold) S.day.threshold = r.threshold; }
        renderCard2();
        return loadDay();
      }, function (e) { S.myEvents = Math.max(0, S.myEvents - 1); setWhy("c2", "c2_error", { e: errMsg(e) }); });
    }
    function settle() {
      return api.post("/api/product/settle", {}).then(function (r) {
        var idx = core.arr(r && r.note_indices);
        var notes = [];
        idx.forEach(function (i, k) {
          var m = core.melodyNote(S.analysis, i);
          if (m != null) notes.push({ t: k * 0.32, dur: 0.45, midi: core.fitRegister(m, 0) });
        });
        var res = notes.length ? audio.phrase(notes, {}) : { played: true, seconds: 0 };
        if (!res.played) { setWhy("c2", "missed_note", { time: clockNow() }); loadDay(); return; }
        var ch = S.analysis ? core.chorus(S.analysis) : null;
        reportNow(r && r.bloom && ch ? "bloom" : "settle", idx.length + " notes");
        if (r && r.bloom && ch) {
          setWhy("c2", "c2_why_bloom", { n: idx.length, r: core.recipeWords(S.tb, S.recipe.vocal, S.recipe.acc, S.lang, rainOn()) });
          S.timers.bloom = setT(function () { bloom(ch); }, Math.round((res.seconds || 0) * 1000) + 150);
        } else if (r && r.bloom && !ch) setWhy("c2", "c2_no_chorus");
        else setWhy("c2", "c2_why_settle", { n: idx.length });
        loadDay();
      }, function (e) { setWhy("c2", "c2_error", { e: errMsg(e) }); });
    }
    // opens into the chorus with the sung voice in the current recipe
    function bloom(ch) {
      if (S.mom) stopMomentum("main");
      audio.seek(core.fromOrigTime(ch[0], S.tb));
      if (!audio.playing()) audio.play();
      renderTransport();
    }
    function renderCard2() {
      var d = S.day || {};
      var evs = core.arr(d.events), k = core.num(d.threshold, 12) || 12, n = core.num(d.count, evs.length);
      setText("c2-count", t("c2_count", { n: n, k: k }));
      var box = EL["c2-marks"];
      if (box) {
        clear(box);
        var slots = Math.max(k, n);
        for (var i = 0; i < slots; i++) {
          var e = evs[i];
          var cls = "mark" + (i < n ? " on" : "") + (e && e.simulated ? " sim" : "");
          box.appendChild(mk("span", cls));
        }
      }
      var st;
      if (d.settled) st = t("c2_settled");
      else if (S.analysis && !core.chorus(S.analysis)) st = t("c2_no_chorus");
      else if (d.bloom_ready || n >= k) st = t("c2_ready");
      else st = t("c2_short", { k: Math.max(0, k - n) });
      setText("c2-status", st);
    }

    // ---------------------------------------------------------------- card 3: getting started
    function srcWord(src) {
      var m = { mouse: "src_mouse", touch: "src_touch", pen: "src_pen", key: "src_key", device: "src_device" };
      return t(m[src] || "src_mouse");
    }
    function rampRecipe(mode, np) {
      var tbId = mode === "low" ? (core.findById(S.song.timebases, np.timebase) ? np.timebase : (core.findById(S.song.timebases, "night") ? "night" : S.song.timebases[0].id)) : "orig";
      var tb = core.findById(S.song.timebases, tbId) || S.song.timebases[0];
      var pk = core.pickInTimebase(tb, { vocal: S.recipe.vocal, accompaniment: S.recipe.acc });
      var acc = core.findById(tb.accompaniments, pk.accompaniment);
      if (acc && acc.aligned === false) {
        var al = tb.accompaniments.filter(function (a) { return a.aligned !== false; })[0];
        if (al) pk.accompaniment = al.id;
      }
      return { tb: tb, vocal: pk.vocal, acc: pk.accompaniment };
    }
    function mixUrl(rr) {
      return "/api/product/mix?song=" + encodeURIComponent(S.song.id) + "&tb=" + encodeURIComponent(rr.tb.id) +
        "&vocal=" + encodeURIComponent(rr.vocal || "none") + "&acc=" + encodeURIComponent(rr.acc || "") + "&rain=" + (rainOn() && core.findById(rr.tb.layers, "rain") ? 1 : 0);
    }
    function startMomentum(mode, src) {
      if (!S.song) return;
      var isDevice = src === "device";
      var path = isDevice ? "/api/product/button" : "/api/product/momentum";
      var body = isDevice ? { press: mode === "low" ? "long" : "short", simulated: true, demo: S.demo }
        : { action: mode, demo: S.demo };
      ensureAudio().then(null, function () { /* shown by the hint */ });
      if (audio.unlockRamp) audio.unlockRamp();
      return api.post(path, body).then(function (r) {
        if (r && r.mode === "idle") {
          // the box button toggles on the server: a short press while a ramp runs is "stop"
          audio.stopRamp();
          endMomentumLocal();
          setWhy("c3", "c3_why_stop_press", { time: clockNow(), src: srcWord(src) });
          return;
        }
        var m = (r && (r.mode === "start" || r.mode === "low")) ? r.mode : mode;
        var demo = r && typeof r.demo === "boolean" ? r.demo : S.demo;
        var np = core.normPlan(r && r.plan, m, demo);
        var elapsed = core.num(r && r.elapsed_s, 0);
        var rr = rampRecipe(m, np);
        var at = core.rampAt(np, elapsed);
        if (audio.playing() || audio.waiting()) audio.pause();       // one thing owns the speaker
        S.mom = { mode: m, np: np, t0: nowMs() - elapsed * 1000, src: src, demo: demo, rate: at.rate, fading: false, tb: rr.tb, rr: rr };
        if (S.timers.ramp) clearI(S.timers.ramp);
        S.timers.ramp = setI(rampTick, RAMP_TICK_MS);
        if (S.timers.act) clearI(S.timers.act);
        S.activity = null;
        S.timers.act = setI(loadActivity, ACTIVITY_MS);
        loadActivity();
        var whyKey = m === "low" ? "c3_why_low" : "c3_why_start";
        var extras = [];
        if (m === "low" && rr.tb.id !== "night" && !core.findById(S.song.timebases, "night")) extras.push({ key: "c3_no_night" });
        if (rr.vocal !== S.recipe.vocal && curVocal()) extras.push({ key: "tb_fell_back", vars: { name: L(curVocal()), to: L(core.findById(rr.tb.vocals, rr.vocal)) } });
        if (demo) extras.push({ key: "c3_demo_running" });
        S.why.c3 = { key: whyKey, vars: { time: clockNow(), src: srcWord(src), r: at.rate.toFixed(2) }, extras: extras };
        renderWhy();
        return Promise.resolve(audio.startRamp(mixUrl(rr), at.rate, at.lowpass_hz)).then(function () { renderCard3(); renderNow(); });
      }).then(null, function (e) {
        setWhy("c3", "c3_why_error", { e: errMsg(e) });
        audio.stopRamp();
        endMomentumLocal();
        // the server may already be in start / low: tell it, so the box frame does not show a silent ramp
        api.post("/api/product/momentum", { action: "stop", demo: S.demo }).then(null, function () { /* shown next time */ });
      });
    }
    function rampTick() {
      var M = S.mom;
      if (!M) return;
      var el = (nowMs() - M.t0) / 1000;
      var at = core.rampAt(M.np, el);
      M.rate = at.rate;
      audio.setRampRate(at.rate);
      if (M.np.mode === "low") audio.setRampLowpass(at.lowpass_hz);
      renderCard3();
    }
    function loadActivity() {
      if (!S.mom) return;
      return api.get("/api/product/activity").then(function (a) {
        S.activity = a;
        var M = S.mom;
        if (M && !M.fading && a && a.ok && M.np.fade_after_active_s != null && core.num(a.active_streak_s, 0) >= M.np.fade_after_active_s) {
          M.fading = true;
          audio.fadeRamp(M.np.fade_s || FADE_S);
          setWhy("c3", "c3_why_faded", { s: Math.round(core.num(a.active_streak_s, 0)) });
          S.timers.fadeEnd = setT(function () { if (S.mom === M) stopMomentum("faded"); }, (M.np.fade_s || FADE_S) * 1000 + 300);
        }
        renderCard3();
      }, function (e) { S.activity = { ok: false, reason: errMsg(e) }; renderCard3(); });
    }
    function endMomentumLocal() {
      S.mom = null;
      if (S.timers.ramp) { clearI(S.timers.ramp); S.timers.ramp = null; }
      if (S.timers.act) { clearI(S.timers.act); S.timers.act = null; }
      renderCard3(); renderNow();
    }
    // why: "stop" (the Stop button), "faded" (activity), "main" (main playback took the speaker)
    function stopMomentum(why) {
      var had = !!S.mom;
      audio.stopRamp();
      endMomentumLocal();
      if (why === "stop") setWhy("c3", "c3_why_stop");
      if (had || why === "stop") api.post("/api/product/momentum", { action: "stop", demo: S.demo }).then(null, function () { /* shown next time */ });
    }
    function renderCard3() {
      var M = S.mom;
      setText("c3-mode", M ? (M.mode === "low" ? t("c3_mode_low") : t("c3_mode_start")) + (M.demo ? " " + t("c3_demo_tag") : "") : t("c3_mode_idle"));
      setText("c3-rate", t("c3_rate", { r: (M ? M.rate : 1).toFixed(2) }));
      var a = S.activity;
      if (!M) setText("c3-activity", "");
      else if (a && a.ok) setText("c3-activity", t("c3_activity", { idle: Math.round(core.num(a.idle_s, 0)), streak: Math.round(core.num(a.active_streak_s, 0)) }));
      else if (a) setText("c3-activity", t("c3_activity_off", { r: a.reason || "?" }));
      else setText("c3-activity", "");
      if (EL["c3-stop"]) EL["c3-stop"].disabled = !M;
      if (EL["c3-demo"]) EL["c3-demo"].checked = S.demo;
    }

    // ---------------------------------------------------------------- card 4: it remembers
    function loadMemory() {
      return api.get("/api/product/memory").then(function (m) { S.memory = m; S.memCount = undefined; renderCard4(); }, function () { renderCard4(); });
    }
    function recipeObj() {
      return { timebase: S.tb ? S.tb.id : null, vocal: S.recipe.vocal, accompaniment: S.recipe.acc, rain: rainOn() };
    }
    function feedback(verdict) {
      if (!S.song) return;
      var words = core.recipeWords(S.tb, S.recipe.vocal, S.recipe.acc, S.lang, rainOn());
      return api.post("/api/product/feedback", { song: S.song.id, recipe: recipeObj(), verdict: verdict }).then(function (r) {
        if (S.memory && typeof r.memory_count === "number") S.memory.count = r.memory_count;
        S.memCount = typeof r.memory_count === "number" ? r.memory_count : S.memCount;
        if (verdict === "change" && r && r.suggestion) {
          applyRecipe(r.suggestion, true);
          setWhy("c4", "c4_why_change", { time: clockNow(), r: core.recipeWords(S.tb, S.recipe.vocal, S.recipe.acc, S.lang, rainOn()) });
        } else if (verdict === "good") setWhy("c4", "c4_why_good", { time: clockNow(), r: words });
        else setWhy("c4", "c4_why_change", { time: clockNow(), r: words });
        if (S.context && r && r.suggestion) S.context.suggestion = r.suggestion;
        renderCard1();
        return loadMemory();
      }, function (e) { setWhy("c4", "c4_error", { e: errMsg(e) }); });
    }
    function echo() { return S.memory && S.memory.echo ? S.memory.echo : null; }
    function bringEcho() {
      var e = echo();
      if (!e) return;
      ensureAudio();
      applyRecipe(e.recipe, true);
      reportNow("echo", e.date);
      setWhy("c4", "c4_why_echo", { date: e.date, r: core.recipeWords(S.tb, S.recipe.vocal, S.recipe.acc, S.lang, rainOn()) });
    }
    function memCount() {
      if (typeof S.memCount === "number") return S.memCount;
      if (S.memory && typeof S.memory.count === "number") return S.memory.count;    // entries holds only the last 100
      var en = S.memory && S.memory.entries;
      return Array.isArray(en) ? en.length : (typeof en === "number" ? en : 0);
    }
    function renderCard4() {
      var e = echo();
      show("c4-echo", !!e);
      show("c4-no-echo", !e);
      if (e) setText("c4-echo-date", t("c4_echo", { date: e.date }));
      var n = memCount();
      setText("c4-count", n ? t("c4_count", { n: n }) : "");
    }

    // ---------------------------------------------------------------- why lines
    function renderWhy() {
      setText("c1-why", whyText(S.why.c1, "c1_why_none"));
      show("c1-rain-why-wrap", !!S.why.c1rain || (!rainLayer() && S.rainMode !== "auto"));
      setText("c1-rain-why", S.why.c1rain ? t(S.why.c1rain.key) : t("c1_rain_none"));
      setText("c2-why", whyText(S.why.c2, "c2_why_none"));
      var w3 = S.why.c3;
      setText("c3-why", w3 ? [t(w3.key, w3.vars)].concat((w3.extras || []).map(function (x) { return t(x.key, x.vars); })).join(" ") : t("c3_why_none"));
      setText("c4-why", whyText(S.why.c4, "c4_why_none"));
    }

    // ---------------------------------------------------------------- device preview
    function loadDevice() {
      return api.get("/api/product/device").then(function (d) { S.device = d; S.deviceError = false; renderDevice(); },
        function () { S.deviceError = true; renderDevice(); });
    }
    function sizeCanvas(c, cssW, cssH) {
      var dpr = Math.max(1, Math.min(3, core.num(win.devicePixelRatio, 1)));
      var w = Math.round(cssW * dpr), h = Math.round(cssH * dpr);
      if (c.width !== w) c.width = w;
      if (c.height !== h) c.height = h;
      return dpr;
    }
    function renderDevice() {
      var c = EL["oled-canvas"];
      var d = S.device;
      if (c && c.getContext) {
        var dpr = sizeCanvas(c, 384, 192);
        var g = c.getContext("2d");
        if (g) {
          g.setTransform(dpr, 0, 0, dpr, 0, 0);
          g.fillStyle = core.PALETTE.oled_bg;
          g.fillRect(0, 0, 384, 192);
          g.fillStyle = core.PALETTE.oled_px;
          g.font = "26px ui-monospace, Menlo, Consolas, monospace";
          g.textBaseline = "middle";
          var lines = d && Array.isArray(d.oled) ? d.oled : (S.deviceError ? ["", "no frame", "", ""] : []);
          for (var i = 0; i < 4; i++) g.fillText(String(lines[i] || "").slice(0, 21), 12, 24 + i * 48);
        }
      }
      var rgb = d && Array.isArray(d.rgb) ? d.rgb : null, mode = d && d.rgb_mode ? d.rgb_mode : "off";
      var light = EL["rgb-light"];
      if (light) {
        light.style.background = (mode !== "off" && core.softLight(rgb)) || core.PALETTE.card;
        if (light.classList) light.classList.toggle("breathe", mode === "breathe");
      }
      setText("rgb-text", t("dev_light", { m: t("rgb_" + (mode === "steady" || mode === "breathe" ? mode : "off")) }) +
        (d && d.source === "page" ? " " + t("dev_src_page") : (d && d.source === "suggestion" ? " " + t("dev_src_suggestion") : "")));
      var fw = d && d.firmware;
      setText("dev-fw", S.deviceError ? t("dev_error") : (fw ? (fw["note_" + S.lang] || fw.note_zh || fw.note_en || "") : ""));
    }

    // ---------------------------------------------------------------- inspector
    function loadPlugins() {
      if (S.plugins) return;
      api.get("/api/product/plugins").then(function (p) { S.plugins = p; renderInspector(); },
        function () { S.plugins = { error: true }; renderInspector(); });
    }
    function renderInspector() {
      var box = EL["insp-plugins"];
      if (box) {
        clear(box);
        var P = S.plugins;
        if (P && P.error) box.appendChild(mk("p", "note", t("plugins_error")));
        else if (P) core.arr(P.layers).forEach(function (layer) {
          var col = mk("div", "insp-col");
          col.appendChild(mk("h3", null, layer["name_" + S.lang] || layer.name_zh || layer.id));
          core.arr(layer.plugins).forEach(function (pl) {
            var d = mk("div", "plug");
            var head = mk("p");
            head.appendChild(mk("span", "plug-name", pl["name_" + S.lang] || pl.name_zh || pl.id));
            var st = String(pl.status || "");
            head.appendChild(mk("span", "chip st-" + st, t("st_" + st)));
            d.appendChild(head);
            var wh = pl.where ? t("where_" + pl.where) : "";
            d.appendChild(mk("p", "note", [wh, pl["detail_" + S.lang] || pl.detail_zh || ""].filter(Boolean).join(" · ")));
            var io = pl["io_" + S.lang] || pl.io_zh;
            if (io) d.appendChild(mk("p", "note", io));
            col.appendChild(d);
          });
          box.appendChild(col);
        });
      }
      var rows = EL["api-rows"];
      if (rows) {
        clear(rows);
        var A = S.plugins && core.arr(S.plugins.api);
        if (A && A.length) A.forEach(function (r) {
          var tr = mk("tr"), td1 = mk("td"), td2 = mk("td", null, r[S.lang] || r.zh || "");
          td1.appendChild(mk("code", null, r.route || ""));
          tr.appendChild(td1); tr.appendChild(td2); rows.appendChild(tr);
        });
        else { var tr0 = mk("tr"); tr0.appendChild(mk("td", null, S.plugins ? t("api_empty") : "")); rows.appendChild(tr0); }
      }
      renderMixer();
      renderSources();
      renderTension();
    }
    function mixTracks() {
      if (!S.tb) return [];
      var out = [];
      S.tb.vocals.forEach(function (x) { out.push({ key: "vocal:" + x.id, role: "vocal", item: x }); });
      S.tb.accompaniments.forEach(function (x) { out.push({ key: "acc:" + x.id, role: "acc", item: x }); });
      S.tb.layers.forEach(function (x) { out.push({ key: "layer:" + x.id, role: "layer", item: x }); });
      S.tb.stems_extra.forEach(function (x) { out.push({ key: "stem:" + x.id, role: "stem", item: x }); });
      return out;
    }
    function renderMixer() {
      var box = EL.mixer;
      if (!box) return;
      clear(box);
      var tr = mixTracks();
      if (!tr.length) { box.appendChild(mk("p", "note", t("mixer_empty"))); return; }
      tr.forEach(function (x) {
        var row = mk("div", "mixer-row r-" + x.role);
        row.appendChild(mk("span", "m-name", L(x.item)));
        row.appendChild(mk("span", "m-role", t("role_" + x.role)));
        var mu = mk("button", "btn", t("mute")); mu.type = "button";
        mu.setAttribute("aria-pressed", S.mix.mute[x.key] ? "true" : "false");
        mu.addEventListener("click", function () { S.mix.mute[x.key] = !S.mix.mute[x.key]; audio.setMix(S.mix); renderMixer(); });
        var so = mk("button", "btn", t("solo")); so.type = "button";
        so.setAttribute("aria-pressed", S.mix.solo[x.key] ? "true" : "false");
        so.addEventListener("click", function () { ensureAudio(); S.mix.solo[x.key] = !S.mix.solo[x.key]; audio.setMix(S.mix); renderMixer(); });
        row.appendChild(mu); row.appendChild(so);
        box.appendChild(row);
      });
    }
    function renderSources() {
      var box = EL.sources;
      if (!box) return;
      clear(box);
      var s = S.song, b = S.bundle;
      if (s) {
        box.appendChild(mk("p", null, t("srcs_song", { t: s.title, a: s.artist || "?", l: s.license || "?" })));
        if (s.attribution) box.appendChild(mk("p", "note", s.attribution));
        if (s.source_url) box.appendChild(mk("p", "note", s.source_url));
      }
      function list(title, items, fmt) {
        box.appendChild(mk("h3", null, title));
        var ul = mk("ul");
        if (!items.length) ul.appendChild(mk("li", null, t("srcs_none")));
        items.forEach(function (it) { ul.appendChild(mk("li", null, fmt(it))); });
        box.appendChild(ul);
      }
      if (b) {
        list(t("srcs_models"), b.models, function (m) {
          return [m.name || m.id, m["role_" + S.lang] || m.role_zh || "", m.license || "", m.ran_on || ""].filter(Boolean).join(" · ");
        });
        list(t("srcs_refs"), b.refs, function (r) {
          return [r.id, r["description_" + S.lang] || r.description_zh || "", r.license || "", r.attribution || ""].filter(Boolean).join(" · ");
        });
        list(t("srcs_notes"), core.arr(b["notes_" + S.lang]).length ? b["notes_" + S.lang] : b.notes_zh, function (n) { return String(n); });
      }
    }
    // the curve with chord names, and a playhead at the current place (orig-timebase seconds)
    function renderTension() {
      var c = EL["tension-canvas"];
      var a = S.analysis;
      var ten = a ? core.arr(a.tension) : [];
      show("tension-empty", !ten.length);
      if (!c || !c.getContext) return;
      var cssW = Math.max(200, core.num(c.clientWidth, 600) || 600), cssH = 180;
      var dpr = sizeCanvas(c, cssW, cssH);
      var g = c.getContext("2d");
      if (!g) return;
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.fillStyle = core.PALETTE.bg; g.fillRect(0, 0, cssW, cssH);
      if (!ten.length) return;
      var dOrig = core.toOrigTime(duration(), S.tb) || core.num(ten[ten.length - 1][0], 1) || 1;
      var x = function (tt) { return tt / dOrig * cssW; }, y = function (v) { return 28 + (1 - v) * (cssH - 40); };
      g.strokeStyle = core.PALETTE.trigger; g.lineWidth = 2; g.beginPath();
      ten.forEach(function (p, i) {
        var px = x(core.num(p && p[0], 0)), py = y(core.clamp(core.num(p && p[1], 0), 0, 1));
        if (i) g.lineTo(px, py); else g.moveTo(px, py);
      });
      g.stroke();
      g.fillStyle = core.PALETTE.text; g.font = "13px -apple-system, Helvetica, Arial, sans-serif"; g.textBaseline = "top";
      var lastX = -1e9;
      core.arr(a.chords).forEach(function (ch) {
        var px = x(core.num(ch && ch.t, 0));
        if (px - lastX < 34) return;
        lastX = px;
        g.fillText(core.transposeChord(ch.name || "", S.tb ? S.tb.semitones : 0), px + 2, 4);
      });
      var ph = x(core.toOrigTime(audio.position(), S.tb));
      g.strokeStyle = core.PALETTE.text; g.lineWidth = 1;
      g.beginPath(); g.moveTo(ph, 22); g.lineTo(ph, cssH); g.stroke();
    }
    // redraw at most once a second, only while the Inspector is open and the song plays
    function renderTensionPlayhead() {
      if (!S.inspOpen || !audio.playing()) return;
      S.thTick = (S.thTick || 0) + 1;
      if (S.thTick % 4 === 0) renderTension();
    }

    // ---------------------------------------------------------------- self-check line
    function writeSelfCheck() {
      if (S.selfChecked) return;
      S.selfChecked = true;
      var nav = win.navigator || {}, cv = {};
      ["oled-canvas", "tension-canvas"].forEach(function (id) {
        var c = EL[id]; if (c) cv[id] = { css: [core.num(c.clientWidth, 0), core.num(c.clientHeight, 0)], backing: [core.num(c.width, 0), core.num(c.height, 0)] };
      });
      var line = "selfcheck product " + JSON.stringify({
        ua: String(nav.userAgent || ""), dpr: core.num(win.devicePixelRatio, null),
        viewport: [core.num(win.innerWidth, null), core.num(win.innerHeight, null)], canvases: cv,
        audio: audio.info ? audio.info() : null, gestured: S.gestured, lang: S.lang,
        bundle: S.bundle ? { source: S.bundle.source, revision: S.bundle.revision, songs: S.bundle.songs.length } : null,
        missing_ids: missing.slice(0, 30)
      });
      var p = api.post("/api/product/clientlog", { msg: line, line: line });
      if (p && p.then) p.then(null, function () { /* best effort */ });
    }

    // ---------------------------------------------------------------- what the page plays, told to the server
    // POST /api/product/now on every change of recipe or state, and every 30 s while playing; the device frame
    // (OLED lines 2 and 4, the light) follows it. state: a transient one ("chime", "note", ...) or, from the tick,
    // "playing" / "idle" (a running ramp reports its own mode).
    var nowSig = null, nowLast = -1e12;
    function reportNow(state, detail) {
      if (!S.song || !S.tb || !S.recipe.vocal || !S.recipe.acc) return;
      var playing = !!(audio.playing() || (S.mom && true));
      var st = state || (S.mom ? S.mom.mode : (audio.playing() ? "playing" : "idle"));
      var rec = recipeObj();
      if (S.mom && S.mom.rr && S.mom.rr.vocal && S.mom.rr.acc) {
        // the tempo ramp plays its own mix (night version for a hold): report that one
        rec = { timebase: S.mom.rr.tb.id, vocal: S.mom.rr.vocal, accompaniment: S.mom.rr.acc,
          rain: !!(rainOn() && core.findById(S.mom.rr.tb.layers, "rain")) };
      }
      var body = { song: S.song.id, recipe: rec, playing: playing, state: st, detail: detail == null ? null : String(detail) };
      var sig = JSON.stringify(body);
      // a heartbeat every 30 s even when idle: the server forgets a report after 2 minutes
      if (!state && sig === nowSig && nowMs() - nowLast < 30000) return;
      nowSig = sig; nowLast = nowMs();
      var p = api.post("/api/product/now", body);
      if (p && p.then) p.then(function () { if (!doc.hidden) loadDevice(); }, function () { /* the frame falls back to the suggestion */ });
    }
    // a newer bundle on the server: say so (the page keeps playing the one it loaded until a reload)
    function checkBundle() {
      return api.get("/api/product/info").then(function (j) {
        var b = j && j.bundle;
        if (b && S.bundle && b.stamp && b.stamp !== S.bundle.stamp) { S.newer = { stamp: b.stamp, revision: b.revision }; renderNow(); }
      }, function () { /* next minute */ });
    }
    // a ramp the server still thinks is running, left by a page that was reloaded: this page has no such sound
    function stopStaleMomentum() {
      var p = api.get("/api/product/momentum");
      if (p && p.then) p.then(function (m) {
        if (m && (m.mode === "start" || m.mode === "low") && !S.mom) api.post("/api/product/momentum", { action: "stop" }).then(null, function () {});
      }, function () { /* fine */ });
    }

    var ui = {
      init: init, reportNow: reportNow, S: S, EL: EL, missing: missing, tick: tick, playLine: playLine, postDone: postDone, settle: settle,
      chooseVoice: chooseVoice, chooseBacking: chooseBacking, chooseTimebase: chooseTimebase, setLang: setLang,
      startMomentum: startMomentum, stopMomentum: stopMomentum, rampTick: rampTick, loadActivity: loadActivity,
      feedback: feedback, bringEcho: bringEcho, loadInfo: loadInfo, loadContext: loadContext, loadDay: loadDay,
      loadMemory: loadMemory, renderAll: renderAll, togglePlay: togglePlay, IDS: IDS, writeSelfCheck: writeSelfCheck
    };
    return ui;
  }

  DuetP.ui = { make: make, IDS: IDS };
  if (typeof module !== "undefined" && module.exports) module.exports = DuetP.ui;

  // browser start
  if (typeof window !== "undefined" && root.document && !root.__DUETP_NO_AUTOSTART__) {
    var start = function () {
      DuetP.ui.instance = make({
        document: root.document, window: root, api: DuetP.api, audio: DuetP.audio, core: DuetP.core, text: DuetP.text,
        location: root.location, history: root.history
      }).init();
    };
    if (root.document.readyState === "loading") root.document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : globalThis);
