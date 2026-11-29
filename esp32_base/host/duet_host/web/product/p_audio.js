/* Duet product page: window.DuetP.audio — the Web Audio engine (contract section 6.3).
 *
 * Graph (built in ensure(), on the first user gesture, never before):
 *   per started file:  BufferSource -> its own GainNode -> mainBus
 *   box-synth notes:   Oscillators -> lowpass -> envelope gain -> synthBus
 *   tempo ramp:        <audio> -> MediaElementSource (once per element) -> rampFilter -> rampGain
 *   mainBus, synthBus, rampGain -> master -> compressor (gentle limiter) -> destination
 *
 * One clock: while playing, position = (ctx.currentTime - t0) mod duration. Every aligned file of the timebase
 * is started with start(when, positionAt(when)), so a file chosen later starts at the current position and all
 * files stay sample aligned (they all have the same frame count and loop together over the excerpt).
 *
 * Switching voice or backing never restarts the clock: the new file starts silent at the current position and
 * the gains cross over (setTargetAtTime, about 80 ms); every source that is faded out is also stopped on the
 * context clock 0.35 s later, so after a switch exactly one voice and one backing can be heard. While the new
 * file is still being fetched / decoded the old one keeps sounding (each choice carries a sequence number, so a
 * slow decode of an abandoned choice never takes over).
 *
 * Memory: decoded buffers are cached per URL, at most MAX_DECODED at a time, least recently used dropped first,
 * and everything the current timebase no longer lists is dropped at a timebase or song change. Compressed bytes
 * fetched before the first gesture (prefetch) are kept for at most MAX_BYTES files and dropped once decoded;
 * decodeAudioData gets its own copy because it detaches its input.
 *
 * Pause stops the sources but never suspends the context: the chime and note synth must sound while paused.
 *
 * Node: module.exports is the instance for the real global plus `_make(globalLike, opts)` for tests.
 */
(function () {
  "use strict";
  var root = (typeof window !== "undefined") ? window : (typeof globalThis !== "undefined" ? globalThis : this);
  var DuetP = root.DuetP = root.DuetP || {};

  var TAU = 0.025;          // crossfade time constant: ~80 ms to -30 dB
  var TAU_FAST = 0.008;     // pause / seek
  var STOP_AFTER = 0.35;    // a faded source is stopped this long after its fade starts
  var LEAD = 0.04;          // sources start at now + 40 ms
  var MAX_DECODED = 5;      // 80 s stereo at 44.1 kHz ~ 28 MB decoded: about 140 MB at most
  var MAX_BYTES = 4;

  function makeAudio(g, opts) {
    opts = opts || {};
    var ctx = null, N = null;
    var listeners = [];
    var cache = {};          // url -> {buffer, used}
    var bytes = {};          // url -> {promise, ab}
    var inflight = {};       // url -> Promise<AudioBuffer>
    var errors = {};         // url -> message
    var useTick = 0;

    // current timebase
    var cur = null;          // {tb, tracks: {key: track}, order: [key]}
    var pending = null;      // timebase waiting for its buffers while the old one keeps playing
    var want = { vocal: null, acc: null, rain: false };
    var eff = { vocal: null, acc: null };
    var mix = { solo: {}, mute: {} };
    var seq = 0;

    // clock
    var clock = { running: false, wantPlay: false, t0: 0, paused: 0, dur: 0 };

    // ramp
    var ramp = { el: null, srcNode: null, filter: null, gain: null, playing: false, url: null, token: 0 };

    function emit(what) { listeners.slice().forEach(function (f) { try { f(what); } catch (e) { /* listener */ } }); }

    // ---------------------------------------------------------------- context
    function buildGraph() {
      var n = {};
      n.master = ctx.createGain(); n.master.gain.value = 0.9;
      n.comp = ctx.createDynamicsCompressor();
      try {
        n.comp.threshold.value = -6; n.comp.knee.value = 6; n.comp.ratio.value = 4;
        n.comp.attack.value = 0.005; n.comp.release.value = 0.2;
      } catch (e) { /* defaults are fine */ }
      n.mainBus = ctx.createGain(); n.mainBus.gain.value = 1;
      n.synthBus = ctx.createGain(); n.synthBus.gain.value = 0.5;
      n.mainBus.connect(n.master); n.synthBus.connect(n.master);
      n.master.connect(n.comp); n.comp.connect(ctx.destination);
      N = n;
    }
    function ensure() {
      try {
        if (!ctx) {
          var AC = g.AudioContext || g.webkitAudioContext;
          if (!AC) return Promise.reject(new Error("no Web Audio"));
          try { ctx = new AC({ latencyHint: "interactive" }); } catch (e) { ctx = new AC(); }
          buildGraph();
          if (typeof ctx.addEventListener === "function") ctx.addEventListener("statechange", function () { emit("state"); });
        }
        // "suspended" (no gesture yet, or the browser paused it) and Safari's "interrupted" both need resume()
        var st = String(ctx.state);
        var p = (st !== "running" && st !== "closed" && typeof ctx.resume === "function") ? ctx.resume() : null;
        return Promise.resolve(p).then(function () { emit("state"); apply(); return ctx; });
      } catch (e) { return Promise.reject(e); }
    }
    function state() { return ctx ? String(ctx.state) : "none"; }
    function running() { return !!ctx && ctx.state === "running"; }
    function now() { return ctx ? ctx.currentTime : 0; }

    // ---------------------------------------------------------------- loading
    function fetchBytes(url) {
      if (bytes[url]) return bytes[url].promise;
      if (typeof g.fetch !== "function") return Promise.reject(new Error("no fetch"));
      var keys = Object.keys(bytes);
      if (keys.length >= MAX_BYTES) delete bytes[keys[0]];
      var rec = { promise: null, ab: null };
      rec.promise = Promise.resolve(g.fetch(url)).then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.arrayBuffer();
      }).then(function (ab) { rec.ab = ab; return ab; }, function (e) { delete bytes[url]; throw e; });
      bytes[url] = rec;
      return rec.promise;
    }
    function prefetch(url) { if (url && !cache[url] && !bytes[url]) fetchBytes(url).then(null, function () { /* retried on demand */ }); }
    function decode(ab) {
      var copy = ab.slice(0);
      return new Promise(function (res, rej) {
        var p;
        try { p = ctx.decodeAudioData(copy, res, rej); } catch (e) { rej(e); return; }
        if (p && typeof p.then === "function") p.then(res, rej);
      });
    }
    function getBuffer(url) {
      if (cache[url]) { cache[url].used = ++useTick; return Promise.resolve(cache[url].buffer); }
      if (inflight[url]) return inflight[url];
      if (!ctx) return Promise.reject(new Error("audio not started"));
      var p = fetchBytes(url).then(decode).then(function (buf) {
        delete inflight[url]; delete bytes[url]; delete errors[url];
        cache[url] = { buffer: buf, used: ++useTick };
        evict();
        emit("loaded");
        return buf;
      }, function (e) {
        delete inflight[url];
        errors[url] = String(e && e.message || e);
        emit("error");
        throw e;
      });
      inflight[url] = p;
      emit("loading");
      return p;
    }
    function ready(url) { return !!(url && cache[url]); }

    function neededUrls() {
      var need = {};
      [cur, pending ? pending.set : null].forEach(function (set) {
        if (!set) return;
        set.order.forEach(function (k) {
          var t = set.tracks[k];
          if (t.src || targetOf(set, t) > 0 || (pending && set === pending.set && isRequired(set, t))) need[t.url] = true;
        });
      });
      return need;
    }
    function evict() {
      var need = neededUrls();
      var urls = Object.keys(cache);
      urls.sort(function (a, b) { return cache[a].used - cache[b].used; });
      var n = urls.length;
      for (var i = 0; i < urls.length && n > MAX_DECODED; i++) {
        if (!need[urls[i]]) { delete cache[urls[i]]; n--; }
      }
    }
    function dropNotIn(set) {
      var keep = {};
      if (set) set.order.forEach(function (k) { keep[set.tracks[k].url] = true; });
      Object.keys(cache).forEach(function (u) { if (!keep[u]) delete cache[u]; });
      Object.keys(bytes).forEach(function (u) { if (!keep[u]) delete bytes[u]; });
    }

    // ---------------------------------------------------------------- timebase
    // tb: normalised timebase from DuetP.core.normTimebase
    function makeSet(tb) {
      var set = { tb: tb, tracks: {}, order: [] };
      function add(role, item) {
        if (!item || !item.url) return;
        var k = role + ":" + item.id;
        set.tracks[k] = { key: k, role: role, id: item.id, url: item.url, aligned: item.aligned !== false,
          loop: true, src: null, g: null, startedAt: 0 };
        set.order.push(k);
      }
      tb.vocals.forEach(function (v) { add("vocal", v); });
      tb.accompaniments.forEach(function (a) { add("acc", a); });
      tb.layers.forEach(function (l) { add("layer", l); });
      tb.stems_extra.forEach(function (s) { add("stem", s); });
      return set;
    }
    function trackOf(set, role, id) { return set ? set.tracks[role + ":" + id] || null : null; }

    // load(tb, {position}) — the new timebase. If playing, the old one keeps sounding until the new one's chosen
    // voice and backing are decoded; then both cross over at the mapped position (see mapFn).
    function mergeWant(base, r) {
      var w = { vocal: base.vocal, acc: base.acc, rain: base.rain };
      if (r) {
        if (r.vocal !== undefined) w.vocal = r.vocal;
        if (r.acc !== undefined) w.acc = r.acc;
        if (r.rain !== undefined) w.rain = !!r.rain;
      }
      return w;
    }
    // While playing, the new set waits as `pending` with its own wish (pending.want): the timebase on the speaker
    // keeps its own voice and backing until the switch, so there is no detour through another singer. The position
    // is mapped by the engine from the timebase actually sounding (o.mapFn is ignored: the page's idea of the "old"
    // timebase is wrong after two quick clicks); o.position, when given, is used as is (a new song from its start).
    function load(tb, o) {
      o = o || {};
      var set = makeSet(tb);
      seq++;
      if (cur && clock.running && o.position == null && cur.tb.id === tb.id && sameFiles(cur, set)) {
        // back to the timebase that is still sounding before the other one arrived: just drop the pending one
        pending = null;
        want = mergeWant(want, o.recipe);
        clearWantedErrors();
        apply(); emit("timebase");
        return;
      }
      if (!cur || !clock.running) {
        want = mergeWant(pending ? pending.want : want, o.recipe);
        if (cur) stopAll(TAU_FAST);
        cur = set; pending = null;
        clock.dur = tb.duration_s || 0;
        clock.paused = o.position != null ? o.position : 0;
        eff.vocal = null; eff.acc = null;
        dropNotIn(cur);
        apply();
        emit("timebase");
        return;
      }
      pending = { set: set, order: set.order, tracks: set.tracks, tb: tb, position: o.position,
        want: mergeWant(pending ? pending.want : want, o.recipe) };
      clearWantedErrors();
      apply();
      emit("loading");
    }
    function sameFiles(a, b) {
      if (a.order.length !== b.order.length) return false;
      for (var i = 0; i < a.order.length; i++) {
        var k = a.order[i];
        if (!b.tracks[k] || b.tracks[k].url !== a.tracks[k].url) return false;
      }
      return true;
    }
    function wantOf(set) { return (pending && set === pending.set) ? pending.want : want; }
    function isRequired(set, t) {
      var w = wantOf(set);
      var accT = trackOf(set, "acc", w.acc);
      if (t.role === "acc") return t.id === w.acc;
      if (t.role === "vocal") return t.id === w.vocal && !(accT && !accT.aligned);
      return false;
    }
    // a file that failed earlier is tried again when it is wanted again (a click, play, a new timebase)
    function clearWantedErrors() {
      [cur, pending ? pending.set : null].forEach(function (set) {
        if (!set) return;
        var w = wantOf(set);
        set.order.forEach(function (k) {
          var t = set.tracks[k];
          if ((t.role === "vocal" && t.id === w.vocal) || (t.role === "acc" && t.id === w.acc) ||
              (t.role === "layer" && w.rain) || mix.solo[t.key]) delete errors[t.url];
        });
      });
    }
    function requiredReady(set) {
      var ok = true;
      set.order.forEach(function (k) {
        var t = set.tracks[k];
        if (isRequired(set, t) && !ready(t.url) && !errors[t.url]) ok = false;
      });
      return ok;
    }
    function finishPending() {
      var p = pending; pending = null;
      var w = now() + LEAD;
      var oldTb = cur.tb;
      var newPos;
      if (p.position != null) newPos = Math.max(0, +p.position || 0);
      else {
        var rf = oldTb.tempo_ratio || 1, rt = p.tb.tempo_ratio || 1;
        newPos = posAt(w) * rf / rt;
      }
      stopAll(TAU);
      cur = p.set;
      want = p.want;
      clock.dur = cur.tb.duration_s || clock.dur;
      eff.vocal = null; eff.acc = null;
      setDurFromBuffers();
      if (clock.dur > 0) newPos = newPos % clock.dur;
      if (clock.running) clock.t0 = w - newPos;
      else clock.paused = newPos;            // the switch completed while paused: resume at the mapped place
      dropNotIn(cur);
      emit("timebase");
    }

    // ---------------------------------------------------------------- recipe and mix
    // While a timebase switch is pending, a voice / backing choice is for the timebase on screen (the pending one);
    // rain applies to both.
    function setRecipe(r) {
      r = r || {};
      if (pending) {
        pending.want = mergeWant(pending.want, r);
        if (r.rain !== undefined) want.rain = !!r.rain;
      } else want = mergeWant(want, r);
      seq++;
      clearWantedErrors();
      apply();
      emit("recipe");
    }
    function setMix(m) {
      m = m || {};
      mix.solo = m.solo || {}; mix.mute = m.mute || {};
      clearWantedErrors();
      apply();
    }
    // Gain the track should have now (0 or 1), from the effective slots and the mixer.
    function targetOf(set, t) {
      if (set !== cur) return 0;
      var soloKeys = Object.keys(mix.solo).filter(function (k) { return mix.solo[k]; });
      if (soloKeys.length) return mix.solo[t.key] ? 1 : 0;
      if (mix.mute[t.key]) return 0;
      var accT = trackOf(cur, "acc", eff.acc);
      var unaligned = accT && !accT.aligned;
      if (t.role === "vocal") return (t.id === eff.vocal && !unaligned) ? 1 : 0;
      if (t.role === "acc") return t.id === eff.acc ? 1 : 0;
      if (t.role === "layer") return (t.id === "rain" && want.rain && !unaligned) ? 1 : 0;
      return 0;
    }

    function setDurFromBuffers() {
      if (!cur) return;
      for (var i = 0; i < cur.order.length; i++) {
        var t = cur.tracks[cur.order[i]];
        if (t.aligned && t.role !== "layer" && cache[t.url]) { clock.dur = cache[t.url].buffer.duration; return; }
      }
    }

    // The heart: bring every source and gain in line with what is wanted, loading what is missing.
    function apply() {
      if (!cur) return;
      if (!ctx) return;      // nothing can sound or decode before the first gesture
      // load what is wanted (current set, and the pending timebase)
      [cur, pending ? pending.set : null].forEach(function (set) {
        if (!set) return;
        set.order.forEach(function (k) {
          var t = set.tracks[k];
          var wanted = (set === cur && wantedNow(t)) || (pending && set === pending.set && isRequired(set, t));
          if (wanted && !ready(t.url) && !errors[t.url]) {
            getBuffer(t.url).then(function () { apply(); }, function () { apply(); });
          }
        });
      });
      // timebase switch completes when its required files are in
      if (pending && requiredReady(pending.set)) finishPending();
      // the slots follow the wish as soon as the wished file is decoded; until then the old one keeps sounding
      var vt = trackOf(cur, "vocal", want.vocal), at = trackOf(cur, "acc", want.acc);
      if (!vt) eff.vocal = null; else if (ready(vt.url)) eff.vocal = want.vocal;
      if (!at) eff.acc = null; else if (ready(at.url)) eff.acc = want.acc;
      setDurFromBuffers();
      // start the clock once the chosen pair is ready
      if (clock.wantPlay && !clock.running && requiredReady(cur)) {
        clock.running = true;
        clock.t0 = now() + LEAD - clock.paused;
        emit("play");
      }
      if (!clock.running) return;
      var tNow = now();
      cur.order.forEach(function (k) {
        var t = cur.tracks[k];
        var target = targetOf(cur, t);
        if (target > 0 && !t.src && ready(t.url)) startTrack(t);
        else if (target > 0 && t.src) rampTo(t.g, 1, tNow, TAU);
        else if (target === 0 && t.src) fadeOut(t, TAU);
      });
    }
    function wantedNow(t) {
      var soloKeys = Object.keys(mix.solo).filter(function (k) { return mix.solo[k]; });
      if (soloKeys.length && mix.solo[t.key]) return true;
      if (t.role === "vocal") return t.id === want.vocal;
      if (t.role === "acc") return t.id === want.acc;
      if (t.role === "layer") return t.id === "rain" && want.rain;
      return false;
    }

    function rampTo(gn, v, t, tau) {
      if (!gn) return;
      var p = gn.gain;
      if (typeof p.cancelScheduledValues === "function") p.cancelScheduledValues(t);
      p.setTargetAtTime(v, t, tau);
    }
    function startTrack(t) {
      var buf = cache[t.url].buffer;
      cache[t.url].used = ++useTick;
      var src = ctx.createBufferSource();
      src.buffer = buf;
      src.loop = true;
      var gn = ctx.createGain();
      gn.gain.value = 0;                     // silent even if a fade in this same tick cancels the event below
      gn.gain.setValueAtTime(0, now());
      src.connect(gn); gn.connect(N.mainBus);
      var w = now() + LEAD;
      var off;
      if (t.aligned) {
        off = posAt(w);
        var bd = buf.duration || clock.dur || 1;
        off = ((off % bd) + bd) % bd;
      } else {
        off = 0;            // an unaligned backing plays on its own from its start, looped over its own length
      }
      src.start(w, off);
      gn.gain.setTargetAtTime(1, w, TAU);
      t.src = src; t.g = gn; t.startedAt = w; t.startOff = off;
      src.onended = function () { try { gn.disconnect(); } catch (e) { /* gone */ } };
    }
    function fadeOut(t, tau) {
      var tNow = now();
      rampTo(t.g, 0, tNow, tau);
      try { t.src.stop(tNow + (tau === TAU ? STOP_AFTER : 0.06)); } catch (e) { /* already stopped */ }
      t.src = null; t.g = null;
    }
    function stopAll(tau) {
      if (!cur) return;
      cur.order.forEach(function (k) { var t = cur.tracks[k]; if (t.src) fadeOut(t, tau); });
    }

    // ---------------------------------------------------------------- transport
    function posAt(t) {
      if (!clock.running) return clock.paused;
      var d = clock.dur > 0 ? clock.dur : Infinity;
      var p = t - clock.t0;
      if (d !== Infinity) { p = p % d; if (p < 0) p += d; }
      return Math.max(0, p);
    }
    function position() { return posAt(now()); }
    function play() {
      clock.wantPlay = true;
      clearWantedErrors();
      apply();
      emit("loading");
    }
    function pause() {
      if (clock.running) clock.paused = position();
      clock.running = false; clock.wantPlay = false;
      stopAll(TAU_FAST);
      emit("pause");
    }
    function seek(pos) {
      pos = Math.max(0, +pos || 0);
      if (!clock.running) { clock.paused = pos; emit("seek"); return; }
      stopAll(TAU_FAST);
      clock.t0 = now() + LEAD - pos;
      apply();
      emit("seek");
    }
    function playing() { return clock.running; }
    function waiting() { return clock.wantPlay && !clock.running; }
    function unalignedPosition() {
      var at = cur && trackOf(cur, "acc", eff.acc);
      if (!at || at.aligned || !at.src || !cache[at.url]) return null;
      var d = cache[at.url].buffer.duration || 1;
      return { pos: ((now() - at.startedAt + at.startOff) % d + d) % d, dur: d };
    }
    function loadingList() {
      var out = [];
      Object.keys(inflight).forEach(function (u) { out.push(u); });
      return out;
    }
    function snapshot() {
      return {
        want: { vocal: want.vocal, acc: want.acc, rain: want.rain }, eff: { vocal: eff.vocal, acc: eff.acc },
        tb: cur ? cur.tb.id : null, pendingTb: pending ? pending.tb.id : null,
        loading: loadingList(), errors: Object.keys(errors).map(function (u) { return { url: u, error: errors[u] }; }),
        playing: clock.running, waiting: waiting()
      };
    }
    // which tracks are audible now (gain heading to 1)
    function audible() {
      if (!cur) return [];
      return cur.order.filter(function (k) { return !!cur.tracks[k].src; });
    }

    // ---------------------------------------------------------------- box synth (stand-in for the board's synth)
    // note() / phrase() return {played:true} or {played:false, missed:true, reason} so the page can show a
    // sound that could not happen, instead of dropping it silently.
    function hz(m) { return 440 * Math.pow(2, (m - 69) / 12); }
    function note(midi, o) {
      o = o || {};
      if (!running()) return { played: false, missed: true, reason: ctx ? "suspended" : "locked" };
      var when = o.when != null ? o.when : now() + 0.03;
      var dur = Math.max(0.12, o.dur || 0.5), vel = o.vel != null ? o.vel : 0.6;
      var f = hz(midi);
      var o1 = ctx.createOscillator(), o2 = ctx.createOscillator();
      o1.type = "triangle"; o2.type = "sine";
      o1.frequency.setValueAtTime(f, when); o2.frequency.setValueAtTime(f * 2, when);
      var lp = ctx.createBiquadFilter(); lp.type = "lowpass";
      lp.frequency.setValueAtTime(Math.min(4000, f * 6), when);
      var env = ctx.createGain(), mix2 = ctx.createGain();
      mix2.gain.value = 0.18;
      env.gain.setValueAtTime(0, when);
      env.gain.linearRampToValueAtTime(0.5 * vel, when + 0.012);
      env.gain.setTargetAtTime(0.28 * vel, when + 0.012, 0.12);
      env.gain.setTargetAtTime(0, when + dur, 0.09);
      o1.connect(lp); o2.connect(mix2); mix2.connect(lp); lp.connect(env); env.connect(N.synthBus);
      var end = when + dur + 0.6;
      o1.start(when); o2.start(when); o1.stop(end); o2.stop(end);
      o1.onended = function () { try { env.disconnect(); } catch (e) { /* gone */ } };
      return { played: true, when: when, end: end };
    }
    function phrase(notes, o) {
      o = o || {};
      if (!running()) return { played: false, missed: true, reason: ctx ? "suspended" : "locked" };
      var t0 = now() + 0.06, shift = o.shift || 0, last = t0;
      (notes || []).forEach(function (n) {
        var r = note(n.midi + shift, { when: t0 + n.t, dur: n.dur, vel: o.vel || 0.55 });
        if (r.end > last) last = r.end;
      });
      return { played: true, start: t0, end: last, seconds: last - t0 };
    }

    // ---------------------------------------------------------------- tempo ramp player (card 3)
    function rampEl() {
      if (ramp.el) return ramp.el;
      var el = opts.makeAudioElement ? opts.makeAudioElement() : (g.document && g.document.createElement ? g.document.createElement("audio") : null);
      if (!el) return null;
      el.preload = "auto"; el.loop = true;
      setPreserve(el);
      ramp.el = el;
      if (ctx && typeof ctx.createMediaElementSource === "function") {
        try {
          ramp.srcNode = ctx.createMediaElementSource(el);      // once per element, ever
          ramp.filter = ctx.createBiquadFilter(); ramp.filter.type = "lowpass"; ramp.filter.frequency.value = 20000;
          ramp.gain = ctx.createGain(); ramp.gain.gain.value = 1;
          ramp.srcNode.connect(ramp.filter); ramp.filter.connect(ramp.gain); ramp.gain.connect(N.master);
        } catch (e) { ramp.srcNode = null; }
      }
      return el;
    }
    // Called inside a press (pointerdown / keydown): creates the element, routes it, and plays a few silent
    // samples so Safari counts this element as started by the person; startRamp later (after a POST, or from the
    // long-press timer) can then play it.
    var SILENT = "data:audio/wav;base64,UklGRiwAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQgAAAAAAAAAAAAAAA==";
    function unlockRamp() {
      if (ramp.unlocked || !ctx) return;
      var el = rampEl();
      if (!el) return;
      ramp.unlocked = true;
      if (ramp.playing || ramp.url) return;
      try {
        el.src = SILENT;
        var p = el.play();
        if (p && typeof p.then === "function") p.then(function () { if (!ramp.playing) el.pause(); }, function () { /* fine */ });
      } catch (e) { /* fine */ }
    }
    function setPreserve(el) {
      try { el.preservesPitch = true; } catch (e) { /* old */ }
      try { el.mozPreservesPitch = true; } catch (e) { /* old */ }
      try { el.webkitPreservesPitch = true; } catch (e) { /* old */ }
    }
    function startRamp(url, rate, lowpassHz) {
      if (!ctx) return Promise.reject(new Error("audio not started"));
      var el = rampEl();
      if (!el) return Promise.reject(new Error("no audio element"));
      if (ramp.gain) { rampTo(ramp.gain, 1, now(), 0.05); }
      setRampLowpass(lowpassHz);
      if (ramp.url !== url) { el.src = url; ramp.url = url; }
      el.defaultPlaybackRate = rate; el.playbackRate = rate;
      setPreserve(el);
      ramp.playing = true; ramp.token++;
      var p = el.play();
      return Promise.resolve(p).then(function () { el.playbackRate = rate; emit("ramp"); });
    }
    function setRampRate(r) { if (ramp.el && ramp.el.playbackRate !== r) ramp.el.playbackRate = r; }
    function setRampLowpass(hzv) {
      if (!ramp.filter) return;
      var v = hzv == null ? 20000 : Math.max(200, Math.min(20000, hzv));
      ramp.filter.frequency.setTargetAtTime(v, now(), 0.3);
    }
    function fadeRamp(sec) {
      if (!ramp.el) return;
      var el = ramp.el;
      if (ramp.gain) {
        var tok = ramp.token;
        rampTo(ramp.gain, 0, now(), Math.max(0.1, sec / 4));
        (g.setTimeout || setTimeout)(function () { if (!ramp.playing || ramp.token !== tok) return; stopRamp(); }, sec * 1000 + 200);
      } else {
        el.volume = 0; stopRamp();
      }
    }
    function stopRamp() {
      if (!ramp.el) return;
      ramp.playing = false;
      try { ramp.el.pause(); } catch (e) { /* fine */ }
      emit("ramp");
    }
    function rampPlaying() { return ramp.playing; }

    function info() {
      var mb = 0;
      Object.keys(cache).forEach(function (u) { var b = cache[u].buffer; mb += (b.length || 0) * (b.numberOfChannels || 1) * 4 / 1e6; });
      return { state: state(), sr: ctx ? ctx.sampleRate : null, decoded: Object.keys(cache).length, decoded_mb: Math.round(mb),
        playing: clock.running, tb: cur ? cur.tb.id : null };
    }

    return {
      ensure: ensure, state: state, running: running, now: now, load: load, setRecipe: setRecipe, setMix: setMix,
      play: play, pause: pause, seek: seek, position: position, playing: playing, waiting: waiting,
      duration: function () { return clock.dur; }, snapshot: snapshot, audible: audible, unalignedPosition: unalignedPosition,
      prefetch: prefetch, note: note, phrase: phrase, startRamp: startRamp, setRampRate: setRampRate,
      setRampLowpass: setRampLowpass, fadeRamp: fadeRamp, unlockRamp: unlockRamp, stopRamp: stopRamp, rampPlaying: rampPlaying, info: info,
      cachedUrls: function () { return Object.keys(cache); },
      onChange: function (f) { listeners.push(f); },
      _consts: { TAU: TAU, STOP_AFTER: STOP_AFTER, LEAD: LEAD, MAX_DECODED: MAX_DECODED }
    };
  }

  var audio = makeAudio(root, {});
  DuetP.audio = audio;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = audio;
    module.exports._make = makeAudio;
  }
})();
