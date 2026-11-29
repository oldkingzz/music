/* Duet 1.0 page module: window.DuetV1.audio — the Web Audio engine.
 *
 * Graph (built in ensure(), never before):
 *   six stems: BufferSource -> stemGain[s] -> stemAnalyser[s] (fft 256, level meter)
 *                                         \-> masterIn
 *   live synth voices ------------------------> masterIn
 *   masterIn -> lowpass (warmth) -> compressor (gentle limiter) -> masterAnalyser -> destination
 *                         \-> reverbSend (space) -> convolver (synth IR) -/
 *   mic: MediaStreamSource -> AudioWorklet | ScriptProcessor -> silent gain -> destination
 *
 * Timing: all six sources of a pass start at the same ctx time (sample aligned). `passStart` is the
 * context time at which position 0 of the current pass happened; a light scheduler tick (timer, and
 * every position() call) advances it at loop boundaries and performs the Infinite Hold swap.
 *
 * Note on setLive(): the server render already bakes warmth/space in; setLive() is an instant extra on
 * top so the pad feels immediate. warmth 0 leaves the master low-pass fully open (~20 kHz).
 *
 * Node: module.exports is the instance for the real global plus `_make(globalLike, api)` for tests.
 */
(function () {
  "use strict";

  var root = (typeof window !== "undefined") ? window : (typeof globalThis !== "undefined" ? globalThis : this);

  var STEMS = ["melody", "harmony", "chords", "bass", "source", "air"];
  var RAMP = 0.015;            // 15 ms gain ramps: no clicks
  var START_LEAD = 0.05;       // sources start at now + 50 ms
  var QUEUE_MARGIN = 0.12;     // a queued render needs this much lead before its boundary
  var MAX_POLY = 16;
  var MAX_REC_SEC = 60;
  var N_BANDS = 64;

  // ---------- pure helpers ----------

  function encodeWav(samples, sr) {
    var n = samples ? samples.length : 0;
    sr = Math.round(sr || 44100);
    var buf = new ArrayBuffer(44 + n * 2);
    var dv = new DataView(buf);
    function str(off, s) { for (var i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i)); }
    str(0, "RIFF");
    dv.setUint32(4, 36 + n * 2, true);
    str(8, "WAVE");
    str(12, "fmt ");
    dv.setUint32(16, 16, true);       // fmt chunk size
    dv.setUint16(20, 1, true);        // PCM
    dv.setUint16(22, 1, true);        // mono
    dv.setUint32(24, sr, true);
    dv.setUint32(28, sr * 2, true);   // byte rate
    dv.setUint16(32, 2, true);        // block align
    dv.setUint16(34, 16, true);       // bits per sample
    str(36, "data");
    dv.setUint32(40, n * 2, true);
    for (var i = 0; i < n; i++) {
      var s = samples[i];
      if (!(s === s)) s = 0;          // NaN -> 0
      if (s > 1) s = 1; else if (s < -1) s = -1;
      dv.setInt16(44 + i * 2, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
    }
    return buf;
  }

  function midiToHz(m) { return 440 * Math.pow(2, (m - 69) / 12); }

  // warmth 0 -> 20 kHz (open), 1 -> 1.6 kHz, exponential in between.
  function warmthToCutoff(w) {
    w = clamp01(w);
    return 20000 * Math.pow(1600 / 20000, w);
  }

  function clamp01(x) { x = +x; if (!(x === x)) return 0; return x < 0 ? 0 : (x > 1 ? 1 : x); }

  // 64 log-spaced band edges over FFT bins [binLo, binCount).
  function bandEdges(binCount, sampleRate, fftSize, fLo, fHi) {
    var edges = new Array(N_BANDS + 1);
    var hzPerBin = sampleRate / fftSize;
    fHi = Math.min(fHi, sampleRate / 2);
    var prev = -1;
    for (var b = 0; b <= N_BANDS; b++) {
      var f = fLo * Math.pow(fHi / fLo, b / N_BANDS);
      var bin = Math.floor(f / hzPerBin);
      if (bin <= prev) bin = prev + 1;
      if (bin > binCount) bin = binCount;
      edges[b] = bin;
      prev = bin;
    }
    return edges;
  }

  function rmsOf(analyser, scratch) {
    if (!analyser) return 0;
    var n = analyser.fftSize;
    var sum = 0, i;
    if (typeof analyser.getFloatTimeDomainData === "function") {
      if (!scratch.f || scratch.f.length !== n) scratch.f = new Float32Array(n);
      analyser.getFloatTimeDomainData(scratch.f);
      for (i = 0; i < n; i++) sum += scratch.f[i] * scratch.f[i];
    } else {
      if (!scratch.b || scratch.b.length !== n) scratch.b = new Uint8Array(n);
      analyser.getByteTimeDomainData(scratch.b);
      for (i = 0; i < n; i++) { var v = (scratch.b[i] - 128) / 128; sum += v * v; }
    }
    return clamp01(Math.sqrt(sum / n));
  }

  // Decaying filtered noise impulse response (stereo), deterministic.
  function makeImpulse(ctx, seconds) {
    var sr = ctx.sampleRate || 48000;
    var len = Math.max(1, Math.floor(sr * seconds));
    var ir = ctx.createBuffer(2, len, sr);
    var seed = 12345;
    function rnd() { seed = (Math.imul(seed, 1103515245) + 12345) & 0x7fffffff; return seed / 0x3fffffff - 1; }
    for (var ch = 0; ch < 2; ch++) {
      var d = ir.getChannelData(ch);
      var lp = 0;
      var pre = Math.floor(sr * 0.012);            // 12 ms pre-delay
      for (var i = 0; i < len; i++) {
        if (i < pre) { d[i] = 0; continue; }
        var t = (i - pre) / sr;
        var decay = Math.exp(-t * 3.2);            // ~ -60 dB at ~2.1 s
        var a = 0.25 + 0.7 * Math.min(1, t / seconds);  // darker as it decays (one-pole)
        lp = lp + (1 - a) * (rnd() - lp) * 1.0;
        var fadeIn = Math.min(1, (i - pre) / (sr * 0.004));
        d[i] = lp * decay * fadeIn * 0.6;
      }
    }
    return ir;
  }

  // ---------- engine ----------

  function makeAudio(g, api) {
    api = api || (g.DuetV1 && g.DuetV1.api) || null;

    var ctx = null;
    var nodes = null;                 // master graph
    var stemGain = {}, stemAn = {}, stemScratch = {};
    var mix = {};
    var solo = null;
    var live = { warmth: 0, space: 0.0 };
    var listeners = {};

    var current = null;               // item: {render, bytes[6], buffers[6], D, decoding}
    var queued = null;                // item + {sources, at}
    var sources = [];                 // sources of the current pass
    var playing = false;
    var looping = false;
    var passStart = 0;
    var passes = 0;                   // pass boundaries crossed since play() (loop or swap)
    var timer = null;
    var pendingDecode = [];           // items fetched before ensure()

    var voices = [];                  // live synth voices, oldest first
    var held = {};                    // midi -> true while key is down

    var rec = null;                   // mic state
    var specScratch = null, levelScratch = {};

    STEMS.forEach(function (s) { mix[s] = { mute: false, gain: 1 }; stemScratch[s] = {}; });

    function emit(ev, arg) {
      var fns = listeners[ev] || [];
      for (var i = 0; i < fns.length; i++) {
        try { fns[i](arg); } catch (e) { report(e, "audio.on(" + ev + ")"); }
      }
    }
    function on(ev, fn) {
      if (typeof fn !== "function") return;
      (listeners[ev] = listeners[ev] || []).push(fn);
    }
    function report(e, where) {
      try { if (api && api.fail) api.fail(e, where); } catch (x) { /* ignore */ }
    }

    // ----- context and master chain -----

    function buildGraph() {
      var n = {};
      n.masterIn = ctx.createGain();
      n.masterIn.gain.value = 0.9;
      n.lowpass = ctx.createBiquadFilter();
      n.lowpass.type = "lowpass";
      n.lowpass.Q.value = 0.5;
      n.lowpass.frequency.value = warmthToCutoff(live.warmth);
      n.comp = ctx.createDynamicsCompressor();
      n.comp.threshold.value = -6;
      n.comp.knee.value = 6;
      n.comp.ratio.value = 4;
      n.comp.attack.value = 0.003;
      n.comp.release.value = 0.25;
      n.analyser = ctx.createAnalyser();
      n.analyser.fftSize = 2048;
      n.analyser.smoothingTimeConstant = 0.7;
      n.send = ctx.createGain();
      n.send.gain.value = spaceToSend(live.space);
      n.conv = ctx.createConvolver();
      n.conv.normalize = true;
      n.conv.buffer = makeImpulse(ctx, 2.4);

      n.masterIn.connect(n.lowpass);
      n.lowpass.connect(n.comp);
      n.lowpass.connect(n.send);
      n.send.connect(n.conv);
      n.conv.connect(n.comp);
      n.comp.connect(n.analyser);
      n.analyser.connect(ctx.destination);

      STEMS.forEach(function (s) {
        var gn = ctx.createGain();
        gn.gain.value = targetGain(s);
        var an = ctx.createAnalyser();
        an.fftSize = 256;
        an.smoothingTimeConstant = 0.5;
        gn.connect(an);
        gn.connect(n.masterIn);
        stemGain[s] = gn;
        stemAn[s] = an;
      });
      nodes = n;
    }

    function spaceToSend(sp) { return 0.6 * clamp01(sp); }

    function ensure() {
      try {
        if (!ctx) {
          var AC = g.AudioContext || g.webkitAudioContext;
          if (!AC) return Promise.reject(new Error("Web Audio is not available in this browser"));
          try { ctx = new AC({ latencyHint: "interactive" }); } catch (e) { ctx = new AC(); }
          buildGraph();
        }
        var p = (ctx.state === "suspended" && typeof ctx.resume === "function") ? ctx.resume() : null;
        return Promise.resolve(p).then(function () {
          var todo = pendingDecode;
          pendingDecode = [];
          return Promise.all(todo.map(decodeItem));
        }).then(function () { return ctx; });
      } catch (e) {
        return Promise.reject(e);
      }
    }

    function ready() { return !!ctx && ctx.state === "running"; }

    // ----- loading -----

    function fetchBytes(url) {
      if (typeof g.fetch !== "function") return Promise.reject(new Error("fetch is not available"));
      return Promise.resolve(g.fetch(url)).then(function (r) {
        if (!r.ok) {
          return r.text().then(function (t) {
            var msg = "HTTP " + r.status + " " + url;
            try { var j = JSON.parse(t); if (j && j.error) msg = j.error; } catch (e) { /* not json */ }
            throw new Error(msg);
          });
        }
        return r.arrayBuffer();
      });
    }

    function stemUrl(rid, stem) {
      if (api && api.stemUrl) return api.stemUrl(rid, stem);
      return "/api/v1/stem?render=" + encodeURIComponent(rid) + "&stem=" + encodeURIComponent(stem);
    }

    function fetchItem(render) {
      if (!render || !render.render_id) return Promise.reject(new Error("load: render has no render_id"));
      var item = { render: render, bytes: null, buffers: null, D: +render.duration || 0 };
      return Promise.all(STEMS.map(function (s) { return fetchBytes(stemUrl(render.render_id, s)); }))
        .then(function (all) { item.bytes = all; return item; });
    }

    function decodeOne(ab) {
      return new Promise(function (resolve, reject) {
        var settled = false;
        var p;
        try {
          p = ctx.decodeAudioData(ab, function (b) { if (!settled) { settled = true; resolve(b); } },
            function (e) { if (!settled) { settled = true; reject(e || new Error("decodeAudioData failed")); } });
        } catch (e) { reject(e); return; }
        if (p && typeof p.then === "function") {
          p.then(function (b) { if (!settled) { settled = true; resolve(b); } },
            function (e) { if (!settled) { settled = true; reject(e || new Error("decodeAudioData failed")); } });
        }
      });
    }

    function decodeItem(item) {
      if (item.buffers) return Promise.resolve(item);
      if (item.decoding) return item.decoding;
      item.decoding = Promise.all(item.bytes.map(decodeOne)).then(function (bufs) {
        // Pad shorter stems so all six share one length: identical loop points.
        var N = 0, sr = bufs[0].sampleRate;
        bufs.forEach(function (b) { if (b.length > N) N = b.length; });
        bufs = bufs.map(function (b) {
          if (b.length === N) return b;
          var nb = ctx.createBuffer(1, N, b.sampleRate);
          nb.getChannelData(0).set(b.getChannelData(0));
          return nb;
        });
        item.buffers = bufs;
        item.bytes = null;
        item.D = N / sr;
        return item;
      });
      return item.decoding;
    }

    function prepare(render) {
      return fetchItem(render).then(function (item) {
        if (ctx) return decodeItem(item);
        pendingDecode.push(item);    // decoded inside ensure(); no AudioContext before a gesture
        return item;
      });
    }

    // Request counters: a slower, older load/queueNext never overrides a newer one.
    var loadGen = 0, queueGen = 0;

    function load(render) {
      var my = ++loadGen;
      queueGen++;                            // a fresh load cancels any queueNext still loading
      return prepare(render).then(function (item) {
        if (my !== loadGen) return render;   // stale
        stopSources(true);
        current = item;
        return render;
      });
    }

    // ----- transport -----

    function D() { return current ? current.D : 0; }

    function makeSources(item, when, offset) {
      var list = [];
      for (var i = 0; i < STEMS.length; i++) {
        var src = ctx.createBufferSource();
        src.buffer = item.buffers[i];
        src.loop = looping;
        src.loopStart = 0;
        src.loopEnd = item.D;
        src.connect(stemGain[STEMS[i]]);
        src.start(when, offset || 0);
        list.push(src);
      }
      return list;
    }

    function killSources(list, when) {
      for (var i = 0; i < list.length; i++) {
        try { list[i].stop(when); } catch (e) { /* already stopped */ }
        if (when === undefined) { try { list[i].disconnect(); } catch (e) { /* ignore */ } }
      }
    }

    function stopSources(dropQueue) {
      killSources(sources);
      sources = [];
      if (dropQueue && queued) { if (queued.sources) killSources(queued.sources); queued = null; }
      playing = false;
      stopTimer();
    }

    function play(offsetSec) {
      if (!ctx) throw new Error("audio.play: call ensure() from a click first");
      if (!current || !current.buffers) throw new Error("audio.play: nothing loaded");
      stopSources(true);
      var off = +offsetSec || 0;
      if (off < 0 || off >= current.D) off = 0;
      var t0 = ctx.currentTime + START_LEAD;
      sources = makeSources(current, t0, off);
      passStart = t0 - off;
      passes = 0;
      playing = true;
      startTimer();
    }

    function stop() {
      stopSources(true);
      releaseAll(0.03);
    }

    function isPlaying() { tick(); return playing; }

    // Seconds between the context clock and what reaches the ears (Bluetooth output can be 0.15-0.25 s).
    // outputLatency is missing in some browsers: fall back to baseLatency, then 0. Never negative, never NaN.
    function latency() {
      if (!ctx) return 0;
      var o = +ctx.outputLatency, b = +ctx.baseLatency;
      var v = (o === o && o > 0) ? o : ((b === b && b > 0) ? b : 0);
      return v > 1 ? 1 : v;
    }

    // Position of what is being HEARD, inside the current render (wraps when looping).
    function position() {
      tick();
      if (!playing || !ctx || !current) return 0;
      var el = ctx.currentTime - passStart - latency();
      var d = current.D;
      if (el < 0) el = (looping && passes > 0 && d > 0) ? Math.max(0, el + d) : 0;   // still hearing the previous pass
      if (d > 0 && el > d) el = looping ? (el % d) : d;
      return el;
    }

    function duration() { return D(); }

    function tick() {
      if (!playing || !ctx || !current) return;
      var now = ctx.currentTime;
      var guard = 0;
      while (playing && current.D > 0 && now >= passStart + current.D && guard++ < 10000) {
        var boundary = passStart + current.D;
        if (queued && queued.sources && queued.at <= boundary + 1e-6) {
          current = queued.item;
          sources = queued.sources;
          passStart = queued.at;
          queued = null;
          passes++;
          emit("swap", current.render);
        } else if (looping) {
          var k = Math.floor((now - passStart) / current.D);
          // never skip past the pass whose end is the queued boundary
          if (queued && queued.at > passStart) k = Math.min(k, Math.round((queued.at - passStart) / current.D) - 1);
          passStart += Math.max(1, k) * current.D;
          passes++;
          emit("loop", current.render);
        } else {
          killSources(sources);
          sources = [];
          playing = false;
          stopTimer();
          emit("ended", current.render);
        }
      }
    }

    function startTimer() {
      if (timer || typeof g.setInterval !== "function") return;
      timer = g.setInterval(function () {
        try { tick(); } catch (e) { report(e, "audio.tick"); }
      }, 30);
      if (timer && typeof timer.unref === "function") timer.unref();
    }
    function stopTimer() {
      if (timer && typeof g.clearInterval === "function") g.clearInterval(timer);
      timer = null;
    }

    function setLoop(on) {
      looping = !!on;
      for (var i = 0; i < sources.length; i++) {
        sources[i].loop = looping;
        sources[i].loopStart = 0;
        sources[i].loopEnd = current ? current.D : 0;
      }
      if (queued && queued.sources) queued.sources.forEach(function (s) { s.loop = looping; });
    }

    // Infinite Hold: the next render starts exactly at the end of the current pass.
    function queueNext(render) {
      var my = ++queueGen;
      return prepare(render).then(function (item) {
        if (my !== queueGen) return render;  // superseded while loading
        if (!ctx || !item.buffers || !playing || !current) {
          // Nothing is playing: the queued render simply becomes current.
          stopSources(true);
          current = item;
          emit("swap", render);
          return render;
        }
        tick();
        if (!playing) {                      // the current one ended while we were loading
          current = item;
          play(0);
          emit("swap", render);
          return render;
        }
        var now = ctx.currentTime;
        var d = current.D;
        var n = Math.max(1, Math.ceil((now + QUEUE_MARGIN - passStart) / d));
        if (!looping && n > 1) {             // too late and not looping: start right away
          current = item;
          play(0);
          emit("swap", render);
          return render;
        }
        var at = passStart + n * d;          // n > 1 = keep looping one more pass
        if (queued && queued.sources) killSources(queued.sources);
        var srcs = makeSources(item, at, 0);
        killSources(sources, at);             // last stop() wins: precise end of the current pass
        queued = { item: item, sources: srcs, at: at };
        startTimer();
        return render;
      });
    }

    // ----- mix -----

    function targetGain(s) {
      var m = mix[s];
      if (!m) return 0;
      if (solo) return s === solo ? m.gain : 0;
      return m.mute ? 0 : m.gain;
    }

    function rampParam(param, value) {
      var t = ctx.currentTime;
      var cur = param.value;
      if (typeof param.cancelScheduledValues === "function") param.cancelScheduledValues(t);
      param.setValueAtTime(cur, t);
      param.linearRampToValueAtTime(value, t + RAMP);
    }

    function applyMix() {
      if (!ctx) return;
      STEMS.forEach(function (s) { rampParam(stemGain[s].gain, targetGain(s)); });
    }

    function setMute(stem, on) {
      if (!mix[stem]) return;
      mix[stem].mute = !!on;
      applyMix();
    }
    function setSolo(stem) {
      solo = (stem && mix[stem]) ? stem : null;
      applyMix();
    }
    function setGain(stem, v) {
      if (!mix[stem]) return;
      mix[stem].gain = clamp01(v);
      applyMix();
    }
    function getMix() {
      var out = {};
      STEMS.forEach(function (s) { out[s] = { mute: mix[s].mute, solo: solo === s, gain: mix[s].gain }; });
      return out;
    }

    function setLive(o) {
      o = o || {};
      if (o.warmth !== undefined) live.warmth = clamp01(o.warmth);
      if (o.space !== undefined) live.space = clamp01(o.space);
      if (!ctx) return;
      var t = ctx.currentTime;
      nodes.lowpass.frequency.cancelScheduledValues && nodes.lowpass.frequency.cancelScheduledValues(t);
      nodes.lowpass.frequency.setTargetAtTime(warmthToCutoff(live.warmth), t, 0.03);
      rampParam(nodes.send.gain, spaceToSend(live.space));
    }

    // ----- analysis -----

    var edgesCache = null;
    function spectrum() {
      var out = new Uint8Array(N_BANDS);
      if (!ctx || !nodes) return out;
      var an = nodes.analyser;
      var bins = an.frequencyBinCount;
      if (!specScratch || specScratch.length !== bins) {
        specScratch = new Uint8Array(bins);
        edgesCache = bandEdges(bins, ctx.sampleRate, an.fftSize, 40, 16000);
      }
      an.getByteFrequencyData(specScratch);
      for (var b = 0; b < N_BANDS; b++) {
        var lo = edgesCache[b], hi = Math.max(edgesCache[b + 1], lo + 1), mx = 0;
        for (var i = lo; i < hi && i < bins; i++) if (specScratch[i] > mx) mx = specScratch[i];
        out[b] = mx;
      }
      return out;
    }
    function level() { return (ctx && nodes) ? rmsOf(nodes.analyser, levelScratch) : 0; }
    function stemLevel(stem) { return (ctx && stemAn[stem]) ? rmsOf(stemAn[stem], stemScratch[stem]) : 0; }

    // ----- live keyboard synth -----

    var wave061 = null;
    function periodic061() {
      if (!wave061) {
        // a few harmonics, plain and slightly hollow (the 0.6.1 wavetable sound)
        var amps = [0, 1, 0.45, 0.28, 0.14, 0.08, 0.04];
        var real = new Float32Array(amps.length), imag = new Float32Array(amps.length);
        for (var i = 0; i < amps.length; i++) imag[i] = amps[i];
        wave061 = ctx.createPeriodicWave(real, imag);
      }
      return wave061;
    }

    function startVoice(owner, midi, role, voice) {
      while (voices.length >= MAX_POLY) {
        var old = voices.shift();
        releaseVoice(old, 0.03);
      }
      var t = ctx.currentTime;
      var f = midiToHz(midi);
      var v = { owner: owner, midi: midi, role: role, voice: voice, oscs: [], amp: ctx.createGain(), t: t };
      v.amp.gain.value = 0;     // so an early release never reads the default 1
      var level = role === "key" ? 0.16 : 0.10;
      if (voice === "cdr061") {
        var o = ctx.createOscillator();
        o.setPeriodicWave(periodic061());
        o.frequency.value = f;
        o.connect(v.amp);
        v.oscs.push(o);
        v.amp.gain.setValueAtTime(0, t);
        v.amp.gain.linearRampToValueAtTime(level, t + 0.005);   // flat envelope, 5 ms de-click
        v.rel = 0.03;
      } else {
        var lp = ctx.createBiquadFilter();
        lp.type = "lowpass";
        lp.Q.value = 0.7;
        var a = ctx.createOscillator(), b = ctx.createOscillator(), sub = ctx.createOscillator();
        a.type = "sawtooth"; b.type = "sawtooth"; sub.type = "sine";
        a.frequency.value = f; b.frequency.value = f; sub.frequency.value = f / 2;
        a.detune.value = -7; b.detune.value = 7;
        var subG = ctx.createGain(); subG.gain.value = 0.35;
        var oscG = ctx.createGain(); oscG.gain.value = 0.5;
        a.connect(oscG); b.connect(oscG); sub.connect(subG);
        oscG.connect(lp); subG.connect(lp);
        lp.connect(v.amp);
        v.oscs.push(a, b, sub);
        v.filter = lp;
        var attack = role === "key" ? 0.02 : 0.35;               // slow attack on harmony notes
        lp.frequency.setValueAtTime(500, t);
        lp.frequency.linearRampToValueAtTime(2600, t + attack + 0.04);
        lp.frequency.setTargetAtTime(1400, t + attack + 0.04, 0.4);
        v.amp.gain.setValueAtTime(0, t);
        v.amp.gain.linearRampToValueAtTime(level * 1.1, t + attack);
        v.amp.gain.setTargetAtTime(level * 0.8, t + attack, 0.3);
        v.rel = 0.4;                                              // 400 ms release
      }
      v.amp.connect(nodes.masterIn);
      v.oscs.forEach(function (o) { o.start(t); });
      voices.push(v);
      return v;
    }

    function releaseVoice(v, rel) {
      if (!v || v.released) return;
      v.released = true;
      var t = ctx.currentTime;
      var r = rel !== undefined ? rel : v.rel;
      var gp = v.amp.gain;
      var cur = gp.value;
      if (typeof gp.cancelScheduledValues === "function") gp.cancelScheduledValues(t);
      gp.setValueAtTime(cur, t);
      gp.linearRampToValueAtTime(0, t + r);
      v.oscs.forEach(function (o) { try { o.stop(t + r + 0.05); } catch (e) { /* ignore */ } });
      var amp = v.amp;
      if (v.oscs[0]) v.oscs[0].onended = function () { try { amp.disconnect(); } catch (e) { /* ignore */ } };
    }

    function keyDown(midi, harmonyMidis, voice) {
      midi = Math.round(+midi);
      if (!(midi >= 0 && midi <= 127)) return false;
      if (held[midi]) return false;                 // key auto-repeat
      if (!ctx) { ensure().then(null, function (e) { report(e, "audio.keyDown"); }); }
      if (!ctx) return false;
      if (ctx.state === "suspended" && ctx.resume) { try { ctx.resume(); } catch (e) { /* ignore */ } }
      voice = voice === "cdr061" ? "cdr061" : "v1";
      held[midi] = true;
      startVoice(midi, midi, "key", voice);
      (harmonyMidis || []).forEach(function (h) {
        h = Math.round(+h);
        if (h >= 0 && h <= 127) startVoice(midi, h, "harmony", voice);
      });
      return true;
    }

    function keyUp(midi) {
      midi = Math.round(+midi);
      delete held[midi];
      if (!ctx) return;
      var keep = [];
      for (var i = 0; i < voices.length; i++) {
        if (voices[i].owner === midi) releaseVoice(voices[i]); else keep.push(voices[i]);
      }
      voices = keep;
    }

    function releaseAll(rel) {
      held = {};
      if (!ctx) { voices = []; return; }
      voices.forEach(function (v) { releaseVoice(v, rel); });
      voices = [];
    }

    // ----- microphone -----

    var WORKLET_SRC =
      "class DuetRec extends AudioWorkletProcessor{process(i){var c=i[0]&&i[0][0];" +
      "if(c)this.port.postMessage(c.slice(0));return true}}registerProcessor('duet-rec',DuetRec);";

    var workletReady = null;

    // One-line facts for the page's self-check log (no side effects, never creates the context).
    function info() {
      return {
        state: ctx ? String(ctx.state) : "none",
        sampleRate: ctx ? ctx.sampleRate : null,
        baseLatency: ctx && typeof ctx.baseLatency === "number" ? ctx.baseLatency : null,
        outputLatency: ctx && typeof ctx.outputLatency === "number" ? ctx.outputLatency : null,
        audioWorklet: ctx ? !!ctx.audioWorklet : typeof g.AudioWorkletNode === "function",
        scriptProcessor: ctx ? typeof ctx.createScriptProcessor === "function" : null,
        getUserMedia: !!(g.navigator && g.navigator.mediaDevices && typeof g.navigator.mediaDevices.getUserMedia === "function")
      };
    }

    function recordStart() {
      if (rec) return Promise.reject(new Error("already recording"));
      var md = g.navigator && g.navigator.mediaDevices;
      if (!md || typeof md.getUserMedia !== "function") {
        return Promise.reject(new Error("microphone is not available (getUserMedia missing)"));
      }
      var r = { chunks: [], n: 0, stream: null, src: null, proc: null, sink: null, sr: 0 };
      rec = r;
      return ensure().then(function () {
        r.sr = ctx.sampleRate;
        return md.getUserMedia({
          audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
          video: false
        });
      }).then(function (stream) {
        r.stream = stream;
        if (rec !== r) {                     // recordStop() ran during the permission prompt
          cleanupRec(r);
          throw new Error("recording cancelled");
        }
        r.src = ctx.createMediaStreamSource(stream);
        r.sink = ctx.createGain();
        r.sink.gain.value = 0;
        r.sink.connect(ctx.destination);
        var cap = MAX_REC_SEC * r.sr;
        function push(f32) {
          if (r.n >= cap) return;
          var take = Math.min(f32.length, cap - r.n);
          r.chunks.push(take === f32.length ? f32 : f32.subarray(0, take));
          r.n += take;
        }
        var canWorklet = ctx.audioWorklet && typeof g.AudioWorkletNode === "function" &&
          typeof g.Blob === "function" && g.URL && typeof g.URL.createObjectURL === "function";
        var viaWorklet = canWorklet ? (function () {
          // register the processor once per context (a second addModule would register 'duet-rec' twice)
          if (!workletReady) {
            var url = g.URL.createObjectURL(new g.Blob([WORKLET_SRC], { type: "application/javascript" }));
            workletReady = Promise.resolve(ctx.audioWorklet.addModule(url));
            workletReady.then(null, function () { workletReady = null; });
          }
          return workletReady.then(function () {
            var node = new g.AudioWorkletNode(ctx, "duet-rec", { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1 });
            node.port.onmessage = function (ev) { push(ev.data); };
            r.proc = node;
            r.src.connect(node);
            node.connect(r.sink);
          });
        })() : Promise.reject(new Error("no worklet"));
        return viaWorklet.then(null, function () {
          var sp = ctx.createScriptProcessor(4096, 1, 1);
          sp.onaudioprocess = function (ev) { push(new Float32Array(ev.inputBuffer.getChannelData(0))); };
          r.proc = sp;
          r.src.connect(sp);
          sp.connect(r.sink);
        });
      }).then(function () { return true; }, function (e) {
        cleanupRec(r);
        if (rec === r) rec = null;
        throw e;
      });
    }

    function cleanupRec(r) {
      if (r.cleaned && !r.stream) return;
      if (r.stream && r.cleanedStream) return;
      r.cleaned = true;
      if (r.stream) r.cleanedStream = true;
      try { if (r.proc) { if (r.proc.port) r.proc.port.onmessage = null; r.proc.onaudioprocess = null; r.proc.disconnect(); } } catch (e) { /* ignore */ }
      try { if (r.src) r.src.disconnect(); } catch (e) { /* ignore */ }
      try { if (r.sink) r.sink.disconnect(); } catch (e) { /* ignore */ }
      try { if (r.stream) r.stream.getTracks().forEach(function (t) { t.stop(); }); } catch (e) { /* ignore */ }
    }

    function recordStop() {
      var r = rec;
      if (!r) return Promise.reject(new Error("not recording"));
      rec = null;
      cleanupRec(r);
      var all = new Float32Array(r.n), off = 0;
      r.chunks.forEach(function (c) { all.set(c, off); off += c.length; });
      var d = new Date();
      function p2(x) { return (x < 10 ? "0" : "") + x; }
      var name = "mic-" + d.getFullYear() + p2(d.getMonth() + 1) + p2(d.getDate()) + "-" +
        p2(d.getHours()) + p2(d.getMinutes()) + p2(d.getSeconds()) + ".wav";
      return Promise.resolve({ name: name, bytes: encodeWav(all, r.sr || 48000), seconds: r.n / (r.sr || 48000) });
    }

    // Page blur / hidden: release every held note so nothing drones.
    if (typeof g.addEventListener === "function") {
      try {
        g.addEventListener("blur", function () { releaseAll(); });
        if (g.document && typeof g.document.addEventListener === "function") {
          g.document.addEventListener("visibilitychange", function () {
            if (g.document.hidden) releaseAll();
          });
        }
      } catch (e) { /* ignore */ }
    }

    return {
      STEMS: STEMS.slice(),
      ensure: ensure, ready: ready,
      load: load, play: play, stop: stop, isPlaying: isPlaying, position: position, duration: duration,
      setLoop: setLoop, queueNext: queueNext,
      setMute: setMute, setSolo: setSolo, getMix: getMix, setGain: setGain,
      setLive: setLive, spectrum: spectrum, level: level, stemLevel: stemLevel,
      keyDown: keyDown, keyUp: keyUp,
      recordStart: recordStart, recordStop: recordStop,
      encodeWav: encodeWav,
      on: on, info: info,
      _: {
        latency: latency,
        tick: tick, voiceCount: function () { return voices.length; },
        ctx: function () { return ctx; }, warmthToCutoff: warmthToCutoff, bandEdges: bandEdges,
        passStart: function () { return passStart; }, queuedAt: function () { return queued ? queued.at : null; }
      }
    };
  }

  var audio = makeAudio(root, null);
  if (root) {
    root.DuetV1 = root.DuetV1 || {};
    root.DuetV1.audio = audio;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = audio;
    module.exports._make = makeAudio;
    module.exports.encodeWav = encodeWav;
  }
})();
