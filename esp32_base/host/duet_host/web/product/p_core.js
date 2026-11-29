/* Duet product page: window.DuetP.core — pure helpers, no DOM, no audio.
 *
 * Bundle reading (contract section 4, tolerant of missing keys), position mapping between timebases,
 * chord lookup, the recipe in words, the hourly-chime tracker, the press-and-hold classifier, the tempo-ramp
 * plan reader (section 6.3) and small formatting helpers. Everything here is testable under plain Node.
 */
(function (root) {
  "use strict";
  var DuetP = root.DuetP = root.DuetP || {};

  function arr(x) { return Array.isArray(x) ? x : []; }
  function num(x, d) { x = Number(x); return (x === x && isFinite(x)) ? x : d; }
  function clamp(x, a, b) { return x < a ? a : (x > b ? b : x); }

  // ------------------------------------------------------------ bundle
  // A file reference may come as `url` (the info route) or as `file` (a raw bundle path); accept both.
  function resolveUrl(item, stamp) {
    if (!item) return null;
    if (item.url) return String(item.url);
    if (item.file && stamp) return "/product/audio/" + encodeURIComponent(stamp) + "/" + String(item.file).split("/").map(encodeURIComponent).join("/");
    return null;
  }

  function label(item, lang) {
    if (!item) return "";
    var v = item["label_" + lang];
    if (v) return String(v);
    return String(item.label_zh || item.label_en || item.id || "");
  }

  // Normalised view of one timebase: every list present, every file with its url.
  function normTimebase(tb, stamp, songDur, sr) {
    tb = tb || {};
    var ratio = num(tb.tempo_ratio, 1) || 1;
    var out = {
      id: String(tb.id || "orig"), raw: tb, label_zh: tb.label_zh, label_en: tb.label_en,
      tempo_ratio: ratio, semitones: num(tb.semitones, 0), frames: num(tb.frames, 0),
      duration_s: num(tb.duration_s, 0), gain_db: num(tb.gain_db, 0),
      vocals: [], accompaniments: [], layers: [], stems_extra: []
    };
    if (!out.duration_s && out.frames) out.duration_s = out.frames / (num(sr, 0) || 44100);   // the fallback bundle is 22050 Hz
    if (!out.duration_s && songDur) out.duration_s = songDur / ratio;
    arr(tb.vocals).forEach(function (v) {
      if (!v || !v.id) return;
      out.vocals.push({ id: String(v.id), kind: v.kind || "original", label_zh: v.label_zh, label_en: v.label_en,
        url: resolveUrl(v, stamp), model: v.model || null, ref: v.ref || null, role: "vocal", aligned: true, raw: v });
    });
    arr(tb.accompaniments).forEach(function (a) {
      if (!a || !a.id) return;
      out.accompaniments.push({ id: String(a.id), kind: a.kind || "original", aligned: a.aligned !== false,
        duration_s: num(a.duration_s, 0), label_zh: a.label_zh, label_en: a.label_en, url: resolveUrl(a, stamp),
        model: a.model || null, role: "acc", raw: a });
    });
    arr(tb.layers).forEach(function (l) {
      if (!l || !l.id) return;
      out.layers.push({ id: String(l.id), label_zh: l.label_zh, label_en: l.label_en, url: resolveUrl(l, stamp),
        loop: l.loop !== false, role: "layer", aligned: true, raw: l });
    });
    arr(tb.stems_extra).forEach(function (s) {
      if (!s || !s.id) return;
      out.stems_extra.push({ id: String(s.id), label_zh: s.label_zh, label_en: s.label_en, url: resolveUrl(s, stamp),
        role: "stem", aligned: true, raw: s });
    });
    return out;
  }

  function normSong(song, stamp, sr) {
    song = song || {};
    var ex = arr(song.excerpt_in_source);
    var exDur = ex.length === 2 ? num(ex[1], 0) - num(ex[0], 0) : 0;
    var tbs = arr(song.timebases).map(function (tb) { return normTimebase(tb, stamp, exDur, sr); });
    return {
      id: String(song.id || ""), title: song.title || song.title_ascii || song.id || "", title_ascii: song.title_ascii || "",
      artist: song.artist || "", origin: song.origin || "", license: song.license || "", license_url: song.license_url || "",
      source_url: song.source_url || "", attribution: song.attribution || "", bpm: song.bpm, key: song.key || "",
      timebases: tbs, raw: song
    };
  }

  function normBundle(b) {
    b = b || {};
    var stamp = b.stamp || "";
    return {
      source: b.source || "unknown", revision: b.revision, created: b.created || "", stamp: stamp,
      isFallback: b.source === "local-fallback",
      songs: arr(b.songs).map(function (s) { return normSong(s, stamp, b.sr); }).filter(function (s) { return s.id && s.timebases.length; }),
      refs: arr(b.refs), models: arr(b.models), notes_zh: arr(b.notes_zh), notes_en: arr(b.notes_en)
    };
  }

  function findById(list, id) {
    list = arr(list);
    for (var i = 0; i < list.length; i++) if (list[i].id === id) return list[i];
    return null;
  }

  // The controls a timebase offers: one voice button per vocal, one backing button per accompaniment.
  function switchModel(tb) {
    if (!tb) return { voices: [], backings: [], hasRain: false };
    return {
      voices: tb.vocals.map(function (v) { return { id: v.id, kind: v.kind, item: v }; }),
      backings: tb.accompaniments.map(function (a) { return { id: a.id, kind: a.kind, aligned: a.aligned, item: a }; }),
      hasRain: tb.layers.some(function (l) { return l.id === "rain"; })
    };
  }

  // Keep the wanted vocal / backing if the timebase has them, otherwise fall back to the first and say so.
  function pickInTimebase(tb, want) {
    want = want || {};
    var v = findById(tb.vocals, want.vocal), a = findById(tb.accompaniments, want.accompaniment);
    return {
      vocal: v ? v.id : (tb.vocals[0] ? tb.vocals[0].id : null),
      accompaniment: a ? a.id : (tb.accompaniments[0] ? tb.accompaniments[0].id : null),
      vocalFellBack: !!want.vocal && !v, accFellBack: !!want.accompaniment && !a
    };
  }

  // Same musical place in another timebase: t_orig = pos * ratio, t_new = t_orig / ratio_new.
  function mapPosition(pos, fromTb, toTb) {
    var rf = (fromTb && fromTb.tempo_ratio) || 1, rt = (toTb && toTb.tempo_ratio) || 1;
    var p = num(pos, 0) * rf / rt;
    var d = toTb && toTb.duration_s;
    if (d > 0) { p = p % d; if (p < 0) p += d; }
    return Math.max(0, p);
  }
  function toOrigTime(pos, tb) { return num(pos, 0) * ((tb && tb.tempo_ratio) || 1); }
  function fromOrigTime(t, tb) { return num(t, 0) / ((tb && tb.tempo_ratio) || 1); }

  // ------------------------------------------------------------ analysis
  function chordAt(analysis, tOrig) {
    var ch = arr(analysis && analysis.chords);
    var best = null;
    for (var i = 0; i < ch.length; i++) {
      var c = ch[i]; if (!c) continue;
      var t = num(c.t, 0), d = num(c.dur, 0);
      if (tOrig >= t && (d <= 0 || tOrig < t + d)) best = c;
      if (t > tOrig) break;
    }
    return best;
  }

  var SHARPS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  var FLATS = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];
  var PC = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
  function transposeChord(name, semis) {
    name = String(name || "");
    semis = Math.round(num(semis, 0));
    if (!semis) return name;
    return name.replace(/(^|\/)([A-G])([#b]?)/g, function (m, pre, l, acc) {
      var p = PC[l] + (acc === "#" ? 1 : (acc === "b" ? -1 : 0));
      p = ((p + semis) % 12 + 12) % 12;
      return pre + (semis < 0 ? FLATS[p] : SHARPS[p]);
    });
  }

  function chorus(analysis) {
    var c = arr(analysis && analysis.chorus);
    if (c.length !== 2) return null;
    var a = num(c[0], NaN), b = num(c[1], NaN);
    if (!(a === a) || !(b === b) || b <= a) return null;
    return [a, b];
  }

  // Phrase i as notes [{t, dur, midi}] with t relative to the phrase start.
  function phraseNotes(analysis, i) {
    var mel = arr(analysis && analysis.melody), ph = arr(analysis && analysis.phrases);
    if (!mel.length) return [];
    var notes;
    if (ph.length) {
      var p = ph[((i % ph.length) + ph.length) % ph.length] || {};
      var n0 = clamp(Math.round(num(p.n0, 0)), 0, mel.length - 1), n1 = clamp(Math.round(num(p.n1, n0 + 7)), n0, mel.length - 1);
      notes = mel.slice(n0, n1 + 1);
    } else {
      var start = ((i * 8) % mel.length + mel.length) % mel.length;
      notes = mel.slice(start, start + 8);
    }
    notes = notes.slice(0, 16);
    if (!notes.length) return [];
    var t0 = num(notes[0].t, 0);
    return notes.map(function (n) {
      return { t: Math.max(0, num(n.t, 0) - t0), dur: clamp(num(n.dur, 0.3), 0.08, 1.5), midi: num(n.midi, 60) };
    }).filter(function (n) { return n.t < 8; });
  }
  function phraseCount(analysis) {
    var ph = arr(analysis && analysis.phrases), mel = arr(analysis && analysis.melody);
    return ph.length || Math.ceil(mel.length / 8) || 0;
  }
  function melodyNote(analysis, index) {
    var mel = arr(analysis && analysis.melody);
    if (!mel.length) return null;
    var n = mel[((Math.round(num(index, 0)) % mel.length) + mel.length) % mel.length];
    return n ? num(n.midi, 60) : null;
  }

  // Register follows the hour: morning higher, afternoon as written, evening and night an octave down.
  function registerShift(hour) {
    hour = num(hour, 12);
    if (hour >= 6 && hour < 12) return 12;
    if (hour >= 12 && hour < 18) return 0;
    return -12;
  }
  function fitRegister(midi, shift) {
    var m = num(midi, 60) + shift;
    while (m > 88) m -= 12;
    while (m < 45) m += 12;
    return m;
  }

  // ------------------------------------------------------------ words
  function recipeWords(tb, vocalId, accId, lang, rainOn) {
    if (!tb) return "";
    var parts = [];
    var v = findById(tb.vocals, vocalId), a = findById(tb.accompaniments, accId);
    if (a && a.aligned === false) parts.push(label(a, lang));
    else {
      if (v) parts.push(label(v, lang));
      if (a) parts.push(label(a, lang));
    }
    parts.push(label(tb, lang));
    var rl = findById(tb.layers, "rain");
    if (rainOn && rl) parts.push(label(rl, lang));
    return parts.join(" · ");
  }

  function fmtTime(s) {
    s = Math.max(0, Math.floor(num(s, 0)));
    var m = Math.floor(s / 60), r = s % 60;
    return m + ":" + (r < 10 ? "0" : "") + r;
  }
  function pad2(n) { return (n < 10 ? "0" : "") + n; }
  function hourKey(d) { return d.getFullYear() + "-" + pad2(d.getMonth() + 1) + "-" + pad2(d.getDate()) + "T" + pad2(d.getHours()); }
  function clockText(d) { return pad2(d.getHours()) + ":" + pad2(d.getMinutes()); }

  // ------------------------------------------------------------ hourly chime
  // check(nowMs, {enabled, audioRunning}) is called from every clock tick and on visibilitychange; it reads the
  // wall clock, so a throttled background tab cannot make it fire twice or drift. At most one result per hour:
  //   {kind:"fire", hour}            the hour just turned and sound is possible: play it
  //   {kind:"missed", reason, hour}  "locked" (no gesture yet: sound not allowed) or "late" (tab asleep past grace)
  function makeChime(opts) {
    opts = opts || {};
    var graceMs = num(opts.graceMs, 5 * 60 * 1000);
    var lastKey = null;
    function check(nowMs, st) {
      st = st || {};
      var d = new Date(nowMs);
      var key = hourKey(d);
      if (lastKey === null) { lastKey = key; return null; }   // no chime for the hour the page opened in
      if (key === lastKey) return null;
      lastKey = key;
      if (!st.enabled) return null;
      var top = new Date(d.getFullYear(), d.getMonth(), d.getDate(), d.getHours(), 0, 0, 0).getTime();
      var hour = d.getHours();
      if (nowMs - top > graceMs) return { kind: "missed", reason: "late", hour: hour };
      if (!st.audioRunning) return { kind: "missed", reason: "locked", hour: hour };
      return { kind: "fire", hour: hour };
    }
    return { check: check, _lastKey: function () { return lastKey; } };
  }

  // ------------------------------------------------------------ press and hold
  // One classifier for mouse, touch, pen and keyboard. down() starts a press; a long press fires from the timer
  // as soon as it is reached (the owner feels it while still holding); up() before that is a short press;
  // cancel() (pointer left, pointercancel, context menu, blur) ends it with nothing. Only one press at a time.
  function makeHold(opts) {
    opts = opts || {};
    var longMs = num(opts.longMs, 650);
    var setT = opts.setTimeout || root.setTimeout, clearT = opts.clearTimeout || root.clearTimeout;
    var onPress = opts.onPress || function () {};
    var onState = opts.onState || function () {};
    var active = null;   // {source, timer, fired}
    function down(source) {
      if (active) return false;
      active = { source: source || "pointer", fired: false, timer: null };
      var me = active;
      active.timer = setT(function () {
        if (active !== me) return;
        me.fired = true;
        onPress("long", me.source);
        onState("long-fired");
      }, longMs);
      onState("down");
      return true;
    }
    function up(source) {
      if (!active) return null;
      if (source && active.source !== source) return null;
      var me = active; active = null;
      clearT(me.timer);
      onState("up");
      if (me.fired) return "long";
      onPress("short", me.source);
      return "short";
    }
    function cancel() {
      if (!active) return;
      var me = active; active = null;
      clearT(me.timer);
      onState("cancel");
    }
    return { down: down, up: up, cancel: cancel, isDown: function () { return !!active; }, longMs: longMs };
  }

  // ------------------------------------------------------------ tempo ramp plan (section 6.3)
  // The server's plan is read tolerantly; anything missing falls back to the numbers in the contract.
  var PLAN_DEFAULTS = {
    start: { rate0: 0.84, rate1: 1.0, ramp_s: 600, ramp_demo_s: 60, fade_after_active_s: 45, fade_demo_s: 10 },
    low: { rate0: 0.94, rate1: 1.0, hold_s: 180, hold_demo_s: 20, open_s: 360, open_demo_s: 40, lowpass_hz: 2500 }
  };
  function pick(o, keys, d) {
    for (var i = 0; i < keys.length; i++) { var v = o && o[keys[i]]; if (typeof v === "number" && isFinite(v)) return v; }
    return d;
  }
  function normPlan(plan, mode, demo) {
    var p = plan || {};
    if (p[mode] && typeof p[mode] === "object") p = p[mode];   // plan may be keyed by mode
    var pts = Array.isArray(p.points) ? p.points : (Array.isArray(p.steps) ? p.steps : null);
    var points = null;
    if (pts && pts.length >= 2) {
      points = pts.map(function (q) {
        return Array.isArray(q) ? { t: num(q[0], 0), rate: num(q[1], 1), lowpass_hz: q.length > 2 ? num(q[2], null) : null }
          : { t: num(q.t, 0), rate: num(q.rate, 1), lowpass_hz: q.lowpass_hz == null ? null : num(q.lowpass_hz, null) };
      }).sort(function (a, b) { return a.t - b.t; });
    }
    // segments [{t0, t1, rate0, rate1, lowpass_hz}] (lowpass_hz a number, null = open, or [from, to])
    var segments = null;
    if (Array.isArray(p.segments) && p.segments.length) {
      segments = p.segments.map(function (q) {
        var lp = q && q.lowpass_hz;
        return { t0: num(q && q.t0, 0), t1: num(q && q.t1, 0), rate0: num(q && q.rate0, 1), rate1: num(q && q.rate1, 1),
          lp: Array.isArray(lp) ? [lp[0] == null ? null : num(lp[0], null), lp[1] == null ? null : num(lp[1], null)] : (lp == null ? null : num(lp, null)) };
      }).sort(function (a, b) { return a.t0 - b.t0; });
    }
    if (mode === "low") {
      var L = PLAN_DEFAULTS.low;
      return {
        mode: "low", points: points, segments: segments,
        rate0: pick(p, ["rate0", "start_rate", "low_rate", "rate_start"], L.rate0),
        fade_s: pick(p, ["fade_s"], 4),
        rate1: pick(p, ["rate1", "end_rate", "rate_end"], L.rate1),
        hold_s: pick(p, demo ? ["hold_demo_s", "hold_s"] : ["hold_s"], demo ? L.hold_demo_s : L.hold_s),
        open_s: pick(p, demo ? ["open_demo_s", "open_s", "ramp_s"] : ["open_s", "ramp_s"], demo ? L.open_demo_s : L.open_s),
        lowpass_hz: pick(p, ["lowpass_hz", "cutoff_hz"], L.lowpass_hz),
        timebase: p.timebase || "night", fade_after_active_s: null
      };
    }
    var S = PLAN_DEFAULTS.start;
    return {
      mode: "start", points: points, segments: segments,
      rate0: pick(p, ["rate0", "start_rate", "rate_start"], S.rate0),
      rate1: pick(p, ["rate1", "end_rate", "rate_end"], S.rate1),
      ramp_s: pick(p, demo ? ["ramp_demo_s", "ramp_s", "duration_s"] : ["ramp_s", "duration_s"], demo ? S.ramp_demo_s : S.ramp_s),
      fade_after_active_s: pick(p, demo ? ["fade_demo_s", "fade_after_active_s", "fade_out_after_active_s", "fade_after_s"]
        : ["fade_after_active_s", "fade_out_after_active_s", "fade_after_s"], demo ? S.fade_demo_s : S.fade_after_active_s),
      fade_s: pick(p, ["fade_s"], 4),
      lowpass_hz: null, timebase: p.timebase || "orig"
    };
  }
  var STEP = 0.01;   // playbackRate moves in steps of 0.01
  function stepRate(r) { return Math.round(r / STEP) / Math.round(1 / STEP); }
  // Where the ramp is after `el` seconds: {rate, lowpass_hz (null = open), phase, done}
  function rampAt(np, el) {
    el = Math.max(0, num(el, 0));
    if (np.segments) {
      var G = np.segments, last = G[G.length - 1];
      for (var j = 0; j < G.length; j++) {
        var sg = G[j];
        if (el < sg.t1) {
          var fr = clamp((el - sg.t0) / Math.max(1e-6, sg.t1 - sg.t0), 0, 1);
          var lpv = sg.lp;
          if (Array.isArray(lpv)) {
            var lf = lpv[0] == null ? 18000 : lpv[0], lt = lpv[1] == null ? 18000 : lpv[1];
            lpv = lf * Math.pow(lt / lf, fr);
            if (lpv >= 17999) lpv = null;
          }
          return { rate: stepRate(sg.rate0 + (sg.rate1 - sg.rate0) * fr), lowpass_hz: lpv,
            phase: j === 0 && np.mode === "low" ? "match" : (np.mode === "low" ? "open" : "ramp"), done: false };
        }
      }
      return { rate: stepRate(last.rate1), lowpass_hz: null, phase: "done", done: true };
    }
    if (np.points) {
      var P = np.points, r = P[P.length - 1].rate, lp = P[P.length - 1].lowpass_hz;
      for (var i = 0; i < P.length - 1; i++) {
        if (el < P[i + 1].t) {
          var f = (el - P[i].t) / Math.max(1e-6, P[i + 1].t - P[i].t);
          if (el < P[0].t) f = 0;
          r = P[i].rate + (P[i + 1].rate - P[i].rate) * clamp(f, 0, 1);
          lp = P[i].lowpass_hz;
          break;
        }
      }
      return { rate: stepRate(r), lowpass_hz: lp, phase: el >= P[P.length - 1].t ? "done" : "ramp", done: el >= P[P.length - 1].t };
    }
    if (np.mode === "low") {
      if (el < np.hold_s) return { rate: stepRate(np.rate0), lowpass_hz: np.lowpass_hz, phase: "match", done: false };
      var g = clamp((el - np.hold_s) / Math.max(1, np.open_s), 0, 1);
      // the filter opens exponentially from the cut-off to 18 kHz while the speed rises
      return { rate: stepRate(np.rate0 + (np.rate1 - np.rate0) * g), lowpass_hz: g >= 1 ? null : np.lowpass_hz * Math.pow(18000 / np.lowpass_hz, g),
        phase: g >= 1 ? "done" : "open", done: g >= 1 };
    }
    var h = clamp(el / Math.max(1, np.ramp_s), 0, 1);
    return { rate: stepRate(np.rate0 + (np.rate1 - np.rate0) * h), lowpass_hz: null, phase: h >= 1 ? "done" : "ramp", done: h >= 1 };
  }

  // ------------------------------------------------------------ colour
  function hexLum(h) {
    h = String(h).replace("#", "");
    if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
    var c = [0, 2, 4].map(function (i) {
      var v = parseInt(h.substr(i, 2), 16) / 255;
      return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  }
  function contrast(a, b) {
    var x = hexLum(a), y = hexLum(b);
    return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05);
  }

  // Palette in one place (the CSS repeats these exact values; a test keeps them equal).
  var PALETTE = {
    bg: "#F5F2EB", card: "#FAF8F3", border: "#E3DDD2", text: "#23201C", text2: "#6E665C",
    voice: "#A1442A", backing: "#4F6A2E", trigger: "#8A5A00", device: "#7A3E62",
    voice_tint: "#F3E2DA", backing_tint: "#E5EBDB", trigger_tint: "#F1E6CF", device_tint: "#EFE1E8", neutral_tint: "#EAE4D9",
    oled_bg: "#000000", oled_px: "#F2EEE6"
  };

  // The box's LED colour as a soft light on paper: hue kept, brought up to a visible level, half paper.
  function softLight(rgb) {
    if (!Array.isArray(rgb) || rgb.length < 3) return null;
    var c = rgb.slice(0, 3).map(function (x) { return clamp(num(x, 0), 0, 255); });
    var m = Math.max(c[0], c[1], c[2]);
    if (m <= 0) return null;
    var paper = [250, 248, 243];
    return "rgb(" + c.map(function (x, i) { return Math.round(0.5 * (x / m * 235) + 0.5 * paper[i]); }).join(",") + ")";
  }

  var core = {
    softLight: softLight,
    arr: arr, num: num, clamp: clamp, resolveUrl: resolveUrl, label: label, normBundle: normBundle, normSong: normSong,
    normTimebase: normTimebase, findById: findById, switchModel: switchModel, pickInTimebase: pickInTimebase,
    mapPosition: mapPosition, toOrigTime: toOrigTime, fromOrigTime: fromOrigTime, chordAt: chordAt,
    transposeChord: transposeChord, chorus: chorus, phraseNotes: phraseNotes, phraseCount: phraseCount,
    melodyNote: melodyNote, registerShift: registerShift, fitRegister: fitRegister, recipeWords: recipeWords,
    fmtTime: fmtTime, hourKey: hourKey, clockText: clockText, pad2: pad2, makeChime: makeChime, makeHold: makeHold,
    normPlan: normPlan, rampAt: rampAt, PLAN_DEFAULTS: PLAN_DEFAULTS, contrast: contrast, PALETTE: PALETTE
  };
  DuetP.core = core;
  if (typeof module !== "undefined" && module.exports) module.exports = core;
})(typeof window !== "undefined" ? window : globalThis);
