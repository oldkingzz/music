// Duet 1.0 — the "harmony observatory": a 3D structure of tilted concentric rings drawn on a Canvas 2D context with
// our own perspective projection (no WebGL). Contract: V1_CONTRACT.md §6 and §8 (DuetV1.scene).
//
// World frame: y is up, rings lie (nearly) in horizontal planes around the y axis. One full turn of a ring is the
// whole render (or the loop). The "now" meridian is fixed at world angle PHI_NOW (facing the default camera); the
// rings rotate under it, so whatever sits under the meridian is what is sounding.
//
// Rings (inner to outer): melody, harmony (stems harmony + chords, divided into beat cells coloured by chord
// function), bass, and a thin tension halo (radius per beat = tension of that beat; spectrum ticks on it).
//
// Look: light background, solid lines. Every part keeps one fixed colour (PALETTE, the same values as the
// --s-* tokens in v1.html). High tension (above 0.6) makes the tension ring thicker and shifts it toward red.
//
// Everything drawn comes from setData / setFrame / setSpectrum / setMix / pulse. Without data, the empty rings turn
// slowly (idle state). Hot paths (tick) avoid allocation: projection writes into module scalars, colour strings
// are prepared in setStyle, per-note depth buckets live in typed arrays prepared in setData.
(function (root) {
  "use strict";

  var TAU = Math.PI * 2;
  var PHI_NOW = Math.PI / 2;            // world angle of the now meridian (+z, toward the default camera)
  var STEMS = ["melody", "harmony", "chords", "bass", "source", "air"];
  var MAJOR = [0, 2, 4, 5, 7, 9, 11];
  var MAX_NOTES_PER_RING = 900;
  var MAX_HALO_POINTS = 256;
  var TENSION_HOT = 0.6;                // above this the tension ring thickens and turns toward red
  var HOT_STEPS = 8;
  var N_PULSES = 24;
  var SPEC_BINS = 64;
  var CAM_DEFAULT = { yaw: 0.0, pitch: 0.48, zoom: 1.0 };
  var PITCH_MIN = 0.08, PITCH_MAX = 1.30, ZOOM_MIN = 0.6, ZOOM_MAX = 2.6;
  var DIST = 6.0;
  var LONG_PRESS_MS = 450, DRAG_PX = 5;

  // Ring geometry (world units). Order by radius is part of the contract tests.
  var RING_DEFS = [
    { id: "melody",  stem: "melody",  stems: ["melody"],            r: 0.85, y: 0.42,  band: 0.24, tiltB: 0.0,  label: "旋律 Melody" },
    { id: "harmony", stem: "harmony", stems: ["harmony", "chords"], r: 1.32, y: 0.0,   band: 0.22, tiltB: 2.1,  label: "和声 Harmony" },
    { id: "bass",    stem: "bass",    stems: ["bass"],              r: 1.78, y: -0.38, band: 0.20, tiltB: 4.2,  label: "低音 Bass" },
    { id: "halo",    stem: "source",  stems: ["source", "air"],     r: 2.2,  y: -0.08, band: 0.30, tiltB: 1.0,  label: "张力 Tension" }
  ];

  // Fixed colours on the light background. Part colours equal the --s-* tokens in v1.html (a test compares them);
  // lines >= 3:1 against white, anything drawn as text >= 4.5:1.
  var PALETTE = {
    melody: "#a15c00", harmony: "#2a6fdb", chords: "#0c7c6f", bass: "#7b3fc4", source: "#646d80", air: "#858ea0",
    ink: "#131b2e", muted: "#5a657d", hot: "#c8382a", bgCool: "#f8fafd", bgWarm: "#fcf9f4"
  };
  // Chord function families: tonic (I iii vi), subdominant (ii IV), dominant (V vii°). Also drawn as text (>= 4.5:1).
  var FAMILIES = [
    { id: "tonic",       zh: "主功能",   en: "Tonic",       color: "#1f5fc9" },
    { id: "subdominant", zh: "下属功能", en: "Subdominant", color: "#1d7a45" },
    { id: "dominant",    zh: "属功能",   en: "Dominant",    color: "#a3307f" }
  ];
  for (var fi = 0; fi < FAMILIES.length; fi++) FAMILIES[fi].label = FAMILIES[fi].zh + " " + FAMILIES[fi].en;
  function chordFamily(z) {
    z = ((z | 0) % 7 + 7) % 7;
    if (z === 1 || z === 3) return 1;
    if (z === 4 || z === 6) return 2;
    return 0;
  }

  // ---------------------------------------------------------------- small numeric helpers
  function num(x, d) { x = +x; return (x === x && x !== Infinity && x !== -Infinity) ? x : d; }
  function clamp(x, a, b) { return x < a ? a : (x > b ? b : x); }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function hexRgb(h) { h = String(h).replace("#", ""); return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)]; }
  function mixHex(a, b, t) {   // "rgb(...)" between two hex colours
    var A = hexRgb(a), B = hexRgb(b), o = [];
    for (var i = 0; i < 3; i++) o.push(clamp(Math.round(lerp(A[i], B[i], t)), 0, 255));
    return "rgb(" + o[0] + "," + o[1] + "," + o[2] + ")";
  }

  // Deterministic hash → [0,1). No allocation.
  function rnd(seed) {
    var h = (seed | 0) ^ 0x9e3779b9;
    h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
    h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
    h ^= h >>> 16;
    return (h >>> 0) / 4294967296;
  }

  // ---------------------------------------------------------------- projection
  // cam = {yaw, pitch, dist, f, cx, cy}. View: rotate by yaw about y, then pitch about x; camera at +dist on the
  // view z axis looking toward the origin. Depth d = dist - z_view; scale s = f / d.
  var PX = 0, PY = 0, PS = 0, PD = 0;   // results of proj()
  function proj(cam, x, y, z) {
    var cyw = cam._cy, syw = cam._sy, cp = cam._cp, sp = cam._sp;
    var xr = cyw * x + syw * z;
    var zr = -syw * x + cyw * z;
    var y2 = cp * y - sp * zr;
    var z2 = sp * y + cp * zr;
    var d = cam.dist - z2;
    if (d < 0.2) d = 0.2;
    var s = cam.f / d;
    PX = cam.cx + xr * s; PY = cam.cy - y2 * s; PS = s; PD = d;
  }
  function camPrep(cam) {
    cam._cy = Math.cos(cam.yaw); cam._sy = Math.sin(cam.yaw);
    cam._cp = Math.cos(cam.pitch); cam._sp = Math.sin(cam.pitch);
    return cam;
  }
  function makeCam(o) {
    o = o || {};
    return camPrep({ yaw: num(o.yaw, 0), pitch: num(o.pitch, CAM_DEFAULT.pitch), dist: num(o.dist, DIST),
                     f: num(o.f, 900), cx: num(o.cx, 0), cy: num(o.cy, 0) });
  }
  // Public, allocating wrapper (tests, ui).
  function project(p3, cam) {
    var c = (cam && cam._cy !== undefined) ? camPrep(cam) : makeCam(cam);
    var x = p3.x !== undefined ? p3.x : p3[0], y = p3.y !== undefined ? p3.y : p3[1], z = p3.z !== undefined ? p3.z : p3[2];
    proj(c, num(x, 0), num(y, 0), num(z, 0));
    return { x: PX, y: PY, s: PS, d: PD };
  }

  // Ring basis after tilt: rotate u0=(1,0,0), v0=(0,0,1) by angle a about the horizontal axis k=(cos b, 0, sin b).
  function tiltBasis(a, b, out) {
    var kx = Math.cos(b), kz = Math.sin(b), c = Math.cos(a), s = Math.sin(a), t = 1 - c;
    // u0 = (1,0,0): k×u0 = (0*0 - kz*0, kz*1 - kx*0, kx*0 - 0*1) = (0, kz, 0); k·u0 = kx
    out[0] = c + kx * kx * t; out[1] = kz * s; out[2] = kz * kx * t;
    // v0 = (0,0,1): k×v0 = (0*1 - kz*0, kz*0 - kx*1, 0) = (0, -kx, 0); k·v0 = kz
    out[3] = kx * kz * t; out[4] = -kx * s; out[5] = c + kz * kz * t;
    return out;
  }
  function ringTilt(friction) { return 0.07 + 0.16 * clamp(num(friction, 0.3), 0, 1); }

  // ---------------------------------------------------------------- layout (pure)
  function beatToSec(b, bt) {
    var n = bt.length;
    if (n < 2) return b;
    if (b <= 0) return bt[0] + b * (bt[1] - bt[0]);
    var k = Math.floor(b);
    if (k >= n - 1) return bt[n - 1] + (b - (n - 1)) * (bt[n - 1] - bt[n - 2]);
    return bt[k] + (b - k) * (bt[k + 1] - bt[k]);
  }

  // data = {skeleton, harmony, render, arrangement?}; style = {friction}. Returns rings sorted by radius:
  // [{id, stem, stems, r, y, band, tiltA, tiltB, basis:Float64Array(6), notes:[{a0,a1,dr,midi,vel,src}],
  //   cells:[{a0,a1,z,fam,p,k}], halo:Float64Array(2n) (angle, dr) pairs, duration, derived}]
  function ringLayout(data, style) {
    data = data || {};
    var sk = data.skeleton || null, hm = data.harmony || null, rd = data.render || null;
    var arr = data.arrangement || (rd && rd.arrangement) || null;
    var base = (rd && rd.beat_times && rd.beat_times.length) ? rd : sk;
    var bt = (base && base.beat_times) ? base.beat_times : [];
    var dur = num(base && base.duration, 0);
    if (!(dur > 0) && bt.length) dur = num(bt[bt.length - 1], 0);
    var hasData = !!(sk || rd);
    if (!(dur > 0)) dur = 1;
    var tonic = num(sk && sk.tonic, 0) | 0;
    var M = num(sk && sk.M, 4) | 0 || 4;
    var skDur = num(sk && sk.duration, dur) || dur;
    var useBeats = bt.length >= 2;
    var A = TAU / dur;
    var tilt = ringTilt(style && style.friction);
    var chords = (hm && hm.chords) || [], tenH = (hm && hm.tension) || [];

    // Per-beat chord and tension in the time base's beats (j = 0..Kb-1). With a render, read them from its Frames
    // (contract fields only; right for tempo and for loop renders); otherwise from the Harmony.
    var frames = (base === rd && rd && rd.frames && rd.frames.length && useBeats) ? rd.frames : null;
    var hz = num(rd && rd.frames_hz, 20) || 20;
    var Kb = useBeats ? bt.length - 1 : chords.length;
    var bz = [], bten = [], bp = [], broman = [], bname = [], bok = [];
    for (var j0 = 0; j0 < Kb; j0++) {
      bz.push(0); bten.push(0); bp.push(1); broman.push(""); bname.push(""); bok.push(false);
      if (frames) {
        var mid = 0.5 * (num(bt[j0], 0) + num(bt[j0 + 1], 0));
        var fi = clamp(Math.floor(mid * hz), 0, frames.length - 1), fr = frames[fi];
        if (fr && fr.chord) {
          bz[j0] = chordFamilyIndex(fr.chord.z); broman[j0] = String(fr.chord.roman || ""); bname[j0] = String(fr.chord.name || "");
          bten[j0] = clamp(num(fr.tension, 0), 0, 1); bok[j0] = true;
        }
      }
    }
    // beat offset of a partial (loop) render relative to the skeleton's beats
    var off = 0;
    if (rd && rd.loop && rd.loop.bar0 !== undefined && base === rd) off = Math.max(0, num(rd.loop.bar0, 0) * M);
    else if (frames && chords.length > Kb && Kb > 0) off = matchOffset(bz, bten, bok, chords, tenH, Kb);
    for (var j1 = 0; j1 < Kb; j1++) {
      var hc = chords[j1 + off];
      if (bok[j1]) { if (hc && chordFamilyIndex(hc.z) === bz[j1]) bp[j1] = clamp(num(hc.p, 1), 0, 1); }
      else if (hc) {
        bz[j1] = chordFamilyIndex(hc.z); bp[j1] = clamp(num(hc.p, 1), 0, 1); broman[j1] = String(hc.roman || ""); bname[j1] = String(hc.name || "");
        bten[j1] = clamp(num(tenH[j1 + off], 0), 0, 1); bok[j1] = true;
      }
    }

    function evAngles(b0, b1, on, off_) {
      var t0, t1;
      if (useBeats && b0 !== undefined && b0 !== null) { t0 = beatToSec(num(b0, 0) - off, bt); t1 = beatToSec(num(b1, num(b0, 0) + 0.5) - off, bt); }
      else { var sc = dur / skDur; t0 = num(on, 0) * sc; t1 = num(off_, num(on, 0) + 0.25) * sc; }
      return [t0 * A, t1 * A];
    }
    function addNotes(list, evs, src, isSec) {
      if (!evs) return;
      for (var i = 0; i < evs.length && list.length < MAX_NOTES_PER_RING; i++) {
        var e = evs[i]; if (!e) continue;
        var midi = num(e.midi, NaN); if (midi !== midi) continue;
        var an = isSec ? evAngles(e.b_on, e.b_off, e.on, e.off) : evAngles(e.b_on, e.b_off);
        var a0 = an[0], a1 = an[1];
        if (!(a1 > a0)) a1 = a0 + 0.012;
        if (a1 <= 0 || a0 >= TAU) continue;   // outside this render (loop)
        a0 = Math.max(0, a0); a1 = Math.min(TAU, Math.max(a1, a0 + 0.012));
        list.push({ a0: a0, a1: a1, dr: 0, midi: midi, vel: clamp(num(e.vel, 0.8), 0, 1), src: src });
      }
    }
    function pitchOffsets(list, band) {
      if (!list.length) return;
      var lo = Infinity, hi = -Infinity, i;
      for (i = 0; i < list.length; i++) { lo = Math.min(lo, list[i].midi); hi = Math.max(hi, list[i].midi); }
      if (hi - lo < 12) { var m = (hi + lo) / 2; lo = m - 6; hi = m + 6; }
      for (i = 0; i < list.length; i++) list[i].dr = ((list[i].midi - lo) / (hi - lo) - 0.5) * band;
    }

    var rings = [];
    for (var ri = 0; ri < RING_DEFS.length; ri++) {
      var D = RING_DEFS[ri];
      rings.push({ id: D.id, stem: D.stem, stems: D.stems.slice(), r: D.r, y: D.y, band: D.band, label: D.label,
                   tiltA: tilt, tiltB: D.tiltB, basis: tiltBasis(tilt, D.tiltB, new Float64Array(6)),
                   notes: [], cells: [], halo: null, duration: dur, derived: false, hasData: hasData,
                   pitchLo: 48, pitchHi: 72, beatOffset: off });
    }
    var mel = rings[0], har = rings[1], bas = rings[2], hal = rings[3];

    // melody: arrangement melody if given, else the skeleton's contour
    if (arr && arr.stems && arr.stems.melody && arr.stems.melody.length) addNotes(mel.notes, arr.stems.melody, "melody", false);
    else if (sk && sk.melody) addNotes(mel.notes, sk.melody, "melody", true);
    // harmony ring: second voice + chord stem (only when an arrangement is supplied)
    if (arr && arr.stems) { addNotes(har.notes, arr.stems.harmony, "harmony", false); addNotes(har.notes, arr.stems.chords, "chords", false); }
    // bass: arrangement bass, else the root of each beat's chord (derived from the real chord path, marked derived)
    if (arr && arr.stems) addNotes(bas.notes, arr.stems.bass, "bass", false);
    else {
      var roots = [];
      for (var c = 0; c < Kb; c++) if (bok[c]) roots.push({ b_on: c + off, b_off: c + off + 0.9, midi: 36 + ((tonic + MAJOR[bz[c]]) % 12), vel: 0.7 });
      if (roots.length) { addNotes(bas.notes, roots, "bass", false); bas.derived = true; }
    }
    pitchOffsets(mel.notes, mel.band * 0.9); pitchOffsets(har.notes, har.band * 0.8); pitchOffsets(bas.notes, bas.band * 0.8);
    setRange(mel); setRange(har); setRange(bas);

    // beat cells on the harmony ring + halo tension points (angle at mid-beat)
    var pts = [], nT = 0;
    for (var j = 0; j < Kb; j++) {
      if (!bok[j]) continue;
      var a0, a1;
      if (useBeats) { a0 = num(bt[j], 0) * A; a1 = num(bt[j + 1], 0) * A; }
      else { a0 = j / Kb * TAU; a1 = (j + 1) / Kb * TAU; }
      if (!(a1 > a0)) continue;
      har.cells.push({ a0: a0, a1: a1, z: bz[j], fam: chordFamily(bz[j]), p: bp[j], k: j + off, roman: broman[j], name: bname[j] });
      pts.push(0.5 * (a0 + a1), bten[j]); nT++;
    }
    if (nT > MAX_HALO_POINTS) {   // keep the max of each bin so peaks survive
      var red = [], per = nT / MAX_HALO_POINTS;
      for (var bi = 0; bi < MAX_HALO_POINTS; bi++) {
        var s0 = Math.floor(bi * per), s1 = Math.max(s0 + 1, Math.floor((bi + 1) * per)), mx = 0, ang = 0;
        for (var q = s0; q < s1 && q < nT; q++) { if (pts[2 * q + 1] >= mx) { mx = pts[2 * q + 1]; } ang += pts[2 * q]; }
        red.push(ang / (s1 - s0), mx);
      }
      pts = red; nT = MAX_HALO_POINTS;
    }
    hal.halo = new Float64Array(pts.length);
    for (var hp = 0; hp < pts.length; hp++) hal.halo[hp] = (hp & 1) ? pts[hp] * 0.22 : pts[hp];
    rings.sort(function (a, b) { return a.r - b.r; });
    return rings;
  }
  function chordFamilyIndex(z) { return ((num(z, 0) | 0) % 7 + 7) % 7; }
  // Which skeleton beat does render beat 0 correspond to? Best match of the render's per-beat chord (and tension)
  // against the Harmony; ties go to the earliest offset.
  function matchOffset(bz, bten, bok, chords, tenH, Kb) {
    var best = 0, bestS = -Infinity;
    for (var o = 0; o + Kb <= chords.length; o++) {
      var sc = 0;
      for (var j = 0; j < Kb; j++) {
        if (!bok[j]) continue;
        var c = chords[j + o];
        if (c && chordFamilyIndex(c.z) === bz[j]) sc += 1;
        sc -= Math.abs(num(tenH[j + o], 0) - bten[j]);
      }
      if (sc > bestS + 1e-9) { bestS = sc; best = o; }
    }
    return best;
  }
  function setRange(ring) {
    if (!ring.notes.length) return;
    var lo = Infinity, hi = -Infinity;
    for (var i = 0; i < ring.notes.length; i++) { lo = Math.min(lo, ring.notes[i].midi); hi = Math.max(hi, ring.notes[i].midi); }
    if (hi - lo < 12) { var m = (hi + lo) / 2; lo = m - 6; hi = m + 6; }
    ring.pitchLo = lo; ring.pitchHi = hi;
  }

  // ---------------------------------------------------------------- hit testing (pure)
  // Casts the pixel's ray into the scene and intersects it with each ring's (tilted) plane: a ring is hit when the
  // intersection lies inside its drawn band (|rho - r| <= band/2 + pad). When a plane is seen nearly edge-on, falls
  // back to the screen distance to the projected circle. Among hits the ring nearest the camera wins.
  // Returns the ring's stem ("melody" | "harmony" | "bass" | "source" for the halo) or null.
  var WX = 0, WY = 0, WZ = 0;
  function toWorld(c, xv, yv, zv) {   // inverse of the view rotation in proj()
    var yr = c._cp * yv + c._sp * zv, zr = -c._sp * yv + c._cp * zv;
    WX = c._cy * xv - c._sy * zr; WY = yr; WZ = c._sy * xv + c._cy * zr;
  }
  function hitTest(x, y, layout, cam) {
    if (!layout || !layout.length) return null;
    var c = (cam && cam._cy !== undefined) ? camPrep(cam) : makeCam(cam);
    x = num(x, NaN); y = num(y, NaN); if (x !== x || y !== y) return null;
    toWorld(c, 0, 0, c.dist); var ox = WX, oy = WY, oz = WZ;
    toWorld(c, (x - c.cx) / c.f, -(y - c.cy) / c.f, -1); var dx = WX, dy = WY, dz = WZ;
    var dl = Math.sqrt(dx * dx + dy * dy + dz * dz);
    var best = null, bestDepth = Infinity;
    for (var i = 0; i < layout.length; i++) {
      var R = layout[i], B = R.basis;
      var halo = R.id === "halo", half = halo ? 0.19 : R.band * 0.5, rc = halo ? R.r + 0.19 : R.r;
      var nx = B[1] * B[5] - B[2] * B[4], ny = B[2] * B[3] - B[0] * B[5], nz = B[0] * B[4] - B[1] * B[3];
      var den = nx * dx + ny * dy + nz * dz;
      if (Math.abs(den) / dl > 0.15) {
        var t = (nx * (0 - ox) + ny * (R.y - oy) + nz * (0 - oz)) / den;   // t = view depth of the hit point
        if (!(t > 0.2)) continue;
        var px = ox + t * dx, py = oy + t * dy - R.y, pz = oz + t * dz;
        var rho = Math.sqrt(px * px + py * py + pz * pz);
        var pad = Math.max(0.03, 6 * t / c.f);
        if (Math.abs(rho - rc) <= half + pad && t < bestDepth) { bestDepth = t; best = R.stem; }
      } else {
        var N = 120, lx = 0, ly = 0, minD = Infinity, sAt = 1, dAt = Infinity;
        var nr = halo ? 3 : 1;
        for (var ir = 0; ir < nr; ir++) {
          var r = halo ? R.r + 0.03 + ir * 0.12 : R.r;
          for (var n = 0; n <= N; n++) {
            var ph = n / N * TAU, co = Math.cos(ph), si = Math.sin(ph);
            proj(c, r * (co * B[0] + si * B[3]), R.y + r * (co * B[1] + si * B[4]), r * (co * B[2] + si * B[5]));
            if (n > 0) { var d = segDist(x, y, lx, ly, PX, PY); if (d < minD) { minD = d; sAt = PS; dAt = PD; } }
            lx = PX; ly = PY;
          }
        }
        var tol = Math.max(7, Math.min(22, sAt * half * 0.6));
        if (minD <= tol && dAt < bestDepth) { bestDepth = dAt; best = R.stem; }
      }
    }
    return best;
  }
  function segDist(px, py, ax, ay, bx, by) {
    var dx = bx - ax, dy = by - ay, L = dx * dx + dy * dy, t = 0;
    if (L > 0) t = clamp(((px - ax) * dx + (py - ay) * dy) / L, 0, 1);
    var qx = ax + t * dx - px, qy = ay + t * dy - py;
    return Math.sqrt(qx * qx + qy * qy);
  }

  // ---------------------------------------------------------------- the scene instance
  function createScene() {
    var S = {
      canvas: null, ctx: null, w: 0, h: 0, dpr: 1,
      cam: makeCam({}), yawT: CAM_DEFAULT.yaw, pitchT: CAM_DEFAULT.pitch, zoomT: 1, zoom: 1,
      layout: ringLayout(null, null), hasData: false, duration: 1,
      buckets: [], noteBright: [], noteSrc: [], ringMixed: [],
      frame: null, pos: 0, posValid: false, tension: 0, tensionS: 0, surprise: 0,
      levels: new Float64Array(6), levelsS: new Float64Array(4),
      spec: new Float32Array(SPEC_BINS),
      mute: new Uint8Array(4), solo: new Int8Array(1), part: new Uint8Array(4),
      warmth: 0.5, friction: 0.3, colors: null, lang: "zh",
      pulses: { ring: new Int8Array(N_PULSES), dr: new Float64Array(N_PULSES), t0: new Float64Array(N_PULSES), vel: new Float64Array(N_PULSES), head: 0 },
      ringPulse: new Float64Array(4),
      lastNow: 0, idleRot: 0, fade: 0.9, lastTickMs: -1, failed: false,
      clickFns: [], bg: null, listeners: [],
      ptr: { ids: [-1, -1], x: [0, 0], y: [0, 0], n: 0, downX: 0, downY: 0, downT: 0, dragged: false, alt: false, pinch0: 0, zoom0: 1 }
    };
    S.solo[0] = -1;
    var basisLive = [null, null, null, null];   // references to the layout's live bases (set every tick)
    var DASH = [3, 6], NODASH = [];

    function prepareBuckets() {
      S.buckets = []; S.noteBright = []; S.noteSrc = []; S.ringMixed = [];
      for (var i = 0; i < S.layout.length; i++) {
        var nts = S.layout[i].notes, src = new Uint8Array(nts.length), mixed = false;
        // the harmony ring carries two parts: chord-stem notes (1) are drawn in the chords colour
        for (var n = 0; n < nts.length; n++) if (nts[n].src === "chords") { src[n] = 1; mixed = true; }
        S.buckets.push(new Uint8Array(nts.length));
        S.noteBright.push(new Float32Array(nts.length));
        S.noteSrc.push(src); S.ringMixed.push(mixed);
      }
    }
    prepareBuckets();

    // Ring colours are fixed per part; warmth only tints the background a little (cool white .. warm white).
    // The tension ring's red shift is a precomputed table, so tick never builds colour strings.
    function setStyleColors() {
      var w = clamp(S.warmth, 0, 1), hot = [];
      for (var k = 0; k <= HOT_STEPS; k++) hot.push(mixHex(PALETTE.source, PALETTE.hot, k / HOT_STEPS));
      S.colors = {
        ring: [PALETTE.melody, PALETTE.harmony, PALETTE.bass, PALETTE.source],
        chords: PALETTE.chords,
        meridian: PALETTE.ink,
        text: PALETTE.muted,
        label: PALETTE.ink,
        bg: mixHex(PALETTE.bgCool, PALETTE.bgWarm, w),
        hot: hot
      };
      S.bg = null;
    }
    setStyleColors();

    function applyTilt() {
      var t = ringTilt(S.friction);
      for (var i = 0; i < S.layout.length; i++) { var R = S.layout[i]; R.tiltA = t; tiltBasis(t, R.tiltB, R.basis); }
    }
    function ringIndexOfStem(stem) {
      if (stem === "melody") return 0; if (stem === "harmony" || stem === "chords") return 1;
      if (stem === "bass") return 2; if (stem === "source" || stem === "air") return 3; return -1;
    }

    // ---------------------------------------------------------------- public API
    var api = {};
    api.mount = function (canvas) {
      if (S.canvas) unbind();
      S.canvas = canvas; S.ctx = canvas && canvas.getContext ? canvas.getContext("2d") : null;
      bind();
      api.resize();
    };
    api.resize = function () {
      var cv = S.canvas; if (!cv) return;
      var w = num(cv.clientWidth, 0), h = num(cv.clientHeight, 0);
      if (!(w > 0) || !(h > 0)) {
        if (cv.getBoundingClientRect) { var r = cv.getBoundingClientRect(); w = num(r.width, 0); h = num(r.height, 0); }
      }
      // hidden canvas (CSS size 0): keep the previous size rather than re-reading the backing store
      if (!(w > 0) || !(h > 0)) {
        if (S.w > 0 && S.h > 0) { w = S.w; h = S.h; }
        else { w = num(cv.width, 300) / clamp(num(root.devicePixelRatio, 1), 1, 2); h = num(cv.height, 150) / clamp(num(root.devicePixelRatio, 1), 1, 2); }
      }
      var dpr = clamp(num(root.devicePixelRatio, 1), 1, 2);
      S.w = w; S.h = h; S.dpr = dpr;
      var W = Math.round(w * dpr), H = Math.round(h * dpr);
      if (cv.width !== W) cv.width = W;
      if (cv.height !== H) cv.height = H;
      S.bg = null;
    };
    api.setData = function (d) {
      try {
        d = d || {};
        var L = ringLayout(d, { friction: S.friction });
        S.layout = L;
        S.hasData = !!(d.skeleton || d.render);
        S.duration = L[0].duration;
        S.posValid = false;
        prepareBuckets();
      } catch (e) {   // keep the previous layout
        var A = root.DuetV1 && root.DuetV1.api;
        if (A && typeof A.fail === "function") { try { A.fail(e, "scene.setData"); } catch (e2) { /* ignore */ } }
      }
    };
    api.setFrame = function (frame, positionSec) {
      S.frame = frame || null;
      var p = num(positionSec, frame ? num(frame.t, 0) : 0);
      S.pos = p; S.posValid = true;
      if (frame) {
        S.tension = clamp(num(frame.tension, 0), 0, 1);
        S.surprise = clamp(num(frame.surprise, 0), 0, 1);
        var L = frame.levels || {};
        for (var i = 0; i < 6; i++) S.levels[i] = clamp(num(L[STEMS[i]], 0), 0, 1);
      }
    };
    api.setSpectrum = function (u8) {
      if (!u8) return;
      var n = Math.min(SPEC_BINS, u8.length | 0);
      for (var i = 0; i < n; i++) { var v = num(u8[i], 0) / 255; S.spec[i] = v > S.spec[i] ? v : S.spec[i] * 0.85 + v * 0.15; }
    };
    api.setMix = function (mix) {
      mix = mix || {};
      var soloRing = -1;
      for (var r = 0; r < 4; r++) {
        var st = RING_DEFS[r].stems, all = true, any = false;
        for (var k = 0; k < st.length; k++) {
          var m = mix[st[k]] || {};
          if (m.mute) any = true; else all = false;
          if (m.solo) soloRing = r;
        }
        S.mute[r] = all ? 1 : 0; S.part[r] = (any && !all) ? 1 : 0;
      }
      S.solo[0] = soloRing;
    };
    api.pulse = function (stem, midi, vel) {
      var ri = ringIndexOfStem(stem); if (ri < 0) return;
      var R = findRing(RING_DEFS[ri].id), P = S.pulses, i = P.head;
      var span = Math.max(1, R.pitchHi - R.pitchLo);
      P.ring[i] = ri; P.dr[i] = clamp((num(midi, 60) - R.pitchLo) / span - 0.5, -0.7, 0.7) * R.band * 0.9;
      P.t0[i] = S.lastNow; P.vel[i] = clamp(num(vel, 0.8), 0, 1);
      P.head = (i + 1) % N_PULSES;
      S.ringPulse[ri] = Math.min(1.5, S.ringPulse[ri] + P.vel[i]);
    };
    api.setStyle = function (o) {
      o = o || {};
      if (o.warmth !== undefined) S.warmth = clamp(num(o.warmth, 0.5), 0, 1);
      if (o.friction !== undefined) S.friction = clamp(num(o.friction, 0.3), 0, 1);
      setStyleColors(); applyTilt();
    };
    api.setLang = function (l) { S.lang = l === "en" ? "en" : "zh"; };
    api.onRingClick = function (fn) { if (typeof fn === "function") S.clickFns.push(fn); };
    api.tick = function (nowMs) {
      try { draw(num(nowMs, S.lastNow + 16.7)); }
      catch (e) {
        if (!S.failed) {
          S.failed = true;
          var A = root.DuetV1 && root.DuetV1.api;
          if (A && typeof A.fail === "function") { try { A.fail(e, "scene.tick"); } catch (e2) { /* ignore */ } }
          else if (root.console) root.console.error("scene.tick", e);
        }
      }
    };
    api.camera = function () { return { yaw: S.cam.yaw, pitch: S.cam.pitch, zoom: S.zoom, yawT: S.yawT, pitchT: S.pitchT, zoomT: S.zoomT, f: S.cam.f, dist: S.cam.dist, cx: S.cam.cx, cy: S.cam.cy }; };
    api.layout = function () { return S.layout; };
    api.resetCamera = function () { S.yawT = CAM_DEFAULT.yaw; S.pitchT = CAM_DEFAULT.pitch; S.zoomT = CAM_DEFAULT.zoom; };
    // Total length of every array/typed array held by the instance (leak check in tests).
    api._arraySizes = function () { return sizeOf(S, 0); };
    api._state = S;
    function sizeOf(o, depth) {
      if (!o || typeof o !== "object" || depth > 4) return 0;
      if (o === S.canvas || o === S.ctx) return 0;
      var n = 0;
      if (Array.isArray(o) || ArrayBuffer.isView(o)) n += o.length;
      if (ArrayBuffer.isView(o)) return n;
      for (var k in o) if (Object.prototype.hasOwnProperty.call(o, k)) n += sizeOf(o[k], depth + 1);
      return n;
    }
    function findRing(id) { for (var i = 0; i < S.layout.length; i++) if (S.layout[i].id === id) return S.layout[i]; return S.layout[0]; }

    // ---------------------------------------------------------------- interaction
    function on(type, fn, opts) { if (S.canvas && S.canvas.addEventListener) { S.canvas.addEventListener(type, fn, opts); S.listeners.push([type, fn, opts]); } }
    function unbind() {
      for (var i = 0; i < S.listeners.length; i++) { var L = S.listeners[i]; try { S.canvas.removeEventListener(L[0], L[1], L[2]); } catch (e) { /* ignore */ } }
      S.listeners = [];
    }
    function local(ev) {
      var r = S.canvas.getBoundingClientRect ? S.canvas.getBoundingClientRect() : { left: 0, top: 0 };
      return [num(ev.clientX, 0) - num(r.left, 0), num(ev.clientY, 0) - num(r.top, 0)];
    }
    function nowMs() { return (root.performance && root.performance.now) ? root.performance.now() : Date.now(); }
    function guard(fn) { return function (ev) { try { fn(ev); } catch (e) { var A = root.DuetV1 && root.DuetV1.api; if (A && A.fail) A.fail(e, "scene.pointer"); } }; }
    function bind() {
      var P = S.ptr;
      function resetPtr() { P.ids[0] = -1; P.ids[1] = -1; P.n = 0; P.dragged = false; }
      api._resetPointers = resetPtr;
      on("pointerdown", guard(function (ev) {
        // only the main button; a right-click / ctrl-click opens the context menu and its pointerup may never come
        if (ev.button !== undefined && ev.button !== 0) return;
        if (ev.ctrlKey && ev.pointerType === "mouse") return;
        // a mouse is one pointer: whatever an earlier lost pointerup left behind is stale
        if (ev.pointerType === "mouse") resetPtr();
        var q = local(ev), slot = P.ids[0] === -1 ? 0 : (P.ids[1] === -1 ? 1 : -1);
        if (slot < 0) return;
        P.ids[slot] = ev.pointerId; P.x[slot] = q[0]; P.y[slot] = q[1]; P.n++;
        if (S.canvas.setPointerCapture) { try { S.canvas.setPointerCapture(ev.pointerId); } catch (e) { /* ignore */ } }
        if (P.n === 1) { P.downX = q[0]; P.downY = q[1]; P.downT = num(ev.timeStamp, nowMs()); P.dragged = false; P.alt = !!ev.altKey; }
        else if (P.n === 2) { P.dragged = true; P.pinch0 = Math.hypot(P.x[0] - P.x[1], P.y[0] - P.y[1]) || 1; P.zoom0 = S.zoomT; }
        if (ev.preventDefault) ev.preventDefault();
      }));
      on("pointermove", guard(function (ev) {
        var slot = P.ids[0] === ev.pointerId ? 0 : (P.ids[1] === ev.pointerId ? 1 : -1);
        if (slot < 0) return;
        var q = local(ev), dx = q[0] - P.x[slot], dy = q[1] - P.y[slot];
        P.x[slot] = q[0]; P.y[slot] = q[1];
        if (P.n >= 2) {
          var d = Math.hypot(P.x[0] - P.x[1], P.y[0] - P.y[1]) || 1;
          S.zoomT = clamp(P.zoom0 * d / P.pinch0, ZOOM_MIN, ZOOM_MAX);
          return;
        }
        if (!P.dragged && Math.hypot(q[0] - P.downX, q[1] - P.downY) > DRAG_PX) P.dragged = true;
        if (P.dragged) {
          S.yawT += dx * 0.0065;
          S.pitchT = clamp(S.pitchT + dy * 0.005, PITCH_MIN, PITCH_MAX);
        }
      }));
      function up(ev, cancelled) {
        var slot = P.ids[0] === ev.pointerId ? 0 : (P.ids[1] === ev.pointerId ? 1 : -1);
        if (slot < 0) return;
        P.ids[slot] = -1; P.n = Math.max(0, P.n - 1);
        if (S.canvas.releasePointerCapture) { try { S.canvas.releasePointerCapture(ev.pointerId); } catch (e) { /* ignore */ } }
        if (cancelled || P.dragged || P.n > 0) return;
        var q = local(ev);
        var stem = hitTest(q[0], q[1], S.layout, S.cam);
        if (!stem) return;
        var held = num(ev.timeStamp, nowMs()) - P.downT;
        var solo = !!(ev.altKey || P.alt || held > LONG_PRESS_MS);
        var R = null; for (var i = 0; i < S.layout.length; i++) if (S.layout[i].stem === stem) R = S.layout[i];
        var info = { solo: solo, ring: R ? R.id : stem, stems: R ? R.stems.slice() : [stem] };
        for (var j = 0; j < S.clickFns.length; j++) S.clickFns[j](stem, info);
      }
      on("pointerup", guard(function (ev) { up(ev, false); }));
      on("pointercancel", guard(function (ev) { up(ev, true); }));
      // capture lost without a pointerup (context menu, window switch): forget that pointer
      on("lostpointercapture", guard(function (ev) { up(ev, true); }));
      on("wheel", guard(function (ev) {
        // plain scrolling scrolls the page; zoom needs ⌘ / ctrl (a trackpad pinch arrives with ctrlKey set)
        if (!ev.ctrlKey && !ev.metaKey) return;
        var dy = num(ev.deltaY, 0) * (ev.deltaMode === 1 ? 16 : 1);
        S.zoomT = clamp(S.zoomT * Math.exp(-dy * 0.0012), ZOOM_MIN, ZOOM_MAX);
        if (ev.preventDefault) ev.preventDefault();
      }), { passive: false });
      on("dblclick", guard(function () { api.resetCamera(); }));
    }

    // ---------------------------------------------------------------- drawing
    function ringPoint(R, B, phi, rr) {
      var co = Math.cos(phi), si = Math.sin(phi);
      proj(S.cam, rr * (co * B[0] + si * B[3]), R.y + rr * (co * B[1] + si * B[4]), rr * (co * B[2] + si * B[5]));
    }
    function depthFactor() { return clamp((S.cam.dist + 2.3 - PD) / 4.6, 0, 1); }

    function draw(now) {
      var ctx = S.ctx; if (!ctx) return;
      var dt = S.lastTickMs < 0 ? 16.7 : clamp(now - S.lastTickMs, 0, 100);
      S.lastTickMs = now; S.lastNow = now;
      if (S.canvas && ((S.canvas.clientWidth && S.canvas.clientWidth !== S.w) || (S.canvas.clientHeight && S.canvas.clientHeight !== S.h) ||
                       clamp(num(root.devicePixelRatio, 1), 1, 2) !== S.dpr)) api.resize();
      var w = S.w, h = S.h; if (!(w > 0 && h > 0)) return;
      var k = 1 - Math.exp(-dt / 90);   // smoothing per tick
      S.fade = Math.exp(-dt / 220);      // after-glow of notes that just left the meridian

      // camera
      S.cam.yaw += (S.yawT - S.cam.yaw) * Math.min(1, k * 2);
      S.cam.pitch += (S.pitchT - S.cam.pitch) * Math.min(1, k * 2);
      S.zoom += (S.zoomT - S.zoom) * Math.min(1, k * 2);
      S.cam.cx = w * 0.5; S.cam.cy = h * 0.47; S.cam.dist = DIST;
      S.cam.f = Math.min(w, h) * 0.86 * S.zoom;
      camPrep(S.cam);

      // levels
      var L = S.levels, LS = S.levelsS;
      var lv0 = L[0], lv1 = Math.max(L[1], L[2]), lv2 = L[3], lv3 = Math.max(L[4], L[5]);
      LS[0] += (lv0 - LS[0]) * k; LS[1] += (lv1 - LS[1]) * k; LS[2] += (lv2 - LS[2]) * k; LS[3] += (lv3 - LS[3]) * k;
      S.tensionS += (S.tension - S.tensionS) * k * 0.6;
      for (var rp = 0; rp < 4; rp++) S.ringPulse[rp] *= Math.exp(-dt / 260);
      for (var sb = 0; sb < SPEC_BINS; sb++) S.spec[sb] *= Math.exp(-dt / 900);

      // rotation
      var dur = S.duration > 0 ? S.duration : 1, rot, posA;
      if (S.hasData && S.posValid) {
        var p = S.pos % dur; if (p < 0) p += dur;
        posA = p / dur * TAU; rot = PHI_NOW - posA;
      } else {
        // idle (no data, or data but nothing playing yet): slow turn, nothing is "now"
        S.idleRot -= dt * 0.00009;
        if (S.idleRot < -TAU) S.idleRot += TAU;
        posA = -1; rot = PHI_NOW + S.idleRot;
      }

      // live tilt with wobble (friction)
      var wob = 0.045 * S.friction, tA = ringTilt(S.friction);
      for (var bi = 0; bi < S.layout.length; bi++) {
        var Rb = S.layout[bi];
        // written into the layout itself so hitTest sees exactly what is drawn
        tiltBasis(tA + wob * Math.sin(now * 0.0006 * (1 + 0.8 * S.friction) + bi * 1.7), Rb.tiltB, Rb.basis);
        basisLive[bi] = Rb.basis;
      }

      ctx.setTransform(S.dpr, 0, 0, S.dpr, 0, 0);
      ctx.globalCompositeOperation = "source-over";
      ctx.globalAlpha = 1;
      ctx.setLineDash(NODASH);
      ctx.fillStyle = S.colors.bg;
      ctx.fillRect(0, 0, w, h);
      ctx.lineJoin = "round";

      for (var i = 0; i < S.layout.length; i++) {
        var R = S.layout[i], ri = ringIndexOfStem(R.stem);
        var B = basisLive[i];
        var muted = S.mute[ri] === 1 || (S.solo[0] >= 0 && S.solo[0] !== ri);
        var soloed = S.solo[0] === ri;
        var lvl = LS[ri] + 0.5 * S.ringPulse[ri];
        var gain = muted ? 0.35 : (S.part[ri] ? 0.8 : 1);
        if (R.id === "halo") drawHalo(ctx, R, B, rot, gain, muted);
        else drawRing(ctx, R, B, i, ri, rot, posA, lvl, gain, muted, soloed);
      }
      drawMeridian(ctx);
      drawPulses(ctx, rot, now);
      drawLabels(ctx, posA);
      ctx.globalCompositeOperation = "source-over";
      ctx.globalAlpha = 1;
      ctx.setLineDash(NODASH);
    }

    function strokeCircle(ctx, R, B, rr, segs) {
      ctx.beginPath();
      for (var n = 0; n <= segs; n++) {
        ringPoint(R, B, n / segs * TAU, rr);
        if (n === 0) ctx.moveTo(PX, PY); else ctx.lineTo(PX, PY);
      }
      ctx.stroke();
    }

    function drawRing(ctx, R, B, li, ri, rot, posA, lvl, gain, muted, soloed) {
      var col = S.colors.ring[ri];
      var breathe = 0.4 + 0.6 * clamp(lvl, 0, 1.4);
      ctx.strokeStyle = col;
      if (muted) ctx.setLineDash(DASH);
      // guide circle: a solid line in the part's colour (a soloed ring a little thicker); band edges faint
      ctx.lineWidth = (soloed ? 1.0 : 0) + 1.2 + 1.2 * clamp(breathe, 0, 1.4);
      ctx.globalAlpha = clamp((0.8 + 0.2 * clamp(breathe, 0, 1)) * gain, 0, 1);
      strokeCircle(ctx, R, B, R.r, 96);
      ctx.lineWidth = 0.7; ctx.globalAlpha = clamp(0.22 * gain, 0, 1);
      strokeCircle(ctx, R, B, R.r + R.band * 0.5, 72);
      strokeCircle(ctx, R, B, R.r - R.band * 0.5, 72);

      // beat cells (harmony ring): 3 families × 3 depth buckets → at most 9 fills, plus the lit cell
      if (R.cells.length) drawCells(ctx, R, B, rot, posA, gain, muted);

      // notes: compute depth bucket per note (one projection at the midpoint), then one stroke per bucket
      var notes = R.notes, bk = S.buckets[li], nb = S.noteBright[li], fade = S.fade;
      var srcs = S.noteSrc[li], nCol = S.ringMixed[li] ? 2 : 1;
      if (notes.length && bk && bk.length === notes.length) {
        var active = -1;
        for (var n = 0; n < notes.length; n++) {
          var nt = notes[n];
          ringPoint(R, B, 0.5 * (nt.a0 + nt.a1) + rot, R.r + nt.dr);
          var df = depthFactor();
          bk[n] = df < 0.34 ? 0 : (df < 0.67 ? 1 : 2);
          var isOn = (posA >= nt.a0 && posA < nt.a1) && S.posValid;
          nb[n] = isOn ? 1 : nb[n] * fade;
          if (nb[n] > 0.03) { bk[n] = nb[n] > 0.66 ? 3 : (nb[n] > 0.3 ? 4 : 5); active = 1; }
        }
        ctx.lineCap = "round";
        // one stroke per (depth bucket, part colour); far notes lighter, near notes thicker
        for (var cI = 0; cI < nCol; cI++) {
          ctx.strokeStyle = cI === 1 ? S.colors.chords : col;
          for (var b = 0; b < 3; b++) {
            ctx.lineWidth = (1.4 + 1.2 * b) * (0.8 + 0.4 * breathe);
            ctx.globalAlpha = clamp((0.75 + 0.125 * b) * gain, 0, 1);   // >= about 3:1 even on the far side
            ctx.beginPath();
            var any = false;
            for (var m = 0; m < notes.length; m++) if (bk[m] === b && srcs[m] === cI) { addArc(ctx, R, B, notes[m], rot); any = true; }
            if (any) ctx.stroke();
          }
          if (active > 0) {   // sounding (3) and fading (4, 5) notes: thicker, fully opaque while sounding
            for (var lv = 3; lv <= 5; lv++) {
              var anyL = false;
              ctx.beginPath();
              for (var a = 0; a < notes.length; a++) if (bk[a] === lv && srcs[a] === cI) { addArc(ctx, R, B, notes[a], rot); anyL = true; }
              if (!anyL) continue;
              ctx.lineWidth = (lv === 3 ? 3.6 : (lv === 4 ? 2.8 : 2.2)) + 1.4 * breathe;
              ctx.globalAlpha = clamp((lv === 3 ? 1 : (lv === 4 ? 0.8 : 0.65)) * gain, 0, 1);
              ctx.stroke();
            }
          }
        }
        ctx.strokeStyle = col;
      }
      if (muted) ctx.setLineDash(NODASH);
    }

    function addArc(ctx, R, B, nt, rot) {
      var span = nt.a1 - nt.a0, segs = Math.ceil(span / 0.05);
      if (segs < 1) segs = 1; else if (segs > 24) segs = 24;
      var rr = R.r + nt.dr;
      for (var s = 0; s <= segs; s++) {
        ringPoint(R, B, nt.a0 + span * s / segs + rot, rr);
        if (s === 0) ctx.moveTo(PX, PY); else ctx.lineTo(PX, PY);
      }
    }

    function drawCells(ctx, R, B, rot, posA, gain, muted) {
      var cells = R.cells, lit = -1;
      for (var c = 0; c < cells.length; c++) if (posA >= cells[c].a0 && posA < cells[c].a1) { lit = c; break; }
      if (!S.posValid) lit = -1;
      for (var f = 0; f < 3; f++) {
        ctx.fillStyle = FAMILIES[f].color;
        for (var d = 0; d < 3; d++) {
          var any = false;
          ctx.beginPath();
          for (var i = 0; i < cells.length; i++) {
            var C = cells[i]; if (C.fam !== f || i === lit) continue;
            ringPoint(R, B, 0.5 * (C.a0 + C.a1) + rot, R.r);
            var df = depthFactor(), db = df < 0.34 ? 0 : (df < 0.67 ? 1 : 2);
            if (db !== d) continue;
            addCell(ctx, R, B, C, rot, 0.08 + 0.92 * C.p); any = true;
          }
          if (any) { ctx.globalAlpha = clamp((0.12 + 0.08 * d) * gain, 0, 1); ctx.fill(); }
        }
      }
      if (lit >= 0) {
        var L = cells[lit];
        ctx.fillStyle = FAMILIES[L.fam].color; ctx.strokeStyle = FAMILIES[L.fam].color;
        ctx.globalAlpha = clamp((muted ? 0.2 : 0.4) * gain, 0, 1);
        ctx.beginPath(); addCell(ctx, R, B, L, rot, 1); ctx.fill();
        ctx.globalAlpha = clamp(gain, 0, 1); ctx.lineWidth = 1.4; ctx.stroke();
      }
      // thin cell dividers at each beat, one path
      ctx.strokeStyle = S.colors.ring[1]; ctx.lineWidth = 0.7; ctx.globalAlpha = clamp(0.3 * gain, 0, 1);
      ctx.beginPath();
      for (var j = 0; j < cells.length; j++) {
        ringPoint(R, B, cells[j].a0 + rot, R.r - R.band * 0.5); ctx.moveTo(PX, PY);
        ringPoint(R, B, cells[j].a0 + rot, R.r + R.band * 0.5); ctx.lineTo(PX, PY);
      }
      ctx.stroke();
    }

    // A cell = an annular sector; its radial thickness encodes the chord confidence p.
    function addCell(ctx, R, B, C, rot, thick) {
      var span = C.a1 - C.a0, segs = Math.ceil(span / 0.06);
      if (segs < 1) segs = 1; else if (segs > 8) segs = 8;
      var gap = Math.min(span * 0.08, 0.01);
      var a0 = C.a0 + gap, a1 = C.a1 - gap, hb = R.band * 0.5 * thick;
      for (var s = 0; s <= segs; s++) {
        ringPoint(R, B, a0 + (a1 - a0) * s / segs + rot, R.r + hb);
        if (s === 0) ctx.moveTo(PX, PY); else ctx.lineTo(PX, PY);
      }
      for (var t = segs; t >= 0; t--) { ringPoint(R, B, a0 + (a1 - a0) * t / segs + rot, R.r - hb); ctx.lineTo(PX, PY); }
      ctx.closePath();
    }

    // How far above the 0.6 line the tension is, 0..1 (0 at or below it).
    function hotAmount() { return clamp((Math.max(S.tension, S.tensionS) - TENSION_HOT) / (1 - TENSION_HOT), 0, 1); }
    function drawHalo(ctx, R, B, rot, gain, muted) {
      var ten = S.tensionS, base = R.r + 0.16 * ten, hot = hotAmount();
      // high tension: the ring line gets thicker and shifts from grey toward red (visible on white)
      var haloCol = hot > 0 ? S.colors.hot[Math.max(1, Math.round(hot * HOT_STEPS))] : S.colors.ring[3];
      ctx.strokeStyle = haloCol;
      if (muted) ctx.setLineDash(DASH);
      // tension contour (per beat, rotating with the piece)
      var H = R.halo;
      ctx.lineWidth = 1.2 + 1.2 * ten + (hot > 0 ? 1.5 + 3 * hot : 0);
      ctx.globalAlpha = clamp((0.7 + 0.3 * ten) * gain, 0, 1);
      ctx.beginPath();
      if (H && H.length >= 4) {
        var n = H.length >> 1;
        for (var i = 0; i <= n; i++) {
          var q = i % n;
          ringPoint(R, B, H[2 * q] + rot + (i === n ? TAU : 0), base + H[2 * q + 1]);
          if (i === 0) ctx.moveTo(PX, PY); else ctx.lineTo(PX, PY);
        }
      } else {
        for (var m = 0; m <= 128; m++) { ringPoint(R, B, m / 128 * TAU, base); if (m === 0) ctx.moveTo(PX, PY); else ctx.lineTo(PX, PY); }
      }
      ctx.stroke();
      // spectrum crown: symmetric around the now meridian, fixed in the world
      var sharp = S.friction > 0.5;
      ctx.lineCap = sharp ? "butt" : "round";
      ctx.strokeStyle = S.colors.ring[3];
      ctx.lineWidth = sharp ? 1.0 : 1.7;
      ctx.globalAlpha = clamp((0.45 + 0.4 * ten) * gain, 0, 1);
      ctx.beginPath();
      var any = false;
      for (var b = 0; b < SPEC_BINS; b++) {
        var v = S.spec[b]; if (v < 0.02) continue;
        var da = (b + 0.5) / SPEC_BINS * Math.PI * 0.92, len = 0.03 + 0.32 * v * (sharp ? 1.15 : 1);
        for (var side = -1; side <= 1; side += 2) {
          ringPoint(R, B, PHI_NOW + side * da, base + 0.04); ctx.moveTo(PX, PY);
          ringPoint(R, B, PHI_NOW + side * da, base + 0.04 + len); ctx.lineTo(PX, PY);
        }
        any = true;
      }
      if (any) ctx.stroke();
      if (muted) ctx.setLineDash(NODASH);
    }

    function drawMeridian(ctx) {
      var top = S.layout[0], bot = S.layout[S.layout.length - 1];
      ctx.strokeStyle = S.colors.meridian; ctx.lineCap = "round";
      ctx.lineWidth = 1; ctx.globalAlpha = 0.35;
      ctx.beginPath();
      // vertical line through the meridian points of each ring, from above the melody ring to below the halo
      proj(S.cam, 0, top.y + 0.55, top.r * 0.6); ctx.moveTo(PX, PY);
      for (var i = 0; i < S.layout.length; i++) { var R = S.layout[i]; ringPoint(R, basisLive[i], PHI_NOW, R.r); ctx.lineTo(PX, PY); }
      proj(S.cam, 0, bot.y - 0.35, bot.r); ctx.lineTo(PX, PY);
      ctx.stroke();
      // a short cross tick on each ring
      ctx.lineWidth = 2; ctx.globalAlpha = 0.7;
      ctx.beginPath();
      for (var j = 0; j < S.layout.length; j++) {
        var Q = S.layout[j];
        ringPoint(Q, basisLive[j], PHI_NOW, Q.r - Q.band * 0.55); ctx.moveTo(PX, PY);
        ringPoint(Q, basisLive[j], PHI_NOW, Q.r + Q.band * 0.55); ctx.lineTo(PX, PY);
      }
      ctx.stroke();
    }

    function drawPulses(ctx, rot, now) {
      var P = S.pulses, anyLive = false;
      for (var i = 0; i < N_PULSES; i++) {
        var age = now - P.t0[i];
        if (P.vel[i] <= 0 || age < 0 || age > 900) continue;
        var ri = P.ring[i], li = -1;
        for (var q = 0; q < S.layout.length; q++) if (ringIndexOfStem(S.layout[q].stem) === ri) li = q;
        if (li < 0) continue;
        var R = S.layout[li], B = basisLive[li], u = age / 900, half = 0.03 + 0.22 * u;
        if (!anyLive) { ctx.strokeStyle = S.colors.ring[ri]; ctx.lineCap = "round"; anyLive = true; }
        ctx.strokeStyle = S.colors.ring[ri];
        ctx.lineWidth = 2 + 5 * (1 - u);
        ctx.globalAlpha = clamp(P.vel[i] * (1 - u) * (1 - u), 0, 1);
        ctx.beginPath();
        for (var s = 0; s <= 8; s++) {
          ringPoint(R, B, PHI_NOW - half + 2 * half * s / 8, R.r + P.dr[i]);
          if (s === 0) ctx.moveTo(PX, PY); else ctx.lineTo(PX, PY);
        }
        ctx.stroke();
      }
    }

    function drawLabels(ctx, posA) {
      ctx.font = "13px -apple-system, \"PingFang SC\", \"Helvetica Neue\", sans-serif";
      ctx.textBaseline = "middle"; ctx.textAlign = "right";
      ctx.globalAlpha = 1;
      // left side of the screen in world terms: (x, z) = (-cos yaw, -sin yaw)
      var phiL = Math.atan2(-S.cam._sy, -S.cam._cy);
      for (var i = 0; i < S.layout.length; i++) {
        var R = S.layout[i], ri = ringIndexOfStem(R.stem);
        ringPoint(R, basisLive[i], phiL, R.r + R.band * 0.5);
        // text stays opaque (>= 4.5:1); a muted ring's label is grey instead of ink
        ctx.fillStyle = S.mute[ri] ? S.colors.text : S.colors.label;
        ctx.fillText(R.label, PX - 8, PY);
      }
      // the current chord above the meridian on the harmony ring
      var fr = S.frame;
      if (S.hasData && fr && fr.chord && fr.chord.roman !== undefined) {
        var H = S.layout[1];
        ringPoint(H, basisLive[1], PHI_NOW, H.r + H.band * 0.5);
        var fam = chordFamily(fr.chord.z);
        ctx.textAlign = "left";
        ctx.fillStyle = FAMILIES[fam].color;
        ctx.font = "600 15px -apple-system, \"PingFang SC\", \"Helvetica Neue\", sans-serif";
        ctx.fillText(String(fr.chord.roman), PX + 10, PY - 11);
        ctx.font = "13px -apple-system, \"PingFang SC\", \"Helvetica Neue\", sans-serif";
        ctx.fillStyle = S.colors.text;
        if (fr.chord.name) ctx.fillText(String(fr.chord.name), PX + 10, PY + 7);
      }
      // chord-function legend, bottom left, in the page's language; spacing from the measured label width
      var x = 16, y = S.h - 18;
      ctx.textAlign = "left";
      for (var f = 0; f < 3; f++) {
        var lab = S.lang === "en" ? FAMILIES[f].en : FAMILIES[f].zh;
        ctx.fillStyle = FAMILIES[f].color; ctx.fillRect(x, y - 5, 10, 10);
        ctx.fillStyle = S.colors.text; ctx.fillText(lab, x + 15, y);
        var mw = ctx.measureText ? num(ctx.measureText(lab).width, 0) : 0;
        x += 15 + Math.max(mw, lab.length * 7) + 18;
      }
    }

    return api;
  }

  var helpers = { project: project, ringLayout: ringLayout, hitTest: hitTest, chordFamily: chordFamily, FAMILIES: FAMILIES, PALETTE: PALETTE,
                  TENSION_HOT: TENSION_HOT,
                  tiltBasis: tiltBasis, beatToSec: beatToSec, rnd: rnd, makeCam: makeCam, PHI_NOW: PHI_NOW, RING_DEFS: RING_DEFS };
  var scene = createScene();
  scene._ = helpers;
  scene.create = function () { var s = createScene(); s._ = helpers; return s; };

  root.DuetV1 = root.DuetV1 || {};
  root.DuetV1.scene = scene;
  if (typeof module !== "undefined" && module.exports) module.exports = scene;
})(typeof window !== "undefined" ? window : (typeof globalThis !== "undefined" ? globalThis : this));
