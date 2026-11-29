// Tests for host/duet_host/web/v1/v1_scene.js (DuetV1.scene). Node only, no packages:
//   node host/tests/v1_scene_test.js
// Prints one line per check, then OK; exits 1 on any failure.
// What this cannot see: how it looks, real canvas rasterisation, real pointer event delivery, real frame rate.
"use strict";
const path = require("path");
const cp = require("child_process");

const FILE = path.join(__dirname, "..", "duet_host", "web", "v1", "v1_scene.js");
let failures = 0, passes = 0;
function check(name, ok, detail) {
  if (ok) { passes++; console.log("ok   " + name); }
  else { failures++; console.log("FAIL " + name + (detail !== undefined ? "  -- " + JSON.stringify(detail) : "")); }
}

// ---------------------------------------------------------------- node --check
try { cp.execFileSync(process.execPath, ["--check", FILE], { stdio: "pipe" }); check("node --check v1_scene.js", true); }
catch (e) { check("node --check v1_scene.js", false, String(e.stderr || e)); }

// ---------------------------------------------------------------- minimal window
const failLog = [];
global.window = { devicePixelRatio: 2, performance: { now: () => 0 }, console: console,
                  DuetV1: { api: { fail: (err, where) => failLog.push([String(err && err.stack || err), where]) } } };
const scene = require(FILE);
const H = scene._;
check("window.DuetV1.scene is the export", global.window.DuetV1.scene === scene);
check("helpers exported", ["project", "ringLayout", "hitTest"].every(k => typeof H[k] === "function"));
for (const k of ["mount", "resize", "setData", "setFrame", "setSpectrum", "setMix", "pulse", "setStyle", "tick", "onRingClick"])
  check("scene." + k + " is a function", typeof scene[k] === "function");

// ---------------------------------------------------------------- recording fake 2D context
const METHODS = ["save", "restore", "setTransform", "fillRect", "clearRect", "strokeRect", "beginPath", "closePath", "moveTo",
  "lineTo", "quadraticCurveTo", "bezierCurveTo", "arc", "stroke", "fill", "fillText", "setLineDash", "createRadialGradient",
  "createLinearGradient", "measureText", "rect"];
const NUM_PROPS = ["lineWidth", "globalAlpha", "shadowBlur", "lineDashOffset"];
const STR_PROPS = ["strokeStyle", "fillStyle", "font", "lineCap", "lineJoin", "globalCompositeOperation", "textAlign", "textBaseline", "shadowColor"];
function makeCtx() {
  const rec = { calls: [], bad: [], counts: {}, strokes: [] };
  const state = { lineWidth: 1, globalAlpha: 1, strokeStyle: "#000", fillStyle: "#000" };
  function finite(name, args) {
    for (let i = 0; i < args.length; i++) {
      const a = args[i];
      if (typeof a === "number" && !Number.isFinite(a)) rec.bad.push(name + "[" + i + "]=" + a);
      if (Array.isArray(a)) a.forEach(v => { if (typeof v !== "number" || !Number.isFinite(v)) rec.bad.push(name + " array " + v); });
    }
  }
  const target = {};
  METHODS.forEach(m => {
    target[m] = function () {
      const args = Array.prototype.slice.call(arguments);
      finite(m, args);
      rec.calls.push([m, args]);
      rec.counts[m] = (rec.counts[m] || 0) + 1;
      if (m === "stroke") rec.strokes.push({ style: state.strokeStyle, alpha: state.globalAlpha, width: state.lineWidth });
      if (m === "createRadialGradient" || m === "createLinearGradient") return { addColorStop: (o, c) => finite("addColorStop", [o]) };
      if (m === "measureText") return { width: 10 };
      return undefined;
    };
  });
  NUM_PROPS.forEach(p => Object.defineProperty(target, p, {
    get: () => state[p], set: v => {
      if (typeof v !== "number" || !Number.isFinite(v)) rec.bad.push(p + "=" + v);
      state[p] = v; rec.calls.push(["set " + p, [v]]);
    } }));
  STR_PROPS.forEach(p => Object.defineProperty(target, p, {
    get: () => state[p], set: v => {
      if (typeof v === "number" || (typeof v === "string" && /NaN|undefined|Infinity/.test(v))) rec.bad.push(p + "=" + v);
      state[p] = v; rec.calls.push(["set " + p, [v]]);
    } }));
  const ctx = new Proxy(target, {
    get(t, k) { if (k in t) return t[k]; if (typeof k === "symbol") return undefined; rec.bad.push("unknown ctx member " + String(k)); return undefined; },
    set(t, k, v) { if (k in t) { t[k] = v; return true; } rec.bad.push("unknown ctx prop set " + String(k)); return true; }
  });
  rec.reset = () => { rec.calls.length = 0; rec.counts = {}; rec.strokes.length = 0; };
  return { ctx, rec };
}
function makeCanvas(w, h) {
  const fc = makeCtx(), handlers = {};
  const canvas = {
    clientWidth: w, clientHeight: h, width: 300, height: 150,
    getContext: () => fc.ctx,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: w, height: h }),
    addEventListener: (t, fn) => { (handlers[t] = handlers[t] || []).push(fn); },
    removeEventListener: () => {},
    setPointerCapture: () => {}, releasePointerCapture: () => {}
  };
  canvas.fire = (t, ev) => (handlers[t] || []).forEach(fn => fn(Object.assign({ preventDefault() {} }, ev)));
  return { canvas, rec: fc.rec, handlers };
}

// ---------------------------------------------------------------- realistic fake data: 64 beats, 120 notes, 20 Hz frames
function fakeData(opts) {
  opts = opts || {};
  const bpm = 120, spb = 60 / bpm, K = 64;
  const beat_times = []; for (let k = 0; k <= K; k++) beat_times.push(+(k * spb).toFixed(6));
  const duration = beat_times[K];
  const melody = [];
  for (let i = 0; i < 120; i++) {
    const b_on = i * K / 120, b_off = b_on + 0.45;
    melody.push({ on: b_on * spb, off: b_off * spb, midi: 60 + [0, 2, 4, 5, 7, 9, 7, 4][i % 8] + (i % 16 < 8 ? 0 : 12), b_on, b_off });
  }
  const zs = [0, 3, 4, 0, 5, 1, 6, 0];
  const romans = ["I", "ii", "iii", "IV", "V", "vi", "vii°"], names = ["C", "Dm", "Em", "F", "G", "Am", "Bdim"];
  const chords = [], tension = [], surprise = [];
  for (let k = 0; k < K; k++) {
    const z = zs[Math.floor(k / 4) % zs.length];
    chords.push({ k, z, roman: romans[z], name: names[z], p: 0.5 + 0.5 * ((k * 37) % 10) / 10, belief: [1, 0, 0, 0, 0, 0, 0] });
    tension.push((z === 4 || z === 6) ? 0.8 : (z === 0 ? 0.15 : 0.45)); surprise.push(0.1);
  }
  const skeleton = { id: "abcdef123456", source: { kind: "demo", name: "fake" }, duration, bpm, M: 4, beat_times,
                     tonic: 0, mode: "major", key_name: "C major", key_confidence: 0.9, melody, chroma: [], has_audio: true };
  const harmony = { chords, tension, surprise, parts: {} };
  const frames = [];
  for (let i = 0; i < Math.round(duration * 20); i++) {
    const t = i / 20, beat = Math.min(K - 1, Math.floor(t / spb)), c = chords[beat];
    frames.push({ t, beat, bar: Math.floor(beat / 4), phase: (t / spb) % 1, chord: { z: c.z, roman: c.roman, name: c.name },
                  tension: tension[beat], surprise: 0.1,
                  levels: { melody: 0.5 + 0.4 * Math.sin(t * 3), harmony: 0.4, chords: 0.3, bass: 0.6, source: 0.2, air: 0 },
                  servo_deg: 90, oled: ["", "", "", ""] });
  }
  const render = { render_id: "r1", session: "s1", settings: {}, sr: 22050, duration, stems: ["melody", "harmony", "chords", "bass", "source", "air"],
                   frames_hz: 20, frames, beat_times };
  if (opts.arrangement) {
    const harm = [], chs = [], bass = [];
    for (let k = 0; k < K; k++) {
      const root = [0, 2, 4, 5, 7, 9, 11][chords[k].z];
      harm.push({ b_on: k, b_off: k + 0.9, midi: 55 + root, vel: 0.6 });
      for (let j = 0; j < 3; j++) chs.push({ b_on: k + j * 0.33, b_off: k + j * 0.33 + 0.3, midi: 60 + root + [0, 4, 7][j], vel: 0.5 });
      bass.push({ b_on: k, b_off: k + 0.95, midi: 36 + root, vel: 0.8 });
    }
    render.arrangement = { stems: { melody, harmony: harm, chords: chs, bass }, style: {} };
  }
  return { skeleton, harmony, render };
}

// ---------------------------------------------------------------- projection maths
(function () {
  const cams = [[0, 0.48], [0.7, 0.15], [2.5, 1.1], [-1.2, 0.9], [3.9, 0.3]].map(([yaw, pitch]) => ({ yaw, pitch, dist: 5, f: 900, cx: 700, cy: 450 }));
  let okOrigin = true, okAxis = true, okNear = true, okTurn = true, okFinite = true;
  for (const c of cams) {
    const o = H.project({ x: 0, y: 0, z: 0 }, c);
    if (Math.abs(o.x - 700) > 1e-9 || Math.abs(o.y - 450) > 1e-9) okOrigin = false;
    // points on the camera's optical axis: inverse-rotate (0, 0, k) from view to world
    for (const k of [-2, -0.5, 1.5, 3]) {
      const sp = Math.sin(c.pitch), cpp = Math.cos(c.pitch), sy = Math.sin(c.yaw), cy = Math.cos(c.yaw);
      const yr = sp * k, zr = cpp * k, xr = 0;
      const p = { x: cy * xr - sy * zr, y: yr, z: sy * xr + cy * zr };
      const q = H.project(p, c);
      if (Math.abs(q.x - 700) > 1e-6 || Math.abs(q.y - 450) > 1e-6) okAxis = false;
      const qn = H.project({ x: p.x * 1.0, y: p.y, z: p.z }, c), qf = H.project({ x: 0, y: 0, z: 0 }, c);
      if (k > 0 && !(qn.s > qf.s)) okNear = false;
      if (k < 0 && !(qn.s < qf.s)) okNear = false;
    }
    const p = { x: 0.7, y: -0.3, z: 1.1 };
    const a = H.project(p, c), b = H.project(p, Object.assign({}, c, { yaw: c.yaw + 2 * Math.PI })), d = H.project(p, Object.assign({}, c, { pitch: c.pitch + 2 * Math.PI }));
    if (Math.abs(a.x - b.x) > 1e-9 || Math.abs(a.y - b.y) > 1e-9 || Math.abs(a.x - d.x) > 1e-9 || Math.abs(a.y - d.y) > 1e-9) okTurn = false;
    if (![a.x, a.y, a.s].every(Number.isFinite)) okFinite = false;
  }
  check("projection: origin projects to the centre (5 cameras)", okOrigin);
  check("projection: points on the optical axis project to the centre", okAxis);
  check("projection: nearer points are larger", okNear);
  check("projection: rotating yaw or pitch by 2π is identity", okTurn);
  check("projection: finite output", okFinite);
  const behind = H.project({ x: 0, y: 0, z: 50 }, cams[0]);
  check("projection: a point behind the camera stays finite", [behind.x, behind.y, behind.s].every(Number.isFinite));
  const near = H.project({ x: 1, y: 0, z: 2 }, { yaw: 0, pitch: 0, dist: 5, f: 900, cx: 0, cy: 0 });
  const far = H.project({ x: 1, y: 0, z: -2 }, { yaw: 0, pitch: 0, dist: 5, f: 900, cx: 0, cy: 0 });
  check("projection: same x nearer is further from centre", Math.abs(near.x) > Math.abs(far.x), [near.x, far.x]);
})();

// ---------------------------------------------------------------- ringLayout
(function () {
  const D = 40;
  const notesOnly = { skeleton: { duration: D, melody: [{ on: 10, off: 11, midi: 64 }, { on: 0, off: 2, midi: 60 }, { on: 30, off: 31, midi: 72 }] } };
  const L = H.ringLayout(notesOnly);
  const ids = L.map(r => r.id);
  check("ringLayout: four rings melody < harmony < bass < halo", JSON.stringify(ids) === '["melody","harmony","bass","halo"]', ids);
  check("ringLayout: radii strictly increasing", L.every((r, i) => i === 0 || r.r > L[i - 1].r));
  const mel = L[0].notes;
  const want = [10, 0, 30].map(t => 2 * Math.PI * t / D);
  check("ringLayout: note at time t sits at angle 2π·t/duration (seconds input)", mel.length === 3 && mel.every((n, i) => Math.abs(n.a0 - want[i]) < 1e-9),
        mel.map(n => n.a0));
  check("ringLayout: higher pitch → larger radial offset", mel[2].dr > mel[0].dr && mel[0].dr > mel[1].dr, mel.map(n => n.dr));
  const fd = fakeData();
  const L2 = H.ringLayout(fd);
  const n17 = fd.skeleton.melody[17], m17 = L2[0].notes[17];
  check("ringLayout: beat-based note at angle 2π·t/duration (render beat_times)", Math.abs(m17.a0 - 2 * Math.PI * n17.on / fd.render.duration) < 1e-6, [m17.a0, n17.on]);
  check("ringLayout: 64 chord cells on the harmony ring", L2[1].cells.length === 64);
  check("ringLayout: cell k spans beat k", Math.abs(L2[1].cells[10].a0 - 2 * Math.PI * 10 / 64) < 1e-9 && Math.abs(L2[1].cells[10].a1 - 2 * Math.PI * 11 / 64) < 1e-9);
  check("ringLayout: chord families tonic/sub/dom", H.chordFamily(0) === 0 && H.chordFamily(5) === 0 && H.chordFamily(2) === 0 && H.chordFamily(1) === 1 &&
        H.chordFamily(3) === 1 && H.chordFamily(4) === 2 && H.chordFamily(6) === 2);
  check("ringLayout: halo carries one tension point per beat", L2[3].halo.length === 128);
  check("ringLayout: bass derived from chord roots when no arrangement", L2[2].notes.length === 64 && L2[2].derived === true);
  const L3 = H.ringLayout(fakeData({ arrangement: true }));
  check("ringLayout: arrangement fills harmony ring (harmony + chords)", L3[1].notes.length === 64 + 192 && !L3[2].derived);
  // tempo-stretched render: beats still map through the render's beat_times
  const fs = fakeData(); fs.render.beat_times = fs.render.beat_times.map(t => t * 1.25); fs.render.duration *= 1.25;
  const L4 = H.ringLayout(fs);
  check("ringLayout: tempo-scaled render keeps the same angles", Math.abs(L4[0].notes[17].a0 - m17.a0) < 1e-9);
  const empty = H.ringLayout(null);
  check("ringLayout: empty data → four empty rings", empty.length === 4 && empty.every(r => r.notes.length === 0 && r.cells.length === 0));
  // loop render: bars 4..7 only
  const fl = fakeData(); fl.render.loop = { bar0: 4, bar1: 8 }; fl.render.beat_times = fl.render.beat_times.slice(0, 17); fl.render.duration = 8;
  const L5 = H.ringLayout(fl);
  check("ringLayout: loop render keeps only the loop's cells", L5[1].cells.length === 16 && L5[1].cells[0].k === 16, L5[1].cells.length);
})();

// ---------------------------------------------------------------- hitTest
(function () {
  const L = H.ringLayout(fakeData());
  const cams = [[0, 0.48], [0.8, 0.2], [-2.0, 1.1], [2.9, 0.75]].map(([yaw, pitch]) => ({ yaw, pitch, dist: 6, f: 774, cx: 700, cy: 423 }));
  function world(R, phi, r) {
    const B = R.basis, c = Math.cos(phi), s = Math.sin(phi); r = r === undefined ? R.r : r;
    return { x: r * (c * B[0] + s * B[3]), y: R.y + r * (c * B[1] + s * B[4]), z: r * (c * B[2] + s * B[5]) };
  }
  let bad = [], badGap = [], badBand = [], badOut = [];
  for (const c of cams) {
    // the screen-front and the two screen-side directions for this yaw
    const front = Math.atan2(Math.cos(c.yaw), -Math.sin(c.yaw)) ;   // world (x,z) ∝ (-sin yaw, cos yaw) faces the camera
    for (const phi of [front, front + Math.PI / 2, front - Math.PI / 2]) {
      L.forEach((R, i) => {
        const p = H.project(world(R, phi), c), got = H.hitTest(p.x, p.y, L, c);
        if (got !== R.stem) bad.push([c.yaw, c.pitch, +phi.toFixed(2), R.id, got]);
        // in-3D gaps are only screen gaps where the rings face the camera; at the sides a ring's far half can
        // legitimately overlap the gap on screen, so gaps are checked on the front meridian only
        if (i + 1 < L.length && phi === front) {
          // screen midpoint between R's outer band edge and Q's inner band edge (each in its own plane)
          const Q = L[i + 1];
          const e1 = H.project(world(R, phi, R.r + R.band / 2), c), e2 = H.project(world(Q, phi, Q.r - (Q.id === "halo" ? 0 : Q.band / 2)), c);
          const gx = (e1.x + e2.x) / 2, gy = (e1.y + e2.y) / 2, gg = H.hitTest(gx, gy, L, c);
          if (gg !== null) badGap.push([c.yaw, c.pitch, +phi.toFixed(2), R.id + "|" + Q.id, gg, Math.hypot(e1.x - e2.x, e1.y - e2.y).toFixed(0) + "px"]);
        }
        // inside the drawn band (±0.4·band) at every angle, also at zoom 2
        for (const fr of [-0.4, 0.4]) for (const zf of [1, 2]) {
          const cz = Object.assign({}, c, { f: c.f * zf }); delete cz._cy;
          const rr = R.id === "halo" ? R.r + 0.19 + fr * 0.38 : R.r + fr * R.band;
          const p = H.project(world(R, phi, rr), cz), got = H.hitTest(p.x, p.y, L, cz);
          if (got !== R.stem) badBand.push([c.yaw, c.pitch, +phi.toFixed(2), R.id, fr, zf, got]);
        }
        // in the ring's own plane, just outside its band: not this ring (planes seen clearly, pitch >= 0.45)
        if (c.pitch >= 0.45) for (const sgn of [-1, 1]) {
          const half = R.id === "halo" ? 0.19 : R.band / 2, rc = R.id === "halo" ? R.r + 0.19 : R.r;
          const p = H.project(world(R, phi, rc + sgn * (half + 0.1)), c), got = H.hitTest(p.x, p.y, L, c);
          if (got === R.stem) badOut.push([c.yaw, c.pitch, +phi.toFixed(2), R.id, sgn]);
        }
      });
    }
    const o = H.project({ x: 0, y: 0.42, z: 0 }, c);
    if (c.pitch > 1 && H.hitTest(o.x, o.y, L, c) !== null) badGap.push(["centre", c.yaw, c.pitch]);
    if (H.hitTest(5, 5, L, c) !== null) badGap.push(["corner", c.yaw, c.pitch]);
  }
  check("hitTest: points on each ring return its stem (4 cameras × 3 angles × 4 rings)", bad.length === 0, bad);
  check("hitTest: front gaps between rings, centre (top view) and corner return null", badGap.length === 0, badGap);
  check("hitTest: halo returns source", L[3].stem === "source");
  check("hitTest: anywhere inside the drawn band hits the ring (also zoom 2)", badBand.length === 0, badBand);
  check("hitTest: just outside a ring's band (in its plane) is not that ring", badOut.length === 0, badOut);
  // nearest wins: where two rings overlap on screen the one closer to the camera is returned
  const cTop = { yaw: 0, pitch: 0.48, dist: 6, f: 774, cx: 700, cy: 423 };
  const pf = H.project(world(L[0], Math.atan2(1, 0)), cTop);
  check("hitTest: front of the melody ring wins over rings behind it", H.hitTest(pf.x, pf.y, L, cTop) === "melody");
})();

// ---------------------------------------------------------------- full tick on a recording fake context
function newScene() { const s = scene.create(); const cv = makeCanvas(1400, 900); s.mount(cv.canvas); return { s, cv }; }
(function () {
  const { s, cv } = newScene();
  check("mount: HiDPI backing store 2×", cv.canvas.width === 2800 && cv.canvas.height === 1800, [cv.canvas.width, cv.canvas.height]);
  // idle state: no data
  cv.rec.reset(); s.tick(0);
  const idle1 = cv.rec.calls.filter(c => c[0] === "lineTo").slice(0, 5).map(c => c[1].join(","));
  check("idle: draws rings without data", (cv.rec.counts.stroke || 0) >= 8, cv.rec.counts);
  cv.rec.reset(); s.tick(2000);
  const idle2 = cv.rec.calls.filter(c => c[0] === "lineTo").slice(0, 5).map(c => c[1].join(","));
  check("idle: rings turn slowly (geometry changes over time)", JSON.stringify(idle1) !== JSON.stringify(idle2));

  const fd = fakeData({ arrangement: true });
  s.setData(fd);
  const spec = new Uint8Array(64); for (let i = 0; i < 64; i++) spec[i] = (i * 23) % 256;
  let maxCalls = 0, maxPaint = 0, t = 2000;
  for (let i = 0; i < 200; i++) {
    const fr = fd.render.frames[i * 3 % fd.render.frames.length];
    s.setFrame(fr, fr.t); s.setSpectrum(spec);
    cv.rec.reset(); t += 16.7; s.tick(t);
    maxCalls = Math.max(maxCalls, cv.rec.calls.length);
    maxPaint = Math.max(maxPaint, (cv.rec.counts.stroke || 0) + (cv.rec.counts.fill || 0) + (cv.rec.counts.fillRect || 0) + (cv.rec.counts.fillText || 0));
  }
  check("tick: makes draw calls with realistic data", maxCalls > 500, maxCalls);
  check("tick: every number passed to the context is finite", cv.rec.bad.length === 0, cv.rec.bad.slice(0, 5));
  check("tick: draw-call budget (≤ 16000 calls, ≤ 90 paint ops per frame)", maxCalls <= 16000 && maxPaint <= 90, [maxCalls, maxPaint]);
  check("tick: no failure reported", failLog.length === 0, failLog.slice(0, 1));
  console.log("     (max calls/frame " + maxCalls + ", paint ops " + maxPaint + ")");

  // timing (informational: node + fake context, not a browser)
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < 300; i++) { const fr = fd.render.frames[i]; s.setFrame(fr, fr.t); cv.rec.reset(); s.tick(t += 16.7); }
  const ms = Number(process.hrtime.bigint() - t0) / 1e6 / 300;
  console.log("     (scene maths + fake recording: " + ms.toFixed(2) + " ms/tick in node)");

  // leak: 600 ticks with frames, spectrum, pulses, mix changes
  const before = s._arraySizes();
  for (let i = 0; i < 600; i++) {
    const fr = fd.render.frames[i % fd.render.frames.length];
    s.setFrame(fr, fr.t); s.setSpectrum(spec);
    if (i % 7 === 0) s.pulse(["melody", "harmony", "bass", "chords", "source"][i % 5], 60 + (i % 12), 0.8);
    if (i % 50 === 0) s.setMix({ melody: { mute: i % 100 === 0 }, harmony: { solo: false } });
    cv.rec.reset(); s.tick(t += 16.7);
  }
  const after = s._arraySizes();
  check("leak: 600 ticks do not grow internal arrays", before === after, [before, after]);
  check("leak: still all finite after 600 ticks", cv.rec.bad.length === 0, cv.rec.bad.slice(0, 5));
})();

// ---------------------------------------------------------------- contract-only data (§3.5 Render: no arrangement, no loop)
(function () {
  const { s, cv } = newScene();
  const fd = fakeData();
  s.setData(fd);
  const L = s.layout();
  check("contract-only: cells and halo come from render frames", L[1].cells.length === 64 && L[3].halo.length === 128);
  check("contract-only: harmony ring has cells but no note arcs; bass shows derived roots", L[1].notes.length === 0 && L[2].derived === true);
  let maxCalls = 0, maxPaint = 0, t = 0;
  for (let i = 0; i < 200; i++) {
    const fr = fd.render.frames[(i * 5) % fd.render.frames.length];
    s.setFrame(fr, fr.t); cv.rec.reset(); s.tick(t += 16.7);
    maxCalls = Math.max(maxCalls, cv.rec.calls.length);
    maxPaint = Math.max(maxPaint, (cv.rec.counts.stroke || 0) + (cv.rec.counts.fill || 0) + (cv.rec.counts.fillRect || 0) + (cv.rec.counts.fillText || 0));
  }
  check("contract-only: finite and within budget", cv.rec.bad.length === 0 && maxCalls <= 16000 && maxPaint <= 90, [cv.rec.bad.slice(0, 3), maxCalls, maxPaint]);
  // a loop render of bars 4..7 without a loop field: offset found by matching its frames to the Harmony
  const full = fakeData(), spb = 0.5;
  const bt = []; for (let k = 0; k <= 16; k++) bt.push(k * spb);
  const frames = full.render.frames.slice(16 * spb * 20, 32 * spb * 20).map(f => Object.assign({}, f, { t: f.t - 16 * spb, beat: f.beat - 16 }));
  const loopR = Object.assign({}, full.render, { render_id: "loop", duration: 8, beat_times: bt, frames });
  const LL = H.ringLayout({ skeleton: full.skeleton, harmony: full.harmony, render: loopR });
  check("loop render: beat offset recovered from frames (16)", LL[0].beatOffset === 16 && LL[1].cells[0].k === 16, LL[0].beatOffset);
  const firstMel = LL[0].notes[0], want = full.skeleton.melody.find(n => n.b_on >= 16);
  check("loop render: first melody note is the loop's own", Math.abs(firstMel.a0 - 2 * Math.PI * (want.b_on - 16) * spb / 8) < 1e-9, [firstMel.a0, want.b_on]);
  // resize on a hidden canvas does not grow the backing store
  const w0 = cv.canvas.width; cv.canvas.clientWidth = 0; cv.canvas.clientHeight = 0; cv.canvas.getBoundingClientRect = () => ({ left: 0, top: 0, width: 0, height: 0 });
  s.resize(); s.resize(); s.resize();
  check("resize: hidden canvas keeps its size", cv.canvas.width === w0, [w0, cv.canvas.width]);
  // setData with hostile input keeps the old layout and never throws
  let thrown = false; const n0 = failLog.length;
  try { s.setData({ skeleton: { get melody() { throw new Error("bad"); } } }); } catch (e) { thrown = true; }
  check("setData: bad input does not throw and keeps the previous layout", !thrown && s.layout() === L && failLog.length === n0 + 1);
  failLog.length = n0;
})();

// ---------------------------------------------------------------- high tension: the tension ring thickens and turns red
// (replaces the old glowing "energy arcs", which only worked on a black background)
function haloStrokes(tension, ticks) {
  const { s, cv } = newScene();
  s.setData(fakeData());
  const fr0 = fakeData().render.frames[100];
  let t = 0;
  for (let i = 0; i < ticks; i++) {
    const fr = Object.assign({}, fr0, { t: fr0.t + i / 20, tension });
    s.setFrame(fr, fr.t); cv.rec.reset(); s.tick(t += 16.7);
  }
  const hot = s._state.colors.hot, grey = s._state.colors.ring[3];
  const red = cv.rec.strokes.filter(x => hot.indexOf(x.style) > 0);
  const greyW = cv.rec.strokes.filter(x => x.style === grey).map(x => x.width);
  const lt = cv.rec.calls.filter(c => c[0] === "lineTo").length;
  return { n: red.length, maxW: Math.max(0, ...red.map(x => x.width), ...greyW), lt, bad: cv.rec.bad.length, last: hot[hot.length - 1],
           styles: red.map(x => x.style) };
}
(function () {
  const hi = haloStrokes(0.95, 10), lo = haloStrokes(0.1, 10), mid = haloStrokes(0.6, 10);
  check("tension: 0.95 draws the tension ring shifted toward red", hi.n > 0, hi);
  check("tension: 0.1 draws nothing red", lo.n === 0, lo);
  check("tension: exactly 0.6 is not yet red", mid.n === 0, mid);
  check("tension: high tension makes the ring line thicker", hi.maxW > lo.maxW + 2, [hi.maxW, lo.maxW]);
  const reddish = x => { const v = x.match(/\d+/g).map(Number); return v[0] > v[1] + 60 && v[0] > v[2] + 60; };
  check("tension: the shift ends at #c8382a and what is drawn is clearly red", hi.last === "rgb(200,56,42)" && hi.styles.every(reddish), hi.styles.slice(0, 3));
  check("tension: no extra geometry (same path points)", hi.lt === lo.lt, [hi.lt, lo.lt]);
  check("tension: still finite", hi.bad === 0 && lo.bad === 0);
  // deterministic: same frame time → same drawing
  const a = newScene(), b = newScene();
  [a, b].forEach(x => { x.s.setData(fakeData()); x.s.setFrame(Object.assign({}, fakeData().render.frames[50], { tension: 0.95 }), 2.5); x.cv.rec.reset(); x.s.tick(1000); });
  check("tension: deterministic for the same frame", JSON.stringify(a.cv.rec.calls) === JSON.stringify(b.cv.rec.calls));
})();

// ---------------------------------------------------------------- light look: no black-background tricks, fixed part colours
(function () {
  const { s, cv } = newScene();
  // with an arrangement, so the harmony ring carries both harmony and chord-stem notes
  const d = fakeData(), ev = (midi) => { const o = []; for (let b = 0; b < 32; b++) o.push({ b_on: b, b_off: b + 0.9, midi: midi + (b % 3), vel: 0.8 }); return o; };
  d.arrangement = { stems: { melody: ev(72), harmony: ev(64), chords: ev(55), bass: ev(40) } };
  s.setData(d);
  s.setFrame(Object.assign({}, fakeData().render.frames[100], { tension: 0.9 }), 5);
  cv.rec.reset();
  for (let i = 0; i < 5; i++) s.tick(i * 16.7);
  const ops = cv.rec.calls.filter(c => c[0] === "set globalCompositeOperation").map(c => c[1][0]);
  check("light: never an additive blend", ops.every(o => o === "source-over"), ops);
  check("light: no glow (shadowBlur never set)", !cv.rec.calls.some(c => c[0] === "set shadowBlur"));
  check("light: no decorative gradients", !(cv.rec.counts.createRadialGradient || cv.rec.counts.createLinearGradient));
  const bg = cv.rec.calls.find(c => c[0] === "set fillStyle")[1][0];
  const lum = x => x.match(/\d+/g).map(Number).reduce((a, b) => a + b, 0) / 3;
  check("light: the background is near white", lum(bg) > 240, bg);
  const P = H.PALETTE;
  check("light: rings keep their part colours", JSON.stringify(s._state.colors.ring) === JSON.stringify([P.melody, P.harmony, P.bass, P.source]));
  const strokes = new Set(cv.rec.strokes.map(x => x.style));
  check("light: melody, harmony, chords and bass colours are all drawn", [P.melody, P.harmony, P.chords, P.bass].every(c => strokes.has(c)), [...strokes]);
  // every opaque text fill is ink, the secondary grey or a chord-function colour
  const okText = new Set([P.ink, P.muted].concat(H.FAMILIES.map(f => f.color)));
  let fill = null, alpha = 1, badText = [];
  cv.rec.calls.forEach(c => {
    if (c[0] === "set fillStyle") fill = c[1][0];
    if (c[0] === "set globalAlpha") alpha = c[1][0];
    if (c[0] === "fillText" && (!okText.has(fill) || alpha < 1)) badText.push([fill, alpha, c[1][0]]);
  });
  check("light: text is drawn opaque in ink / grey / chord colours", badText.length === 0, badText.slice(0, 3));
  // source scan: no hard-coded colours outside PALETTE / FAMILIES
  const src = require("fs").readFileSync(FILE, "utf8");
  const hexes = (src.match(/#[0-9a-fA-F]{6}\b/g) || []);
  const allowed = new Set(Object.values(P).concat(H.FAMILIES.map(f => f.color)).map(x => x.toLowerCase()));
  check("light: every hex colour in the file is in PALETTE or FAMILIES", hexes.every(x => allowed.has(x.toLowerCase())), hexes);
  check("light: no 'lighter', shadowBlur or rgba() in the source", !/["']lighter["']|shadowBlur|rgba\(/.test(src));
})();

// ---------------------------------------------------------------- mix: mute dashes, solo
(function () {
  const { s, cv } = newScene();
  s.setData(fakeData());
  s.setFrame(fakeData().render.frames[10], 0.5);
  cv.rec.reset(); s.tick(10);
  const dashes0 = cv.rec.calls.filter(c => c[0] === "setLineDash" && c[1][0].length > 0).length;
  s.setMix({ melody: { mute: true, solo: false, gain: 1 }, harmony: { mute: false }, chords: { mute: false } });
  cv.rec.reset(); s.tick(30);
  const dashes1 = cv.rec.calls.filter(c => c[0] === "setLineDash" && c[1][0].length > 0).length;
  check("mix: no dashes when nothing is muted", dashes0 === 0, dashes0);
  check("mix: muted ring uses setLineDash", dashes1 > 0, dashes1);
  const last = cv.rec.calls.filter(c => c[0] === "setLineDash").pop();
  check("mix: dash reset at the end of the frame", last && last[1][0].length === 0);
  // solo on bass: other rings dim (dashed), bass brighter
  s.setMix({ bass: { solo: true } });
  cv.rec.reset(); s.tick(50);
  const dashes2 = cv.rec.calls.filter(c => c[0] === "setLineDash" && c[1][0].length > 0).length;
  check("mix: solo dims the other rings", dashes2 >= 3, dashes2);
  check("mix: still finite", cv.rec.bad.length === 0, cv.rec.bad.slice(0, 3));
})();

// ---------------------------------------------------------------- style
(function () {
  const { s, cv } = newScene();
  s.setData(fakeData());
  s.setStyle({ warmth: 0, friction: 0 });
  const cool = s._state.colors.ring[1], tilt0 = s.layout()[0].tiltA;
  s.setStyle({ warmth: 1, friction: 1 });
  const warm = s._state.colors.ring[1], tilt1 = s.layout()[0].tiltA;
  check("style: part colours do not change with warmth", cool === warm && cool === H.PALETTE.harmony, [cool, warm]);
  s.setStyle({ warmth: 0 }); const bgCool = s._state.colors.bg;
  s.setStyle({ warmth: 1 }); const bgWarm = s._state.colors.bg;
  const rgb = x => x.match(/\d+/g).map(Number);
  check("style: warmth tints the background from cool white toward warm white", rgb(bgCool)[2] > rgb(bgCool)[0] && rgb(bgWarm)[0] > rgb(bgWarm)[2], [bgCool, bgWarm]);
  check("style: friction increases ring tilt", tilt1 > tilt0, [tilt0, tilt1]);
  s.setStyle({ warmth: NaN, friction: "x" });
  cv.rec.reset(); s.tick(100);
  check("style: bad input stays finite", cv.rec.bad.length === 0, cv.rec.bad.slice(0, 3));
})();

// ---------------------------------------------------------------- pointer interaction
(function () {
  const { s, cv } = newScene();
  s.setData(fakeData());
  for (let i = 0; i < 5; i++) s.tick(i * 16);
  const clicks = [];
  s.onRingClick((stem, o) => clicks.push([stem, o.solo, o.stems]));
  const cam0 = s.camera();
  cv.canvas.fire("pointerdown", { pointerId: 1, clientX: 700, clientY: 450, timeStamp: 1000 });
  cv.canvas.fire("pointermove", { pointerId: 1, clientX: 760, clientY: 470, timeStamp: 1020 });
  cv.canvas.fire("pointermove", { pointerId: 1, clientX: 820, clientY: 500, timeStamp: 1040 });
  cv.canvas.fire("pointerup", { pointerId: 1, clientX: 820, clientY: 500, timeStamp: 1060 });
  const cam1 = s.camera();
  check("pointer: drag changes the camera (yaw and pitch targets)", cam1.yawT !== cam0.yawT && cam1.pitchT > cam0.pitchT, [cam0, cam1]);
  check("pointer: drag does not click", clicks.length === 0, clicks);
  for (let i = 0; i < 80; i++) s.tick(100 + i * 16);
  check("pointer: camera eases toward the target", Math.abs(s.camera().yaw - cam1.yawT) < 0.01);
  // pitch limit
  cv.canvas.fire("pointerdown", { pointerId: 2, clientX: 100, clientY: 100, timeStamp: 2000 });
  cv.canvas.fire("pointermove", { pointerId: 2, clientX: 100, clientY: 5000, timeStamp: 2020 });
  cv.canvas.fire("pointerup", { pointerId: 2, clientX: 100, clientY: 5000, timeStamp: 2040 });
  check("pointer: pitch clamped", s.camera().pitchT <= 1.3 + 1e-9);
  // wheel zoom, clamped
  const z0 = s.camera().zoomT;
  // plain wheel: the page scrolls (no preventDefault, no zoom)
  let prevented = 0;
  cv.canvas.fire("wheel", { deltaY: -200, preventDefault() { prevented++; } });
  check("wheel without ctrl/meta: no zoom and no preventDefault (page scrolls)", s.camera().zoomT === z0 && prevented === 0, [s.camera().zoomT, prevented]);
  cv.canvas.fire("wheel", { deltaY: -200, metaKey: true, preventDefault() { prevented++; } });
  check("wheel: ⌘ + wheel zooms in and prevents the page scroll", s.camera().zoomT > z0 && prevented === 1, [s.camera().zoomT, prevented]);
  const z1 = s.camera().zoomT;
  cv.canvas.fire("wheel", { deltaY: 200, ctrlKey: true });
  check("wheel: trackpad pinch (ctrlKey) zooms out", s.camera().zoomT < z1);
  for (let i = 0; i < 50; i++) cv.canvas.fire("wheel", { deltaY: 500, ctrlKey: true });
  check("wheel: zoom clamped", s.camera().zoomT >= 0.6 - 1e-9);
  // pinch
  cv.canvas.fire("dblclick", {});
  cv.canvas.fire("pointerdown", { pointerId: 5, clientX: 600, clientY: 450, timeStamp: 3000 });
  cv.canvas.fire("pointerdown", { pointerId: 6, clientX: 800, clientY: 450, timeStamp: 3000 });
  cv.canvas.fire("pointermove", { pointerId: 6, clientX: 900, clientY: 450, timeStamp: 3020 });
  cv.canvas.fire("pointerup", { pointerId: 6, clientX: 900, clientY: 450, timeStamp: 3040 });
  cv.canvas.fire("pointerup", { pointerId: 5, clientX: 600, clientY: 450, timeStamp: 3050 });
  check("pinch: spreading fingers zooms in", Math.abs(s.camera().zoomT - 1.5) < 1e-6, s.camera().zoomT);
  check("pinch: no click", clicks.length === 0, clicks);
  cv.canvas.fire("dblclick", {});
  check("dblclick: resets camera", s.camera().yawT === 0 && s.camera().zoomT === 1);
  for (let i = 0; i < 120; i++) s.tick(5000 + i * 16);

  // clicks on rings at the live camera
  function screenOf(id, phi) {
    const R = s.layout().find(r => r.id === id), B = R.basis, c = Math.cos(phi), sn = Math.sin(phi);
    const p = { x: R.r * (c * B[0] + sn * B[3]), y: R.y + R.r * (c * B[1] + sn * B[4]), z: R.r * (c * B[2] + sn * B[5]) };
    const cam = s.camera();
    return H.project(p, { yaw: cam.yaw, pitch: cam.pitch, dist: cam.dist, f: cam.f, cx: cam.cx, cy: cam.cy });
  }
  function click(p, ms, alt) {
    cv.canvas.fire("pointerdown", { pointerId: 9, clientX: p.x, clientY: p.y, timeStamp: 10000, altKey: !!alt });
    cv.canvas.fire("pointerup", { pointerId: 9, clientX: p.x + 1, clientY: p.y, timeStamp: 10000 + ms, altKey: !!alt });
  }
  click(screenOf("melody", 0), 80); click(screenOf("harmony", Math.PI / 2), 80); click(screenOf("bass", Math.PI), 80);
  click(screenOf("halo", Math.PI / 2), 80);
  check("click: right stem per ring", JSON.stringify(clicks.map(c => c[0])) === '["melody","harmony","bass","source"]', clicks);
  check("click: short press is not solo", clicks.every(c => c[1] === false));
  check("click: harmony ring lists harmony + chords", JSON.stringify(clicks[1] && clicks[1][2]) === '["harmony","chords"]');
  check("click: halo lists source + air", JSON.stringify(clicks[3] && clicks[3][2]) === '["source","air"]');
  clicks.length = 0;
  click(screenOf("melody", 0), 600); click(screenOf("bass", 0), 50, true);
  check("click: long press and alt-click are solo", clicks.length === 2 && clicks[0][1] === true && clicks[1][1] === true && clicks[1][0] === "bass", clicks);
  clicks.length = 0;
  // with friction 1 the rings wobble: a click on the live-drawn position still hits
  s.setStyle({ friction: 1 });
  let liveOk = true;
  for (let i = 0; i < 40; i++) {
    s.tick(9000 + i * 97);
    for (const id of ["melody", "bass"]) {
      clicks.length = 0; click(screenOf(id, 0.3 + (i * 0.37) % 2.5), 60);   // front half (back half is behind inner rings)
      if (!(clicks.length === 1 && clicks[0][0] === id)) { liveOk = false; if (process.env.DBG) console.log("dbg", id, i, +(i * 0.4 % 6.283).toFixed(2), JSON.stringify(clicks)); }
    }
  }
  check("click: hits the live (wobbling) ring at friction 1", liveOk);
  s.setStyle({ friction: 0.3 }); s.tick(20000);
  clicks.length = 0;
  const pm = screenOf("melody", Math.PI / 2), ph = screenOf("harmony", Math.PI / 2);
  click({ x: (pm.x + ph.x) / 2, y: (pm.y + ph.y) / 2 }, 50); click({ x: 12, y: 12 }, 50);
  check("click: in the gap between melody and harmony, or in a corner, fires nothing", clicks.length === 0, clicks);

  // right-click / context menu: button 2 is ignored, and a pointerup that never arrives does not wedge the scene
  clicks.length = 0;
  const pmel = screenOf("melody", 0);
  cv.canvas.fire("pointerdown", { pointerId: 1, pointerType: "mouse", button: 2, clientX: pmel.x, clientY: pmel.y, timeStamp: 30000 });
  check("pointer: secondary button takes no pointer slot", s._state.ptr.n === 0 && s._state.ptr.ids[0] === -1, s._state.ptr);
  // a main-button press whose pointerup is lost (context menu opened by ctrl-click elsewhere, window switch...)
  cv.canvas.fire("pointerdown", { pointerId: 1, pointerType: "mouse", button: 0, clientX: pmel.x, clientY: pmel.y, timeStamp: 30100 });
  // ... the next press by the same mouse starts fresh instead of looking like a second finger (pinch)
  const zb = s.camera().zoomT;
  cv.canvas.fire("pointerdown", { pointerId: 1, pointerType: "mouse", button: 0, clientX: pmel.x, clientY: pmel.y, timeStamp: 31000 });
  check("pointer: stale mouse slot is reset, not a pinch", s._state.ptr.n === 1, s._state.ptr);
  cv.canvas.fire("pointerup", { pointerId: 1, pointerType: "mouse", button: 0, clientX: pmel.x + 1, clientY: pmel.y, timeStamp: 31080 });
  check("pointer: click after a lost pointerup still mutes the ring", clicks.length === 1 && clicks[0][0] === "melody" && s.camera().zoomT === zb, clicks);
  // lostpointercapture frees the slot (touch / pen keep their own ids)
  cv.canvas.fire("pointerdown", { pointerId: 7, pointerType: "touch", clientX: 10, clientY: 10, timeStamp: 32000 });
  check("pointer: touch takes a slot", s._state.ptr.n === 1);
  cv.canvas.fire("lostpointercapture", { pointerId: 7, pointerType: "touch", clientX: 10, clientY: 10, timeStamp: 32100 });
  check("pointer: lostpointercapture releases it", s._state.ptr.n === 0 && s._state.ptr.ids[0] === -1, s._state.ptr);
  check("pointer: ctrl-click (macOS context menu) is ignored", (function () {
    cv.canvas.fire("pointerdown", { pointerId: 1, pointerType: "mouse", button: 0, ctrlKey: true, clientX: 5, clientY: 5, timeStamp: 33000 });
    return s._state.ptr.n === 0;
  })());
})();

// ---------------------------------------------------------------- chord-function legend follows the page language
(function () {
  const { s, cv } = newScene();
  s.setData(fakeData());
  const texts = () => cv.rec.calls.filter(c => c[0] === "fillText").map(c => c[1][0]);
  cv.rec.reset(); s.tick(16);
  check("legend: Chinese by default", texts().includes("主功能") && !texts().includes("Tonic"), texts());
  s.setLang("en"); cv.rec.reset(); s.tick(32);
  check("legend: English after setLang('en')", texts().includes("Tonic") && texts().includes("Subdominant") && !texts().includes("主功能"), texts());
  check("ring labels stay bilingual", texts().includes("旋律 Melody"), texts());
})();

// ---------------------------------------------------------------- tick never throws; failure reported once
(function () {
  const s = scene.create();
  let throws = 0;
  const bad = { clientWidth: 800, clientHeight: 600, width: 0, height: 0, addEventListener() {}, getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 600 }),
                getContext: () => new Proxy({}, { get() { return () => { throw new Error("boom"); }; }, set() { return true; } }) };
  s.mount(bad);
  const n0 = failLog.length;
  try { for (let i = 0; i < 5; i++) s.tick(i * 16); } catch (e) { throws++; }
  check("tick: never throws", throws === 0);
  check("tick: failure reported once via DuetV1.api.fail", failLog.length - n0 === 1 && failLog[failLog.length - 1][1] === "scene.tick", failLog.length - n0);
  const u = scene.create(); let t2 = 0;
  try { u.tick(0); u.setFrame(null); u.setSpectrum(null); u.setMix(null); u.pulse("nope", 60, 1); u.setData(null); u.tick(16); } catch (e) { t2++; }
  check("unmounted / null inputs: no exception", t2 === 0);
})();

// ---------------------------------------------------------------- live pulse without data
(function () {
  const { s, cv } = newScene();
  s.tick(0);
  cv.rec.reset(); s.tick(16); const base = cv.rec.counts.stroke || 0;
  s.pulse("melody", 64, 1); s.pulse("bass", 40, 0.7);
  cv.rec.reset(); s.tick(32);
  check("pulse: live notes draw extra strokes", (cv.rec.counts.stroke || 0) >= base + 2, [base, cv.rec.counts.stroke]);
  for (let i = 0; i < 80; i++) s.tick(48 + i * 16);
  cv.rec.reset(); s.tick(2000);
  check("pulse: fades out", (cv.rec.counts.stroke || 0) === base, [base, cv.rec.counts.stroke]);
})();

console.log(passes + " passed, " + failures + " failed");
if (failures) { console.log("FAILED"); process.exit(1); }
console.log("OK");
