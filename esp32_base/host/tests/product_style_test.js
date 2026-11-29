/* Node tests for the look of /product: palette, contrast, sizes, nothing dark, no CDN.
 * Run: node host/tests/product_style_test.js   (prints OK, exit 0; non-zero on failure). No packages.
 * Reads web/product/p_style.css, the scripts (canvas fonts and colours) and product.html as text.
 * What it cannot see: how the browser actually lays things out, wraps them, or renders the fonts.
 */
"use strict";
var fs = require("fs");
var path = require("path");
var assert = require("assert");

var WEB = path.join(__dirname, "..", "duet_host", "web");
var core = require(path.join(WEB, "product", "p_core.js"));
var CSS = fs.readFileSync(path.join(WEB, "product", "p_style.css"), "utf8");
var HTML = fs.readFileSync(path.join(WEB, "product.html"), "utf8");
var JS = fs.readdirSync(path.join(WEB, "product")).filter(function (f) { return /\.js$/.test(f); })
  .map(function (f) { return { f: f, s: fs.readFileSync(path.join(WEB, "product", f), "utf8") }; });
var P = core.PALETTE;

var tests = [];
function test(name, fn) { tests.push({ name: name, fn: fn }); }

var CSS_NC = CSS.replace(/\/\*[\s\S]*?\*\//g, "");
function vars() {
  var out = {}, m, re = /--([a-z0-9-]+):\s*(#[0-9A-Fa-f]{6})/g;
  while ((m = re.exec(CSS_NC))) out[m[1]] = m[2].toUpperCase();
  return out;
}
function rules() {
  var out = [], m, re = /([^{}]+)\{([^{}]*)\}/g;
  while ((m = re.exec(CSS_NC))) {
    var decl = {};
    m[2].split(";").forEach(function (d) { var i = d.indexOf(":"); if (i > 0) decl[d.slice(0, i).trim()] = d.slice(i + 1).trim(); });
    out.push({ sel: m[1].trim(), decl: decl });
  }
  return out;
}
function resolve(v, V) {
  var m = /var\(--([a-z0-9-]+)\)/.exec(v || "");
  if (m) return V[m[1]] || null;
  m = /#[0-9A-Fa-f]{6}/.exec(v || "");
  return m ? m[0].toUpperCase() : null;
}
function lum(h) { return (core.contrast(h, "#000000") * 0.05) - 0.05; }

test("the palette in the CSS is the owner's warm paper, and matches the one in p_core.js", function () {
  var V = vars();
  assert.strictEqual(V.bg, "#F5F2EB"); assert.strictEqual(V.card, "#FAF8F3"); assert.strictEqual(V.border, "#E3DDD2");
  assert.strictEqual(V.text, "#23201C"); assert.strictEqual(V.text2, "#6E665C");
  ["voice", "backing", "trigger", "device"].forEach(function (k) { assert.strictEqual(V[k], P[k].toUpperCase(), k); });
  ["voice", "backing", "trigger", "device", "neutral"].forEach(function (k) { assert.strictEqual(V[k + "-tint"], P[k + "_tint"].toUpperCase(), k + " tint"); });
  assert.ok(/body\s*\{[^}]*background:\s*var\(--bg\)/.test(CSS_NC), "body has the paper background");
});

test("every text / background pair from the palette is at least 4.5:1", function () {
  var texts = ["text", "text2", "voice", "backing", "trigger", "device"];
  var pairs = [];
  texts.forEach(function (t) { ["bg", "card"].forEach(function (b) { pairs.push([t, b]); }); });
  // chosen buttons: category text on its own tint; neutral choices on the neutral tint
  [["voice", "voice_tint"], ["backing", "backing_tint"], ["trigger", "trigger_tint"], ["device", "device_tint"], ["text", "neutral_tint"],
   ["text", "voice_tint"], ["text", "backing_tint"], ["oled_px", "oled_bg"]].forEach(function (p) { pairs.push(p); });
  var report = pairs.map(function (p) { var c = core.contrast(P[p[0]], P[p[1]]); return { pair: p.join(" on "), c: c }; });
  var bad = report.filter(function (r) { return r.c < 4.5; });
  assert.deepStrictEqual(bad, [], JSON.stringify(report));
  // and every rule that sets both a colour and a background in the CSS
  var V = vars();
  rules().forEach(function (r) {
    var fg = resolve(r.decl.color, V), bg = resolve(r.decl.background || r.decl["background-color"], V);
    if (fg && bg) assert.ok(core.contrast(fg, bg) >= 4.5, r.sel + " " + fg + " on " + bg);
  });
});

test("text colours used anywhere are palette text colours", function () {
  var V = vars();
  var allowed = ["text", "text2", "voice", "backing", "trigger", "device", "card"].map(function (k) { return V[k]; });
  rules().forEach(function (r) {
    if (!r.decl.color) return;
    if (r.decl.color === "inherit" || r.decl.color === "currentColor") return;
    var c = resolve(r.decl.color, V);
    assert.ok(c && allowed.indexOf(c) >= 0, r.sel + " color " + r.decl.color);
  });
});

test("nothing dark except the OLED: every background is light paper or a light tint", function () {
  var V = vars();
  rules().forEach(function (r) {
    ["background", "background-color"].forEach(function (k) {
      if (!r.decl[k]) return;
      var c = resolve(r.decl[k], V);
      assert.ok(c, r.sel + " " + k + " uses a palette colour: " + r.decl[k]);
      if (/\.oled\b/.test(r.sel)) { assert.strictEqual(c, "#000000"); return; }
      assert.ok(lum(c) >= 0.6, r.sel + " background " + c + " is too dark (" + lum(c).toFixed(2) + ")");
    });
  });
  // canvas fills in the scripts use palette colours; only the OLED fill is dark
  JS.forEach(function (js) {
    var m, re = /fillStyle\s*=\s*([^;]+);/g;
    while ((m = re.exec(js.s))) {
      var v = m[1].trim();
      assert.ok(/^core\.PALETTE\.[a-z_]+$/.test(v), js.f + " fillStyle " + v);
      var key = v.split(".").pop();
      if (key !== "oled_bg" && key !== "oled_px" && key !== "text") assert.ok(lum(P[key]) >= 0.6, js.f + " fill " + key);
    }
  });
  // the LED preview is shown as a soft light, never a dark dot
  var dim = core.softLight([60, 30, 10]);
  var rgb = /rgb\((\d+),(\d+),(\d+)\)/.exec(dim).slice(1).map(Number);
  var hex = "#" + rgb.map(function (x) { return (x < 16 ? "0" : "") + x.toString(16); }).join("");
  assert.ok(lum(hex) >= 0.4, "soft light " + dim);
});

test("no font size under 13 px; body 16 px; sizes in px only", function () {
  var m, re = /font-size:\s*([^;]+);/g, n = 0;
  while ((m = re.exec(CSS_NC))) {
    n++;
    var px = /^(\d+(?:\.\d+)?)px$/.exec(m[1].trim());
    assert.ok(px, "font-size in px: " + m[1]);
    assert.ok(Number(px[1]) >= 13, "font-size " + m[1]);
  }
  assert.ok(n > 20);
  assert.ok(/body\s*\{[^}]*font-size:\s*16px/.test(CSS_NC));
  var fonts = /\bfont:\s*([^;]+);/g;
  while ((m = fonts.exec(CSS_NC))) assert.strictEqual(m[1].trim(), "inherit", "font shorthand " + m[1]);
  JS.forEach(function (js) {
    var f, r2 = /\.font\s*=\s*"([^"]*)"/g;
    while ((f = r2.exec(js.s))) {
      var sz = /(\d+)px/.exec(f[1]);
      assert.ok(sz && Number(sz[1]) >= 13, js.f + " canvas font " + f[1]);
    }
  });
  assert.ok(!/style="/.test(HTML), "no inline styles in the HTML");
});

test("no glow, gradients or shadows; opacity only on the LED's breathing", function () {
  assert.ok(!/gradient\(/.test(CSS_NC));
  assert.ok(!/box-shadow|text-shadow|drop-shadow|filter:/.test(CSS_NC));
  var m, re = /([^{}]+)\{([^{}]*opacity[^{}]*)\}/g;
  while ((m = re.exec(CSS_NC))) assert.ok(/^\s*(0%, 100%|50%)\s*$/.test(m[1]), "opacity outside the LED keyframes: " + m[1]);
  JS.forEach(function (js) { assert.ok(!/globalAlpha|shadowBlur|createLinearGradient|createRadialGradient/.test(js.s), js.f); });
});

test("no CDN and no build step: every script and style is served from /product/static", function () {
  var m, re = /(?:src|href)="([^"]+)"/g, n = 0;
  while ((m = re.exec(HTML))) { n++; assert.ok(/^\/product\/static\/[a-z_]+\.(js|css)$/.test(m[1]), m[1]); }
  assert.strictEqual(n, 6);
  assert.ok(!/@import|url\(/.test(CSS_NC));
});

test("layout: a minimum width for 1100 px screens, a maximum for 1920, cards that wrap text", function () {
  assert.ok(/\.page\s*\{[^}]*max-width:\s*1840px/.test(CSS_NC));
  assert.ok(/\.page\s*\{[^}]*min-width:\s*1060px/.test(CSS_NC));
  assert.ok(/\.cards\s*\{[^}]*minmax\(0, 1fr\)/.test(CSS_NC));
  assert.ok(/\.card \.lead\s*\{[^}]*overflow-wrap:\s*anywhere/.test(CSS_NC));
  assert.ok(/\.seg button\s*\{[^}]*overflow-wrap:\s*anywhere/.test(CSS_NC));
});

(function run() {
  var failed = 0;
  tests.forEach(function (tc) {
    try { tc.fn(); console.log("  ok  " + tc.name); } catch (e) { failed++; console.log("  FAIL " + tc.name + "\n       " + (e && e.stack || e)); }
  });
  if (failed) { console.log(failed + " FAILED"); process.exit(1); }
  console.log("OK (" + tests.length + " tests)");
})();
