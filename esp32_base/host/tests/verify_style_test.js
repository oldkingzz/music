/* Node tests for the look of /verify: the owner's warm paper, contrast, sizes, nothing dark, no CDN.
 * Run: node host/tests/verify_style_test.js   (prints OK, exit 0; non-zero on failure). No packages.
 * Reads every stylesheet and script verify.html links (its own and the two read-only /product files it loads),
 * as text. What it cannot see: how the browser lays out, wraps or renders the fonts.
 */
"use strict";
var fs = require("fs");
var path = require("path");
var assert = require("assert");
var H = require("./verify_dom_test.js");
var pcore = require(path.join(H.WEB, "product", "p_core.js"));

var HTML = H.HTML;
var links = (HTML.match(/<link[^>]+href="([^"]+)"/g) || []).map(function (m) { return /href="([^"]+)"/.exec(m)[1]; });
var scripts = (HTML.match(/<script[^>]+src="([^"]+)"/g) || []).map(function (m) { return /src="([^"]+)"/.exec(m)[1]; });
function local(u) {
  var m = /^\/verify\/static\/([A-Za-z0-9_.-]+)$/.exec(u);
  if (m) return path.join(H.WEB, "verify", m[1]);
  m = /^\/product\/static\/([A-Za-z0-9_.-]+)$/.exec(u);
  if (m) return path.join(H.WEB, "product", m[1]);
  return null;
}
var fails = [];
function check(name, ok, detail) { if (!ok) fails.push(name + (detail !== undefined ? "  -- " + JSON.stringify(detail).slice(0, 600) : "")); }

check("every stylesheet and script is local (no CDN, no build step)", links.concat(scripts).every(function (u) { return local(u) && fs.existsSync(local(u)); }), links.concat(scripts));
check("the page loads /product's engine read-only from /product/static", scripts.indexOf("/product/static/p_core.js") >= 0 && scripts.indexOf("/product/static/p_audio.js") >= 0);
check("no inline <script> and no on* attributes", !/<script>(?!\s*<\/script>)/.test(HTML) && !/\son[a-z]+="/i.test(HTML));
check("no inline style attributes in the page", !/\sstyle="/i.test(HTML));
check("no external URL in the page", !/https?:\/\//.test(HTML));

var CSS = links.map(function (u) { return fs.readFileSync(local(u), "utf8"); }).join("\n");
var NC = CSS.replace(/\/\*[\s\S]*?\*\//g, "");
function vars() { var out = {}, m, re = /--([a-z0-9-]+):\s*(#[0-9A-Fa-f]{6})/g; while ((m = re.exec(NC))) out[m[1]] = m[2].toUpperCase(); return out; }
function rules() {
  var out = [], m, re = /([^{}]+)\{([^{}]*)\}/g;
  while ((m = re.exec(NC.replace(/@media[^{]*\{([^{}]*\{[^{}]*\})*\s*\}/g, function (x) { return x.replace(/^@media[^{]*\{/, "").replace(/\}\s*$/, ""); })))) {
    var decl = {};
    m[2].split(";").forEach(function (d) { var i = d.indexOf(":"); if (i > 0) decl[d.slice(0, i).trim()] = d.slice(i + 1).trim(); });
    out.push({ sel: m[1].trim(), decl: decl });
  }
  return out;
}
var V = vars(), R = rules();
function resolve(v) {
  var m = /var\(--([a-z0-9-]+)\)/.exec(v || "");
  if (m) return V[m[1]] || null;
  m = /#[0-9A-Fa-f]{6}/.exec(v || "");
  return m ? m[0].toUpperCase() : null;
}
function lum(h) { return (pcore.contrast(h, "#000000") * 0.05) - 0.05; }

// palette: the owner's own, the same values as /product
var P = pcore.PALETTE;
check("paper palette", V.bg === "#F5F2EB" && V.card === "#FAF8F3" && V.border === "#E3DDD2" && V.text === "#23201C" && V.text2 === "#6E665C", V);
["voice", "backing", "trigger", "device"].forEach(function (k) { check(k + " equals /product", V[k] === P[k].toUpperCase(), [V[k], P[k]]); });
check("body has the paper background and 16 px", /body\s*\{[^}]*background:\s*var\(--bg\)[^}]*font-size:\s*16px/.test(NC));

// contrast: every text colour on every background it is used on
var TEXTS = ["text", "text2", "voice", "backing", "trigger", "device"];
var BGS = ["bg", "card"];             // text2 never sits on a tint (4.46:1 on neutral-tint: not allowed)
var pairs = [];
TEXTS.forEach(function (t) { BGS.forEach(function (b) { pairs.push([t, b]); }); });
[["voice", "voice-tint"], ["backing", "backing-tint"], ["trigger", "trigger-tint"], ["device", "device-tint"], ["text", "voice-tint"],
 ["text", "backing-tint"], ["text", "device-tint"], ["text", "neutral-tint"], ["text", "trigger-tint"], ["oled-px", "oled-bg"]].forEach(function (p) { pairs.push(p); });
var report = pairs.map(function (p) { return { pair: p.join(" on "), c: Math.round(pcore.contrast(V[p[0]], V[p[1]]) * 100) / 100 }; });
check("every text / background pair is at least 4.5:1", report.every(function (r) { return r.c >= 4.5; }), report.filter(function (r) { return r.c < 4.5; }));
// and every rule that sets both a colour and a background, and the canvas text in the scripts
R.forEach(function (r) {
  var fg = resolve(r.decl.color), bg = resolve(r.decl.background || r.decl["background-color"]);
  if (fg && bg) check(r.sel + " contrast", pcore.contrast(fg, bg) >= 4.5, [fg, bg]);
});
// every text colour used is a palette text colour (colour = category, nothing else)
var allowedText = TEXTS.map(function (k) { return V[k]; });
R.forEach(function (r) {
  var c = r.decl.color;
  if (!c || c === "inherit" || c === "currentColor") return;
  check(r.sel + " text colour from the palette", allowedText.indexOf(resolve(c)) >= 0, c);
});

// nothing dark except the OLED preview
R.forEach(function (r) {
  var b = resolve(r.decl.background || r.decl["background-color"]);
  if (!b) return;
  var dark = lum(b) < 0.5;
  check(r.sel + " background is not dark (only .oled may be)", !dark || r.sel === ".oled", [r.sel, b]);
});
check("no shadows, glows or gradients", !/box-shadow|text-shadow|gradient\(|filter:\s*drop-shadow/.test(NC));
check("no colour literals outside :root", (NC.replace(/:root\s*\{[^}]*\}/, "").match(/#[0-9A-Fa-f]{3,6}\b/g) || []).length === 0,
  NC.replace(/:root\s*\{[^}]*\}/, "").match(/#[0-9A-Fa-f]{3,6}\b/g));

// sizes: nothing under 13 px, in the CSS and in canvas fonts
var sizes = (NC.match(/font-size:\s*([0-9.]+)px/g) || []).map(function (m) { return Number(/([0-9.]+)px/.exec(m)[1]); });
check("CSS font sizes all at least 13 px", sizes.length > 10 && sizes.every(function (x) { return x >= 13; }), sizes);
check("no font sizes in em / rem / % / small keywords", !/font-size:\s*[0-9.]+(em|rem|%)|font-size:\s*(x-small|small|smaller)/.test(NC));
check("font shorthand never under 13 px", !/font:\s*[^;]*\b([0-9]|1[0-2])px/.test(NC));
var UI = fs.readFileSync(path.join(H.WEB, "verify", "v_ui.js"), "utf8");
var canvasFonts = (UI.match(/\.font\s*=\s*"([^"]+)"/g) || []).map(function (m) { return Number(/([0-9.]+)px/.exec(m)[1]); });
check("canvas fonts at least 13 px (CSS px of the 384 px preview)", canvasFonts.length > 0 && canvasFonts.every(function (x) { return x >= 13; }), canvasFonts);
// the only dark fill in the scripts is the OLED preview, drawn on the canvas with id oled
var fills = (UI.match(/fillStyle\s*=\s*"(#[0-9A-Fa-f]{6})"/g) || []).map(function (m) { return /#[0-9A-Fa-f]{6}/.exec(m)[0].toUpperCase(); });
check("canvas colours are the OLED's two", fills.every(function (c) { return c === "#000000" || c === "#F2EEE6"; }), fills);
check("the OLED is drawn for high-DPI screens", /setTransform\(dpr/.test(UI) && /devicePixelRatio/.test(UI));
check("usable down to 1100 px: the page has a min width at most 1100 px", (function () {
  var m = /\.page\s*\{[^}]*min-width:\s*(\d+)px/.exec(NC); return m && Number(m[1]) <= 1100;
})());
check("dense cards wrap long words", /\.card\s*\{[^}]*min-width:\s*0/.test(NC) && /overflow-wrap:\s*anywhere/.test(NC));

if (fails.length) { console.log(fails.map(function (f) { return "FAIL " + f; }).join("\n")); process.exit(1); }
console.log("verify_style_test: OK (" + pairs.length + " colour pairs, " + sizes.length + " font sizes, " + R.length + " rules)");
