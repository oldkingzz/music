/* Node tests for web/product/p_text.js: the one dictionary.
 * Run: node host/tests/product_text_test.js   (prints OK, exit 0; non-zero on failure). No packages.
 * Every key has both languages with the same placeholders; every key the page uses exists; no emoji anywhere.
 */
"use strict";
var fs = require("fs");
var path = require("path");
var assert = require("assert");

var WEB = path.join(__dirname, "..", "duet_host", "web");
var text = require(path.join(WEB, "product", "p_text.js"));
var HTML = fs.readFileSync(path.join(WEB, "product.html"), "utf8");
var UI = fs.readFileSync(path.join(WEB, "product", "p_ui.js"), "utf8");
var JS_FILES = fs.readdirSync(path.join(WEB, "product")).filter(function (f) { return /\.(js|css)$/.test(f); });

var tests = [];
function test(name, fn) { tests.push({ name: name, fn: fn }); }

function placeholders(s) { return (s.match(/\{[a-z0-9_]+\}/g) || []).sort().join(","); }

test("every key has non-empty Chinese and English with the same placeholders", function () {
  Object.keys(text.DICT).forEach(function (k) {
    var e = text.DICT[k];
    assert.ok(e && typeof e.zh === "string" && e.zh.length, k + " zh");
    assert.ok(typeof e.en === "string" && e.en.length, k + " en");
    assert.strictEqual(placeholders(e.zh), placeholders(e.en), k + " placeholders");
    assert.deepStrictEqual(Object.keys(e).sort(), ["en", "zh"], k + " only two languages");
  });
});

test("every key the page uses exists (HTML data-t, t(), why slots, dynamic families)", function () {
  var used = {};
  var m, re = /data-t="([a-z0-9_]+)"/g;
  while ((m = re.exec(HTML))) used[m[1]] = "html";
  var pats = [/\bt\("([a-z0-9_]+)"/g, /setWhy\("[a-z0-9]+", "([a-z0-9_]+)"/g, /key: "([a-z0-9_]+)"/g,
              /extra = "([a-z0-9_]+)"/g, /whyKey = [^;]*"([a-z0-9_]+)"[^;]*"([a-z0-9_]+)"/g, /: "(src_[a-z]+)"/g,
              /whyText\([^,]+, "([a-z0-9_]+)"\)/g];
  pats.forEach(function (p) {
    while ((m = p.exec(UI))) { for (var i = 1; i < m.length; i++) if (m[i]) used[m[i]] = "ui"; }
  });
  // ternaries inside t(...) and setWhy(...): every "c?_..." style literal in a t() / setWhy argument
  var lit = /"((?:c[1-4]|voice|backing|tb|switch|now|src|dev|rgb|insp|st|where|role|mixer|tension|api|srcs|wd|band|chord|missed|weather|dark|ctx|info|no|bar|kind|lang|unaligned|ramp|gesture|play|pause|loading|licence|why|manual|demo|synth|song|doc|plugins|mute|solo|c4|c3|c2|c1)_[a-z0-9_]+)"/g;
  while ((m = lit.exec(UI))) used[m[1]] = "ui-literal";
  ["wd_0", "wd_1", "wd_2", "wd_3", "wd_4", "wd_5", "wd_6",
   "band_morning", "band_day", "band_dusk", "band_night", "band_late",
   "st_live", "st_precomputed", "st_simulated", "st_not_connected",
   "where_mac", "where_colab", "where_browser", "where_board",
   "role_vocal", "role_acc", "role_layer", "role_stem", "rgb_steady", "rgb_breathe", "rgb_off"].forEach(function (k) { used[k] = "family"; });
  var NOT_KEYS = { "label_": 1 };
  // a bare family prefix ("wd_" + day) is covered by the family list above
  var missing = Object.keys(used).filter(function (k) { return !text.DICT[k] && !NOT_KEYS[k] && !/_$/.test(k); });
  assert.deepStrictEqual(missing, []);
  assert.ok(Object.keys(used).length > 120, "the scan found the keys (" + Object.keys(used).length + ")");
});

test("t() fills placeholders and picks the language; ?lang=en switches", function () {
  assert.strictEqual(text.t("c2_count", { n: 3, k: 12 }, "zh"), "今天 3 / 12");
  assert.strictEqual(text.t("c2_count", { n: 3, k: 12 }, "en"), "Today 3 / 12");
  assert.strictEqual(text.langFromSearch("?lang=en"), "en");
  assert.strictEqual(text.langFromSearch("?x=1&lang=en"), "en");
  assert.strictEqual(text.langFromSearch(""), "zh");
  assert.strictEqual(text.langFromSearch("?lang=fr"), "zh");
});

test("no emoji in the dictionary, the HTML, the scripts or the styles", function () {
  var emoji = /[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}\u{FE0F}]/u;
  Object.keys(text.DICT).forEach(function (k) {
    assert.ok(!emoji.test(text.DICT[k].zh) && !emoji.test(text.DICT[k].en), k);
  });
  assert.ok(!emoji.test(HTML), "html");
  JS_FILES.forEach(function (f) { assert.ok(!emoji.test(fs.readFileSync(path.join(WEB, "product", f), "utf8")), f); });
});

test("no visible Chinese or English text is hard-coded in the HTML body (all through the dictionary)", function () {
  var body = HTML.slice(HTML.indexOf("<body"), HTML.indexOf("<script"));
  var stripped = body.replace(/<[^>]+>/g, " ").replace(/[\s·]+/g, " ").trim();
  // only the placeholder brand in the title element may stand there before the script fills it
  assert.strictEqual(stripped, "Duet");
});

test("no promises the product cannot keep: the key honest lines are present", function () {
  assert.ok(text.DICT.dev_caption.zh.indexOf("还没接到") >= 0);
  assert.ok(text.DICT.synth_standin.zh.indexOf("替身") >= 0);
  assert.ok(text.DICT.voice_note_vc.zh.indexOf("之前在 Colab 上") >= 0);
  assert.ok(text.DICT.c4_no_echo.zh.indexOf("另一天") >= 0);   // R: "memory starts today" stops being true tomorrow
  assert.ok(text.DICT.c1_now.zh.indexOf("手动") >= 0);
  assert.ok(text.DICT.c3_demo.en.toLowerCase().indexOf("demo") >= 0);
});

(function run() {
  var failed = 0;
  tests.forEach(function (tc) {
    try { tc.fn(); console.log("  ok  " + tc.name); } catch (e) { failed++; console.log("  FAIL " + tc.name + "\n       " + (e && e.stack || e)); }
  });
  if (failed) { console.log(failed + " FAILED"); process.exit(1); }
  console.log("OK (" + tests.length + " tests)");
})();
