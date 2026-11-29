/* Node tests for the words of /verify: web/verify/v_text.js against web/verify.html and v_ui.js.
 * Run: node host/tests/verify_text_test.js   (prints OK, exit 0; non-zero on failure). No packages.
 * Checks: every string in both languages with the same placeholders; every key the page uses exists; no emoji;
 * the module names are the owner's own; English has no Chinese characters; no slogans' exclamation marks.
 */
"use strict";
var fs = require("fs");
var path = require("path");
var assert = require("assert");
var H = require("./verify_dom_test.js");
var text = require(path.join(H.WEB, "verify", "v_text.js"));
var UI = fs.readFileSync(path.join(H.WEB, "verify", "v_ui.js"), "utf8");
var D = text.DICT;

var EMOJI = /[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}\u{FE0F}\u{1F1E6}-\u{1F1FF}]/u;
var CJK = /[　-〿㐀-鿿＀-￯「」]/;
var fails = [];
function check(name, ok, detail) { if (!ok) fails.push(name + (detail !== undefined ? "  -- " + JSON.stringify(detail).slice(0, 400) : "")); }

// every entry: both languages, not empty, same placeholders, no emoji
var keys = Object.keys(D);
keys.forEach(function (k) {
  var e = D[k];
  check(k + ": zh and en present", e && typeof e.zh === "string" && typeof e.en === "string" && e.zh.length > 0 && e.en.length > 0, e);
  if (!e || typeof e.zh !== "string" || typeof e.en !== "string") return;
  var ph = function (s) { return (s.match(/\{[a-z0-9_]+\}/g) || []).sort().join(","); };
  check(k + ": same placeholders", ph(e.zh) === ph(e.en), [e.zh, e.en]);
  check(k + ": no emoji", !EMOJI.test(e.zh) && !EMOJI.test(e.en), e);
  check(k + ": English has no Chinese", !CJK.test(e.en) || k === "lang_zh", e.en);
  check(k + ": no exclamation marks", !/[!！]/.test(e.zh + e.en), e);
});

// every data-t / data-tph in the page exists
var used = {};
(H.HTML.match(/data-t(?:ph)?="([a-z0-9_]+)"/g) || []).forEach(function (m) { used[m.replace(/^data-t(?:ph)?="|"$/g, "")] = "html"; });
// every t("key") / t('key') literal in the script exists
(UI.match(/\bt\("([a-z0-9_]+)"/g) || []).forEach(function (m) { var k = m.slice(3, -1); if (!/_$/.test(k)) used[k] = "js"; });
used.fl_m2_sf_major = "radio label";
// keys built in the script: cap_<c>, g_<gesture>, rgb_<mode>, cause_<c>, fl_<card>_<check>
["btn", "oled", "rgb", "spk"].forEach(function (c) { used["cap_" + c] = "built"; });
["single", "double", "triple", "long", "many"].forEach(function (g) { used["g_" + g] = "built"; });
["steady", "breathe", "off"].forEach(function (m) { used["rgb_" + m] = "built"; });
["board", "page", "server"].forEach(function (c) { used["cause_" + c] = "built"; });
["dataset", "cc", "user", "builtin"].forEach(function (o) { used["origin_" + o] = "built"; });
(H.HTML.match(/id="fl-([a-z0-9]+)-([a-z0-9_]+)" data-card="[a-z0-9]+" data-check="([a-z0-9_]+)"/g) || []).forEach(function (m) {
  var x = /data-card="([a-z0-9]+)" data-check="([a-z0-9_]+)"/.exec(m);
  used["fl_" + x[1] + "_" + x[2]] = "check label";
});
var missing = Object.keys(used).filter(function (k) { return !D[k]; });
check("every key the page uses is in the dictionary (" + Object.keys(used).length + " keys)", missing.length === 0, missing);
var unused = keys.filter(function (k) { return !used[k] && ["dash", "lang_group", "doc_title"].indexOf(k) < 0 && UI.indexOf("\"" + k + "\"") < 0; });
check("no dead strings", unused.length === 0, unused);

// the owner's module names, exactly
check("module 1 name", D.m1_t.zh === "模块 1 录入与认音", D.m1_t.zh);
check("module 2 name", D.m2_t.zh === "模块 2 自动配和弦与伴奏", D.m2_t.zh);
check("module 3 name", D.m3_t.zh === "模块 3 声线与翻唱调", D.m3_t.zh);
check("cat name", D.cat_t.zh === "长按「猫」", D.cat_t.zh);
// the sentences the contract asks for
check("volume sentence", D.vol_zero.zh === "板子喇叭现在是静音，往右拖才会出声。", D.vol_zero.zh);
check("server down sentence names 连不上面板服务", D.srv_down.zh.indexOf("连不上面板服务") === 0, D.srv_down.zh);
check("saved / not saved words", D.fl_saved.zh === "已保存" && D.fl_failed.zh.indexOf("没存上") === 0);
check("copy button words", D.copy_btn.zh === "复制当前瑕疵清单", D.copy_btn.zh);
check("the simulator is called the simulator", D.conn_line_sim.zh.indexOf("模拟器") >= 0 && D.conn_line_sim.zh.indexOf("不是真板子") >= 0 && /simulator/i.test(D.conn_line_sim.en));
check("a page click is a page click", D.page_sim.zh === "页面模拟" && D.page_sim_note.zh.indexOf("不是真的按了板子") >= 0);
check("engine not available in plain words", D.engine_na.zh.indexOf("还没装好") >= 0 && /not available yet/.test(D.engine_na.en));
check("module 3 says it does nothing for the recorded melody", D.m3_na_recorded.zh.indexOf("不起作用") >= 0 && /does nothing/.test(D.m3_na_recorded.en));
// terms: first use as 中文(English)
["simulator", "host beat", "synth", "harmony", "transpose", "semitone", "HMM", "backing", "voice", "voice conversion", "cover key", "OLED", "buffer", "underrun", "stream", "timebase", "major", "audio engine"].forEach(function (term) {
  var first = null;
  keys.forEach(function (k) { if (first === null && D[k].zh.indexOf("(" + term) >= 0) first = k; });
  check("term " + term + " appears as 中文(" + term + ")", first !== null, term);
});
// every visible string is in the dictionary: no Chinese in the script outside comments
var UI_NC = UI.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
check("v_ui.js has no Chinese outside comments (all words in v_text.js)", !CJK.test(UI_NC), (UI_NC.match(/.*[\u3000-\u9FFF\uFF00-\uFFEF].*/g) || []).slice(0, 5));
// a real DOM's children / querySelectorAll are not Arrays: no array methods on them directly
check("no array methods straight on .children or querySelectorAll(...)", !/\.children\.(forEach|map|filter|some|every|indexOf)\(|querySelectorAll\([^)]*\)\.(forEach|map|filter|some|every)\(/.test(UI_NC));
// no emoji in the page itself
check("no emoji in verify.html", !EMOJI.test(H.HTML));
check("no emoji in v_ui.js", !EMOJI.test(UI));
// language from the query
check("lang from ?lang=en", text.langFromSearch("?lang=en") === "en" && text.langFromSearch("") === "zh" && text.langFromSearch("?lang=xx") === "zh");
check("t fills placeholders", text.t("m1_tr_v", { v: "+3" }, "zh") === "+3 半音" && text.t("m1_tr_v", { v: "+3" }, "en") === "+3 semitones");

if (fails.length) { console.log(fails.map(function (f) { return "FAIL " + f; }).join("\n")); process.exit(1); }
console.log("verify_text_test: OK (" + keys.length + " strings, " + Object.keys(used).length + " used)");
