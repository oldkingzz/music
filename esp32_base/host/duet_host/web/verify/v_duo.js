// 0.7.1: a small fixed bar for the two-take live flow (verify_duo.py): what step it is at, and Reset.
// It reads /api/verify/state once a second by itself and touches nothing else on the page.
(function () {
  "use strict";
  var bar = document.createElement("div");
  bar.id = "duo-bar";
  bar.style.cssText = "position:fixed;left:16px;right:16px;bottom:12px;z-index:50;background:#FAF8F3;border:1px solid #E3DDD2;" +
    "border-radius:10px;padding:10px 14px;color:#23201C;font:15px/1.4 system-ui,sans-serif;display:flex;gap:12px;" +
    "align-items:center;box-shadow:0 2px 10px rgba(35,32,28,.12)";
  var dot = document.createElement("span");
  dot.style.cssText = "width:12px;height:12px;border-radius:50%;background:#B9B0A3;flex:none";
  var text = document.createElement("span");
  text.style.cssText = "flex:1;min-width:0";
  function btn(label, op) {
    var b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.style.cssText = "font:inherit;padding:6px 12px;border:1px solid #E3DDD2;border-radius:8px;background:#F5F2EB;color:#23201C;cursor:pointer;flex:none";
    b.addEventListener("click", function () {
      fetch("/api/verify/duo", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ op: op }) })
        .then(poll, poll);
    });
    return b;
  }
  bar.style.flexWrap = "wrap";
  bar.appendChild(dot); bar.appendChild(text);
  bar.appendChild(btn("长按（模拟）", "long"));
  bar.appendChild(btn("Reset 重来", "reset"));
  // direct choice: one chip per voice and per backing of the song that is playing; a click sets it at once
  var pick = document.createElement("div");
  pick.style.cssText = "flex-basis:100%;display:flex;flex-wrap:wrap;gap:6px 8px;align-items:center";
  bar.appendChild(pick);
  var pickKey = "";
  function intent(body) {
    fetch("/api/verify/intent", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
      .then(poll, poll);
  }
  function chip(label, on, fn) {
    var c = document.createElement("button");
    c.type = "button";
    c.textContent = label;
    c.setAttribute("aria-pressed", on ? "true" : "false");
    c.style.cssText = "font:inherit;padding:5px 11px;border-radius:999px;cursor:pointer;border:1px solid " + (on ? "#23201C" : "#E3DDD2") +
      ";background:" + (on ? "#23201C" : "#F5F2EB") + ";color:" + (on ? "#FAF8F3" : "#23201C");
    c.addEventListener("click", fn);
    return c;
  }
  function label(t) { var l = document.createElement("span"); l.textContent = t; l.style.cssText = "color:#6E665C;margin-right:2px"; return l; }
  function showPick(st) {
    var m2 = (st.steps && st.steps.m2) || [], m3 = (st.steps && st.steps.m3) || [], r = st.recipe || {};
    var key = JSON.stringify([st.source, r, st.playing, m2.length, m3.length, st.module, st.m1 && [st.m1.mode, st.m1.tonic, st.m1.live]]);
    if (key === pickKey) return;
    pickKey = key;
    pick.textContent = "";
    pick.appendChild(label("模式"));
    [[1, "1 哼一段配和声"], [2, "2 换伴奏"], [3, "3 换嗓子"], ["cat", "猫"]].forEach(function (x) {
      pick.appendChild(chip(x[1], st.module === x[0], function () {
        fetch("/api/verify/module", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ module: x[0] }) }).then(poll, poll);
      }));
    });

    if (st.module === 1 && st.m1) {
      var post1 = function (body) { fetch("/api/verify/m1", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then(poll, poll); };
      pick.appendChild(label("　按 1 下 ="));
      pick.appendChild(chip("实时和声 → 唱完云端重做（演示用）", st.m1.mode === "livecloud", function () { post1({ mode: "livecloud" }); }));
      pick.appendChild(chip("只实时", st.m1.mode === "realtime", function () { post1({ mode: "realtime" }); }));
      pick.appendChild(chip("录一段再放", st.m1.mode === "take", function () { post1({ mode: "take" }); }));
      pick.appendChild(chip("录完送云端配和声（非实时，效果好）", st.m1.mode === "cloud", function () { post1({ mode: "cloud" }); }));
      var sel = document.createElement("select");
      sel.style.cssText = "font:inherit;padding:4px 6px;border:1px solid #E3DDD2;border-radius:8px;background:#F5F2EB;color:#23201C";
      ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"].forEach(function (n, i) {
        var o = document.createElement("option"); o.value = String(i); o.textContent = n + " 大调"; if (i === st.m1.tonic) o.selected = true; sel.appendChild(o);
      });
      sel.addEventListener("change", function () { post1({ tonic: parseInt(sel.value, 10) }); });
      pick.appendChild(sel);
      if (st.m1.live) pick.appendChild(label("　● 正在实时和声"));
    }
    pick.appendChild(label("　"));
    pick.appendChild(chip(st.playing ? "暂停" : "播放", false, function () { intent({ play: !st.playing }); }));
    if (m3.length) {
      pick.appendChild(label("　嗓子"));
      m3.forEach(function (s) {
        pick.appendChild(chip(s.label_zh, s.timebase === r.timebase && s.vocal === r.vocal,
          function () { intent({ recipe: { timebase: s.timebase, vocal: s.vocal } }); }));
      });
    }
    if (m2.length) {
      pick.appendChild(label("　伴奏"));
      m2.forEach(function (s) {
        pick.appendChild(chip(s.label_zh, s.id === r.accompaniment, function () { intent({ recipe: { accompaniment: s.id } }); }));
      });
    }
  }
  var WORDS = {
    idle: ["#B9B0A3", "两段实录：空闲。长按板子按钮开始录第 1 首（原曲）"],
    rec1: ["#C8402B", "正在录第 1 首（原曲）… 再长按停"],
    wait2: ["#C98A1B", "第 1 首录好了。换到第 2 首，再长按开始录（参考嗓子）"],
    rec2: ["#C8402B", "正在录第 2 首（参考嗓子）… 再长按停并开始生成"],
    processing: ["#7A4FB5", "生成中"],
    ready: ["#3E8E50", "生成好了：按 2 下切伴奏，按 3 下切嗓子。再长按 = 重新录"],
    error: ["#C8402B", "没做成"]
  };
  function show(d) {
    var w = WORDS[d.state] || WORDS.idle, s = w[1];
    if (d.solo && d.state === "rec1") s = "正在录（板子同时在实时配和声）… 唱完再按 1 下，送云端重做";
    if (d.solo && d.state === "ready") s = "事后和声：好了。按 2 下换：只加和声 / 和声 + 钢琴 / 只钢琴";
    if (d.state === "rec1" || d.state === "rec2") s += "　" + Math.round(d.elapsed_s) + " 秒　麦克风 " + (d.level == null ? "--" : d.level) + " dB";
    if (d.state === "processing") s += "：" + (d.stage || "") + "　" + Math.round(d.elapsed_s) + " 秒";
    if (d.state === "error") s += "：" + (d.error || "") + "。长按重新开始";
    if (d.state === "ready" && d.result) s += "（用了 " + d.result.seconds + " 秒，音高吻合 " + d.result.pitch_within_50c + "，未人工检查）";
    dot.style.background = w[0];
    text.textContent = s;
  }
  function poll() {
    fetch("/api/verify/state", { cache: "no-store" }).then(function (r) { return r.json(); }).then(function (j) {
      var st = j.state || j;
      if (st && st.duo) show(st.duo);
      if (st) showPick(st);
    }).catch(function () { text.textContent = "两段实录：连不上面板"; });
  }
  function start() { document.body.appendChild(bar); document.body.style.paddingBottom = "130px"; poll(); setInterval(poll, 1000); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
