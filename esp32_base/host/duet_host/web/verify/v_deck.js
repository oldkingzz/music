// /verify as a deck: one section per screen, swiped sideways or picked from the tab row (2026-11-29).
// Layout only. It MOVES the existing elements into slides, so every id, listener and test of v_ui.js is untouched.
(function () {
  "use strict";
  if (typeof document === "undefined" || !document.querySelector) return;
  var TABS = [
    { key: "setup", zh: "准备", en: "Setup", pick: function () { return [document.getElementById("top")]; } },
    { key: "m1", zh: "模块 1 · 录一句", en: "Module 1 · record", pick: function () { return [document.getElementById("card-m1")]; } },
    { key: "m2", zh: "模块 2 · 伴奏", en: "Module 2 · backing", pick: function () { return [document.getElementById("card-m2")]; } },
    { key: "m3", zh: "模块 3 · 声线", en: "Module 3 · voice", pick: function () { return [document.getElementById("card-m3")]; } },
    { key: "cat", zh: "陪伴", en: "Companion", pick: function () { return [document.getElementById("card-cat")]; } },
    { key: "log", zh: "记录", en: "Log", pick: function () { return [document.querySelector("section.bottom")]; } }
  ];
  function lang() { var l = document.documentElement.getAttribute("lang") || "zh"; return l.indexOf("en") === 0 ? "en" : "zh"; }
  function build() {
    var page = document.querySelector(".page"), main = document.querySelector("main.cards");
    if (!page || !main || document.getElementById("deck")) return;
    var nav = document.createElement("nav"); nav.id = "deck-nav"; nav.className = "deck-nav"; nav.setAttribute("aria-label", "sections");
    var deck = document.createElement("div"); deck.id = "deck"; deck.className = "deck";
    var slides = [], btns = [];
    TABS.forEach(function (tab, i) {
      var els = tab.pick().filter(Boolean);
      if (!els.length) return;
      var sl = document.createElement("section"); sl.className = "slide"; sl.id = "slide-" + tab.key;
      els.forEach(function (el) { sl.appendChild(el); });
      deck.appendChild(sl); slides.push(sl);
      var b = document.createElement("button"); b.type = "button"; b.className = "deck-tab"; b.setAttribute("data-key", tab.key);
      b.addEventListener("click", function () { go(slides.indexOf(sl)); });
      nav.appendChild(b); btns.push({ b: b, tab: tab });
    });
    var hint = document.getElementById("hint-bar");
    page.insertBefore(nav, page.firstChild);
    page.insertBefore(deck, main);
    if (hint) page.insertBefore(hint, deck);                    // the "playing but silent" hint stays above every slide
    main.hidden = true;
    var cur = 0;
    var relabel = [];
    function label() { var l = lang(); btns.forEach(function (x) { x.b.textContent = x.tab[l]; }); relabel.forEach(function (f) { f(); }); }
    function mark(i) { cur = i; btns.forEach(function (x, k) { x.b.setAttribute("aria-current", k === i ? "true" : "false"); }); try { localStorage.setItem("verify_deck", String(i)); } catch (e) {} }
    function go(i) { i = Math.max(0, Math.min(slides.length - 1, i)); deck.scrollTo({ left: slides[i].offsetLeft - deck.offsetLeft, behavior: "smooth" }); mark(i); }
    var tmr = null;
    deck.addEventListener("scroll", function () {
      if (tmr) clearTimeout(tmr);
      tmr = setTimeout(function () { var w = deck.clientWidth || 1; mark(Math.round(deck.scrollLeft / w)); }, 120);
    });
    document.addEventListener("keydown", function (e) {
      var a = document.activeElement, tag = a && a.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "ArrowRight") go(cur + 1); else if (e.key === "ArrowLeft") go(cur - 1);
    });
    ["lang-zh", "lang-en"].forEach(function (id) { var el = document.getElementById(id); if (el) el.addEventListener("click", function () { setTimeout(label, 30); }); });
    // flaw notes fold away until asked for
    Array.prototype.forEach.call(document.querySelectorAll(".flaw"), function (f) {
      var t = document.createElement("button"); t.type = "button"; t.className = "btn flaw-toggle";
      function txt() { t.textContent = (f.classList.contains("open") ? (lang() === "en" ? "Hide notes" : "收起瑕疵记录") : (lang() === "en" ? "Write a flaw note" : "记一条瑕疵")); }
      t.addEventListener("click", function () { f.classList.toggle("open"); txt(); });
      f.parentNode.insertBefore(t, f); txt(); relabel.push(txt);
    });
    label();
    var start = 0; try { start = parseInt(localStorage.getItem("verify_deck") || "0", 10) || 0; } catch (e) {}
    mark(Math.min(start, slides.length - 1));
    setTimeout(function () { deck.scrollTo({ left: slides[cur].offsetLeft - deck.offsetLeft }); }, 60);
    setTimeout(label, 400);
    if (window.MutationObserver) new MutationObserver(label).observe(document.documentElement, { attributes: true, attributeFilter: ["lang"] });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build); else build();
})();
