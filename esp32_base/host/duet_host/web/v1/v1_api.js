/* Duet 1.0 page module: window.DuetV1.api
 * Fetch wrappers for the /api/v1 HTTP API, a visible error banner and the client log.
 * Classic script (no modules). Under node, module.exports exposes the same object plus
 * `_make(globalLike)` which builds a fresh instance against a fake global (tests).
 */
(function () {
  "use strict";

  var root = (typeof window !== "undefined") ? window : (typeof globalThis !== "undefined" ? globalThis : this);

  function makeApi(g) {
    var listeners = [];
    var inFail = false;          // re-entrancy guard: fail() never recurses
    var logSent = 0;             // cap on clientlog posts per page life
    var LOG_CAP = 50;

    function errText(err) {
      if (err == null) return "unknown error";
      if (typeof err === "string") return err;
      if (err.message) return String(err.message);
      try { return JSON.stringify(err); } catch (e) { return String(err); }
    }

    function parseBody(text) {
      if (!text) return {};
      try { return JSON.parse(text); } catch (e) { return { _raw: text }; }
    }

    // Shared response handling: non-2xx rejects with the server's `error` text.
    function handle(resp, path) {
      return resp.text().then(function (text) {
        var data = parseBody(text);
        if (!resp.ok) {
          var msg = (data && data.error) ? String(data.error)
            : ("HTTP " + resp.status + " " + (resp.statusText || "") + " " + path).trim();
          var e = new Error(msg);
          e.status = resp.status;
          e.path = path;
          throw e;
        }
        if (data && data._raw !== undefined) {
          var pe = new Error("bad JSON from " + path);
          pe.status = resp.status;
          throw pe;
        }
        return data;
      });
    }

    function doFetch(path, opts) {
      if (typeof g.fetch !== "function") return Promise.reject(new Error("fetch is not available"));
      var p;
      try { p = g.fetch(path, opts); } catch (e) { return Promise.reject(e); }
      return Promise.resolve(p).then(function (resp) { return handle(resp, path); });
    }

    function get(path) {
      return doFetch(path, { method: "GET", headers: { "Accept": "application/json" } });
    }

    function post(path, obj) {
      var body;
      try { body = JSON.stringify(obj === undefined ? {} : obj); } catch (e) { return Promise.reject(e); }
      return doFetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json", "Accept": "application/json" },
        body: body
      });
    }

    // upload(name, bytes) or upload(file) where file is a File/Blob with .name.
    function upload(nameOrFile, bytes) {
      var name = nameOrFile;
      var body = bytes;
      if (nameOrFile && typeof nameOrFile === "object") {
        name = nameOrFile.name || "upload.bin";
        if (body === undefined || body === null) body = nameOrFile;
      }
      if (body === undefined || body === null) return Promise.reject(new Error("upload: no bytes"));
      var path = "/api/v1/upload?name=" + encodeURIComponent(String(name || "upload.bin"));
      return doFetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream", "Accept": "application/json" },
        body: body
      });
    }

    function stemUrl(renderId, stem) {
      return "/api/v1/stem?render=" + encodeURIComponent(String(renderId)) +
        "&stem=" + encodeURIComponent(String(stem));
    }

    function onError(fn) {
      if (typeof fn === "function") listeners.push(fn);
    }

    // The banner speaks to the person in the page's language; the [where] tag and raw text go only to the log.
    var lang = "zh";
    function setLang(l) { lang = l === "en" ? "en" : "zh"; }
    var REASONS = {
      offline: { zh: "连不上本机服务", en: "the local service cannot be reached" },
      too_big: { zh: "文件太大", en: "the file is too large" },
      server: { zh: "本机服务那边没处理好这一步", en: "the local service could not finish this step" },
      audio: { zh: "浏览器的声音没有打开", en: "the browser's sound did not start" },
      mic: { zh: "麦克风没有打开", en: "the microphone did not open" },
      page: { zh: "页面这一步没做完", en: "the page could not finish this step" }
    };
    function reasonOf(err, where) {
      if (err && typeof err === "object" && err.userText) return String(err.userText);
      var raw = errText(err), st = err && typeof err === "object" ? err.status : undefined, k = "page";
      if (st === 413) k = "too_big";
      else if (typeof st === "number" && st >= 400) k = "server";
      else if (/failed to fetch|networkerror|load failed|network|fetch is not available/i.test(raw)) k = "offline";
      else if (/^audio|AudioContext|decodeAudioData|Web Audio/i.test(String(where || "") + " " + raw)) k = "audio";
      else if (/mic|getUserMedia|NotAllowedError|Permission/i.test(String(where || "") + " " + raw)) k = "mic";
      return REASONS[k][lang];
    }
    function bannerText(err, where) {
      var r = reasonOf(err, where);
      return lang === "en" ? "Something went wrong: " + r + ". You can try again."
                           : "出错了：" + r + "。可以再试一次。";
    }

    function showBanner(text) {
      var doc = g.document;
      if (!doc || typeof doc.getElementById !== "function") return;
      var el = doc.getElementById("v1-error");
      var msgEl = null;
      if (!el) {
        if (typeof doc.createElement !== "function") return;
        el = doc.createElement("div");
        el.id = "v1-error";
        el.setAttribute && el.setAttribute("role", "alert");
        var s = el.style || {};
        s.position = "fixed"; s.left = "16px"; s.right = "16px"; s.bottom = "16px";
        s.zIndex = "9999"; s.padding = "10px 14px"; s.borderRadius = "6px";
        s.background = "#3a1418"; s.color = "#ffd9dc"; s.border = "1px solid #a33a44";
        s.font = "13px/1.4 -apple-system, 'PingFang SC', sans-serif";
        s.display = "flex"; s.gap = "12px"; s.alignItems = "flex-start";
        msgEl = doc.createElement("span");
        msgEl.className = "v1-error-msg";
        msgEl.style && (msgEl.style.flex = "1");
        var btn = doc.createElement("button");
        btn.className = "v1-error-dismiss";
        btn.type = "button";
        btn.onclick = function () { el.style.display = "none"; };
        el.appendChild(msgEl);
        el.appendChild(btn);
        var host = doc.body || doc.documentElement;
        if (host && typeof host.appendChild === "function") host.appendChild(el);
        el._v1msg = msgEl;
        el._v1btn = btn;
      } else {
        msgEl = el._v1msg || (el.querySelector ? el.querySelector(".v1-error-msg") : null);
      }
      if (el._v1btn) el._v1btn.textContent = lang === "en" ? "Dismiss" : "关闭";
      if (msgEl) msgEl.textContent = text; else el.textContent = text;
      if (el.style) el.style.display = "flex";
    }

    // Post to the client log with raw fetch; any failure is swallowed (no recursion, no loop).
    function clientlog(msg, stack) {
      if (logSent >= LOG_CAP) return;
      logSent += 1;
      try {
        if (typeof g.fetch !== "function") return;
        var p = g.fetch("/api/v1/clientlog", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ msg: String(msg).slice(0, 2000), stack: stack ? String(stack).slice(0, 4000) : undefined })
        });
        if (p && typeof p.then === "function") p.then(null, function () { /* swallowed */ });
      } catch (e) { /* swallowed */ }
    }

    function fail(err, where) {
      if (inFail) return;
      inFail = true;
      try {
        var text = errText(err);
        if (where) text = "[" + where + "] " + text;
        try { if (g.console && g.console.error) g.console.error("DuetV1", text, err); } catch (e) { /* ignore */ }
        try { showBanner(bannerText(err, where)); } catch (e) { /* ignore */ }
        clientlog(text, err && err.stack);
        for (var i = 0; i < listeners.length; i++) {
          try { listeners[i](err, where, text); } catch (e) { /* ignore */ }
        }
      } catch (e) {
        /* fail never throws */
      } finally {
        inFail = false;
      }
    }

    // Global handlers: uncaught errors and unhandled promise rejections land in fail().
    if (typeof g.addEventListener === "function") {
      try {
        g.addEventListener("error", function (ev) {
          fail((ev && (ev.error || ev.message)) || "script error", "window.onerror");
        });
        g.addEventListener("unhandledrejection", function (ev) {
          fail((ev && ev.reason) || "unhandled rejection", "unhandledrejection");
        });
      } catch (e) { /* ignore */ }
    }

    return {
      get: get, post: post, upload: upload, stemUrl: stemUrl, fail: fail, onError: onError,
      setLang: setLang, log: clientlog,
      _clientlog: clientlog, _bannerText: bannerText
    };
  }

  var api = makeApi(root);
  if (root) {
    root.DuetV1 = root.DuetV1 || {};
    root.DuetV1.api = api;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
    module.exports._make = makeApi;
  }
})();
