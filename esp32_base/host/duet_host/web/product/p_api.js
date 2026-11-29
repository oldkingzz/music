/* Duet product page: window.DuetP.api — JSON over fetch. get(path) / post(path, body) resolve to the parsed
 * answer or reject with an Error whose message is the server's {"error": "…"} text (or "HTTP <status>").
 * Node: module.exports._make(globalLike) for tests.
 */
(function () {
  "use strict";
  var root = (typeof window !== "undefined") ? window : (typeof globalThis !== "undefined" ? globalThis : this);
  var DuetP = root.DuetP = root.DuetP || {};

  function makeApi(g) {
    function handle(r) {
      return r.text().then(function (t) {
        var j = null;
        try { j = t ? JSON.parse(t) : null; } catch (e) { j = null; }
        if (!r.ok) throw new Error((j && j.error) ? String(j.error) : ("HTTP " + r.status));
        if (j === null) throw new Error("not JSON");
        return j;
      });
    }
    function get(path) {
      if (typeof g.fetch !== "function") return Promise.reject(new Error("no fetch"));
      return Promise.resolve(g.fetch(path, { cache: "no-store" })).then(handle);
    }
    function post(path, body) {
      if (typeof g.fetch !== "function") return Promise.reject(new Error("no fetch"));
      return Promise.resolve(g.fetch(path, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {})
      })).then(handle);
    }
    return { get: get, post: post };
  }

  var api = makeApi(root);
  DuetP.api = api;
  if (typeof module !== "undefined" && module.exports) { module.exports = api; module.exports._make = makeApi; }
})();
