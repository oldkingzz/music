"""One export revision now (detached): python3 c3_export_once.py [--dry]  -> R/export_for_mac(.tar), R/status/export.json"""
import json, sys, time, traceback
sys.path.insert(0, "/content/duet/c3")
import c3_lib as L
import c3_export as X
R = "/content/drive/MyDrive/duet_colab_run"
ST = "/content/duet/c3/state.json"
dry = "--dry" in sys.argv
st = json.load(open(ST))
rev = st["revision"] + 1
out = "/content/duet/c3/export_once_status.json"
L.atomic_json(out, {"time": L.now_iso(), "doing": f"rev {rev}", "dry": dry})
try:
    res = X.build_bundle(R, rev, publish=not dry)
    info = {"revision": rev, "time": L.now_iso(), "tar_bytes": res["tar_bytes"], "tar_mb": round(res["tar_bytes"] / 1e6, 1),
            "contents": res["contents"], "missing": [], "stage": res["stage"], "dry": dry}
    if not dry:
        st["revision"] = rev
        st.setdefault("exports", []).append({k: info[k] for k in ("revision", "time", "tar_mb")})
        L.atomic_json(ST, st)
        L.atomic_json(f"{R}/status/export.json", {k: v for k, v in info.items() if k != "stage"})
    L.atomic_json(out, {**info, "done": True})
except Exception:
    L.atomic_json(out, {"time": L.now_iso(), "error": traceback.format_exc()[-2500:], "revision_attempted": rev})
