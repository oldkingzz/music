import json, os, sys
sys.path.insert(0, "/content/duet/c3")
import c3_lib as L
R = "/content/drive/MyDrive/duet_colab_run"; sid = "hamel_danny_boy"
p = f"{R}/accompaniment/{sid}/analysis.json"
an = json.load(open(p))
sf_ = an.get("scale_fit") or {}
print(an["key"], an.get("unaccompanied"), json.dumps({k: sf_.get(k) for k in ("best_scale_parent_major", "fit_share_in_scale", "runner_up", "runner_up_share", "centre_candidates", "mode_if_centre", "phrase_end_weights")}))
if an["key"].endswith("Locrian"):
    an["key"] = an["key_name"] = sf_["best_scale_parent_major"].replace(" scale", "") + " scale (modal, centre unclear)"
    sf_["centre_clear"] = False; sf_["centre_note"] = "Locrian centre rejected after the fact (02:59 UTC): scale reported only"
    an["mode"] = "modal"
    L.atomic_json(p, an)
    sp = f"{R}/library/{sid}/c3_sig.json"
    if os.path.exists(sp): os.remove(sp)
    print("patched ->", an["key"])
