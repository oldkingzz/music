import json, os
R = "/content/drive/MyDrive/duet_colab_run"
for sid in ("woodward_let_me_down", "frost_who", "mason_down_in_the_valley"):
    d = f"{R}/vocals_vc/{sid}"
    vc = json.load(open(f"{d}/vc.json")) if os.path.exists(f"{d}/vc.json") else {}
    print(sid, sorted(os.listdir(d)) if os.path.isdir(d) else None)
    print("   ", {k: (v if not isinstance(v, (list, dict)) else (len(v) if k != "voices" else [(x.get("voice_id"), x.get("passed"), x.get("status"), x.get("f0_within_50c_ratio")) for x in v])) for k, v in vc.items()} if isinstance(vc, dict) else vc)
