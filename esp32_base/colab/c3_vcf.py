import json
R = "/content/drive/MyDrive/duet_colab_run"
for sid in ("heinrich_redeemer", "frost_dreamers"):
    d = json.load(open(f"{R}/vocals_vc/{sid}/vc_full.json"))
    def short(o, depth=0):
        if isinstance(o, dict): return {k: short(v, depth+1) for k, v in list(o.items())[:30]} if depth < 3 else "{...}"
        if isinstance(o, list): return [short(x, depth+1) for x in o[:3]] if depth < 3 else "[...]"
        return o
    print(sid, json.dumps(short(d))[:2500])
