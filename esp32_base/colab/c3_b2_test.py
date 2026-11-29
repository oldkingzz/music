import subprocess
code = r'''
import sys, json; sys.path.insert(0, "/content/duet/c3")
import c3_export as X
res = X.build_bundle_b2("/content/drive/MyDrive/duet_colab_run", 999, local_root="/content/duet/c3/export_test", publish=False)
print(json.dumps({k: v for k, v in res.items() if k != "batch2"}), json.dumps(res["batch2"]))
'''
r = subprocess.run(["python3", "-c", code], capture_output=True, text=True, timeout=110)
print(r.stdout[-2000:], r.stderr[-2000:])
