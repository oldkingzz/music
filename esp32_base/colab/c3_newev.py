import subprocess
log = open("/content/duet/c3/logs/c3_run.log").read().split("c3_run start")[-1]
ev = [l for l in log.splitlines() if (" acc " in l or "export rev" in l or "FAILED" in l or " night " in l) and not l.startswith("  ")]
print("EVENTS", len(ev)); print("\n".join(x[:600] for x in ev[-8:]))
