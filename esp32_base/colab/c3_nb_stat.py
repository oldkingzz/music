import subprocess
print(subprocess.run("cat /content/duet/c3/notebank_status.json; echo; tail -c 1500 /content/duet/c3/logs/notebank.log; du -sh /content/duet/c3/notebank 2>/dev/null; du -sh /content/duet/c3/notebank/* 2>/dev/null", shell=True, capture_output=True, text=True).stdout)
