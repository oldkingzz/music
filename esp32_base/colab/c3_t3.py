import subprocess
# fresh test root products (VM-local test data only)
subprocess.run("rm -rf /content/duet/testR/accompaniment/test_song/analysis.json /content/duet/testR/accompaniment/test_song/DONE /content/duet/testR/accompaniment/test_song/night /content/duet/testR/c3_state.json", shell=True)
subprocess.Popen("cd /content/duet/c3 && nohup python3 c3_run.py --R /content/duet/testR --once > /content/duet/c3/logs/test_run.log 2>&1 &", shell=True)
print("started")
