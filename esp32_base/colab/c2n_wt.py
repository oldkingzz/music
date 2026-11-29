import subprocess
print(subprocess.run('grep -E "^(woodward|makemi)|WARP_DONE|Error|Trace" /content/duet/logs/warp_test.log | cut -c1-900', shell=True, capture_output=True, text=True, errors='replace').stdout)
