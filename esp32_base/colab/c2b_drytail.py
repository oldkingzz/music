import subprocess
print(subprocess.run('grep -E "RESULT|VC_RESULT|Error|Traceback|voice_" /content/duet/logs/c2b_dry.log | cut -c1-900 | tail -8', shell=True, capture_output=True, text=True, errors='replace').stdout)
