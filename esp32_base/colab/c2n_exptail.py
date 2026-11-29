import subprocess
print(subprocess.run('grep -E "^(makemi|woodward)|ALIGN|Error|Trace" /content/duet/logs/align_exp.log', shell=True, capture_output=True, text=True, errors='replace').stdout)
