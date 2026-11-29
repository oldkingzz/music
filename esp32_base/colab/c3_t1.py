import subprocess, sys
print(subprocess.run("python3 -c 'import pretty_midi, pyloudnorm, pyrubberband; print(\"libs ok\")'; cd /content/duet/c3 && timeout 100 python3 c3_make_test.py 2>&1 | tail -15", shell=True, capture_output=True, text=True).stdout)
