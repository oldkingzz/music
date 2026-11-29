# Copy the C3 entry points to Drive: R/scripts/c3/{duet_host/, c3_*.py, README.txt}
import glob, os, shutil
R = "/content/drive/MyDrive/duet_colab_run"
d = f"{R}/scripts/c3"
os.makedirs(d, exist_ok=True)
if os.path.exists(f"{d}/duet_host"):
    shutil.rmtree(f"{d}/duet_host")
shutil.copytree("/content/duet/duet_host", f"{d}/duet_host", ignore=shutil.ignore_patterns("__pycache__"))
for f in glob.glob("/content/duet/c3/c3_*.py"):
    shutil.copy(f, d)
open(f"{d}/README.txt", "w").write(
    "C3 (analysis, piano+cello, night, export). On a fresh VM:\n"
    "  apt-get install -y fluidsynth rubberband-cli flac musescore-general-soundfont fluid-soundfont-gm; pip install pretty_midi pyloudnorm pyrubberband mido\n"
    "  mkdir -p /content/duet/c3/logs; cp -r R/scripts/c3/duet_host /content/duet/; cp R/scripts/c3/c3_*.py /content/duet/c3/\n"
    "One more song (after R/stems/<id>/DONE exists): cd /content/duet/c3 && python3 c3_run.py --R R --once\n"
    "Polling run: nohup python3 c3_run.py --R R --minutes 90 > /content/duet/c3/logs/c3_run.log 2>&1 &\n")
print(sorted(os.listdir(d)))
