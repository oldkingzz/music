import os, subprocess, json, glob
R = "/content/drive/MyDrive/duet_colab_run"
print(os.path.ismount("/content/drive"), os.path.exists(R))
print(subprocess.run("which fluidsynth rubberband; ls /usr/share/sounds/sf3; ls /content/duet/c3/work/*/ | head -30; df -h /content | tail -1", shell=True, capture_output=True, text=True).stdout)
import pretty_midi, collections
for mid in sorted(glob.glob("/content/duet/c3/work/*/piano_cello_*.mid") + glob.glob("/content/duet/c3/work/*/*/piano_cello_*.mid")):
    pm = pretty_midi.PrettyMIDI(mid)
    out = {}
    for inst in pm.instruments:
        ps = [n.pitch for n in inst.notes]; vs = [n.velocity for n in inst.notes]
        out[inst.name] = (min(ps), max(ps), min(vs), int(sum(vs)/len(vs)), max(vs), len(ps))
    print(mid.replace("/content/duet/c3/work/", ""), out)
for sid in ("frost_dreamers", "makemi_scarborough_fair"):
    print(sid, sorted(os.listdir(f"{R}/vocals_vc/{sid}")))
