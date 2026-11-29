# C3 setup: start apt/pip installs detached on the duet3 VM (fluidsynth, SoundFont, rubberband, python libs).
import os, subprocess, json
os.makedirs('/content/duet/duet_host/v1_data', exist_ok=True)
os.makedirs('/content/duet/c3/logs', exist_ok=True)
sh = r'''
set -x
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq fluidsynth rubberband-cli libsndfile1 flac
apt-cache search soundfont | head -40
apt-get install -y -qq musescore-general-soundfont || echo MSCORE_SF_FAIL
apt-get install -y -qq fluid-soundfont-gm || echo FLUIDR3_FAIL
pip install -q pretty_midi pyloudnorm pyrubberband mido
ls -la /usr/share/sounds/sf2 /usr/share/sounds/sf3 /usr/share/soundfonts 2>/dev/null
fluidsynth --version
rubberband --version
echo SETUP_FINISHED
'''
open('/content/duet/c3/setup.sh','w').write(sh)
subprocess.Popen('nohup bash /content/duet/c3/setup.sh > /content/duet/c3/logs/setup.log 2>&1 &', shell=True)
print('started')
print(os.listdir('/content/drive/MyDrive/duet_colab_run'))
