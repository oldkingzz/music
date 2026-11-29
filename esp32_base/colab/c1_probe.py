import os, subprocess, shutil, sys
R='/content/drive/MyDrive/duet_colab_run'
print(os.path.ismount('/content/drive'), os.listdir(R))
print('input_song:', os.listdir(R+'/input_song'))
print('refs:', os.listdir(R+'/refs'), 'stems:', os.listdir(R+'/stems'))
for u in ['https://archive.org/advancedsearch.php?q=test&fl[]=identifier&rows=1&output=json','http://ccmixter.org/api/query?f=json&limit=1','https://commons.wikimedia.org/w/api.php?action=query&format=json&list=search&srsearch=ogg&srnamespace=6&srlimit=1','https://huggingface.co','https://pypi.org/simple/demucs/']:
    r=subprocess.run(['curl','-s','-o','/dev/null','-w','%{http_code} %{time_total}','--max-time','15',u],capture_output=True,text=True); print(u[:50], r.stdout)
r=subprocess.run([sys.executable,'-m','pip','download','--no-deps','-d','/tmp/x','demucs','-q'],capture_output=True,text=True); print(r.returncode, r.stderr[-300:], os.listdir('/tmp/x') if os.path.exists('/tmp/x') else '')
import importlib
for m in ['transformers','soundfile','torchaudio','demucs']:
    try: mod=importlib.import_module(m); print(m, getattr(mod,'__version__','?'))
    except Exception as e: print(m,'ERR',e)
