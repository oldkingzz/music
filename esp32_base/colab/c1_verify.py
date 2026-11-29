import json, subprocess, re, numpy as np, soundfile as sf, librosa
def sh(u): return subprocess.run(['curl','-sL','--max-time','25',u],capture_output=True).stdout.decode('utf-8','replace')
for ident in ['harvest-home-steve-gardham','frank-vance-when-the-sun-goes-down-again','heres-a-health-to-the-company']:
    m=json.loads(sh(f'https://archive.org/metadata/{ident}'))['metadata']; print(ident,'::',re.sub('<[^>]+>',' ',str(m.get('description'))))
m=json.loads(sh('https://archive.org/metadata/csr027'))['metadata']; print('csr027 ::', str(m.get('description'))[:700])
R='/content/drive/MyDrive/duet_colab_run'
def sustain(y, sr):
    y=librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000)
    f0,v,_=librosa.pyin(y,fmin=65,fmax=1000,sr=16000,frame_length=1024,hop_length=320)
    # longest runs of voiced frames with f0 within 50 cents of the run's median = held notes
    runs=[];cur=[]
    for i in range(len(f0)):
        if v[i] and np.isfinite(f0[i]) and (not cur or abs(1200*np.log2(f0[i]/np.median(cur)))<50): cur.append(f0[i])
        else:
            if len(cur)>=10: runs.append(len(cur))
            cur=[f0[i]] if v[i] and np.isfinite(f0[i]) else []
    if len(cur)>=10: runs.append(len(cur))
    T=len(f0)*0.02
    return dict(held_notes_ge200ms=len(runs), held_time_ratio=round(sum(runs)*0.02/T,3), longest_s=round(max(runs or [0])*0.02,2))
for name,p in [('voice_a',R+'/refs/voice_a.wav'),('voice_b',R+'/refs/voice_b.wav')]:
    y,sr=sf.read(p); print(name, sustain(y,sr))
for sid in ['frost_dreamers','makemi_scarborough_fair']:
    y,sr=sf.read(R+f'/stems/{sid}/excerpt/vocals.wav'); y=y.mean(1)[:12*sr*2][12*sr:]; print(sid,'12s', sustain(y,sr))
for rid in ['vance_sun_goes_down','gardham_cushie','stewart_health']:
    import os
    p=f'/content/duet/refs_src/{rid}_win.wav'
    if os.path.exists(p): y,sr=sf.read(p); print(rid, sustain(y,sr))
# song-2 key from vocal melody
y,sr=sf.read(R+'/stems/makemi_scarborough_fair/excerpt/vocals.wav'); y=librosa.resample(y.mean(1).astype(np.float32),orig_sr=sr,target_sr=22050)
c=librosa.feature.chroma_cqt(y=y,sr=22050,hop_length=2048).mean(1)
maj=np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88]); mnr=np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])
N=['C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B']
b=sorted([(np.corrcoef(np.roll(pr,k),c)[0,1],f'{N[k]} {md}') for k in range(12) for pr,md in ((maj,'major'),(mnr,'minor'))],reverse=True)[:3]
print('makemi key from vocals', [(n,round(float(r),3)) for r,n in b])
