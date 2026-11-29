"""MusicGen-melody side test (C1, duet1). python3 c1_musicgen.py <song_id> [seconds]
Writes R/accompaniment/<song_id>/ambient_musicgen.wav (+.json) and MUSICGEN_DONE, or MUSICGEN_SKIPPED with the reason."""
import os, sys, json, time, shutil, traceback
import numpy as np
import soundfile as sf

R = '/content/drive/MyDrive/duet_colab_run'
W = '/content/duet'
sid = sys.argv[1]
SECS = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
PROMPT = 'intimate late-night solo piano and soft strings, warm, slow, no drums'
out_dir = f'{R}/accompaniment/{sid}'
os.makedirs(out_dir, exist_ok=True)
os.makedirs(f'{W}/musicgen', exist_ok=True)
st_path = f'{W}/status/c1_musicgen_{sid}.json'


def stat(**kw):
    kw['time'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    json.dump(kw, open(st_path, 'w'))
    print('STATUS', kw, flush=True)


def marker(name, text):
    tmp = f'{out_dir}/{name}.tmp_c1'
    open(tmp, 'w').write(text)
    os.replace(tmp, f'{out_dir}/{name}')


t_start = time.time()
try:
    import torch, librosa
    from transformers import AutoProcessor, MusicgenMelodyForConditionalGeneration
    stat(state='loading')
    ex = f'{R}/stems/{sid}/excerpt'
    parts = [sf.read(f'{ex}/{n}.wav', dtype='float32')[0] for n in ('vocals', 'bass', 'other')]
    x = sum(parts).mean(1)[:int(30 * 44100)]
    x32 = librosa.resample(x, orig_sr=44100, target_sr=32000)
    proc = AutoProcessor.from_pretrained('facebook/musicgen-melody')
    model = MusicgenMelodyForConditionalGeneration.from_pretrained('facebook/musicgen-melody', torch_dtype=torch.float16).to('cuda')
    sr_out = model.config.audio_encoder.sampling_rate
    fr = model.config.audio_encoder.frame_rate
    inputs = proc(audio=x32, sampling_rate=32000, text=[PROMPT], padding=True, return_tensors='pt')
    inputs = {k: (v.to('cuda').half() if v.dtype.is_floating_point else v.to('cuda')) for k, v in inputs.items()}
    stat(state='generating', sr_out=sr_out, frame_rate=fr)
    t = time.time()
    torch.manual_seed(0)
    with torch.no_grad():
        audio = model.generate(**inputs, do_sample=True, guidance_scale=3.0, max_new_tokens=int(SECS * fr))
    gen_s = time.time() - t
    y = audio[0].float().cpu().numpy()  # (ch, n)
    y = y.mean(0)
    y44 = librosa.resample(y, orig_sr=sr_out, target_sr=44100)
    pk = float(np.abs(y44).max())
    if pk > 0.89:
        y44 *= 0.89 / pk
    rms_db = float(20 * np.log10(np.sqrt((y44 ** 2).mean()) + 1e-12))
    loc = f'{W}/musicgen/{sid}_ambient_musicgen.wav'
    sf.write(loc, np.stack([y44, y44], 1), 44100, subtype='PCM_16')
    shutil.copyfile(loc, f'{out_dir}/ambient_musicgen.wav.tmp_c1')
    os.replace(f'{out_dir}/ambient_musicgen.wav.tmp_c1', f'{out_dir}/ambient_musicgen.wav')
    meta = dict(model='facebook/musicgen-melody (transformers MusicgenMelodyForConditionalGeneration, fp16)', prompt=PROMPT,
                seconds=round(len(y44) / 44100, 2), aligned=False, license='CC BY-NC 4.0 (weights)',
                conditioning='melody chroma of the first 30 s of the excerpt, vocals + bass + other (no drums), mono 32 kHz',
                sampling=dict(do_sample=True, guidance_scale=3.0, seed=0, max_new_tokens=int(SECS * fr)),
                native_sr=sr_out, sr=44100, channels=2, channels_note='mono model output duplicated to 2 channels',
                rms_dbfs=round(rms_db, 1), peak_scaled_to=0.89 if pk > 0.89 else None, generate_seconds=round(gen_s, 1),
                ran_on='Colab T4 (duet1)', listened=False, note='nobody has listened to this yet; quality unknown')
    tmp = f'{out_dir}/ambient_musicgen.json.tmp_c1'
    json.dump(meta, open(tmp, 'w'), indent=1)
    os.replace(tmp, f'{out_dir}/ambient_musicgen.json')
    marker('MUSICGEN_DONE', json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), seconds=meta['seconds'])) + '\n')
    stat(state='done', generate_seconds=round(gen_s, 1), seconds=meta['seconds'])
except Exception as e:
    traceback.print_exc()
    stat(state='error', error=repr(e)[:500])
    if '--no-skip-marker' not in sys.argv:
        pass  # SKIPPED marker is written by hand after deciding not to retry
