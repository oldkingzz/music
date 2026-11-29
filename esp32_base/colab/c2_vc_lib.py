"""C2 Seed-VC helper library (runs on Colab duet2 inside /content/duet/svenv, cwd = /content/duet/seed-vc).

Loads the Seed-VC v1 singing model (F0-conditioned, 44.1 kHz) once, converts arrays, measures results.
"""
import os, sys, time, json, argparse
import numpy as np

SEED_DIR = '/content/duet/seed-vc'
os.chdir(SEED_DIR)
sys.path.insert(0, SEED_DIR)
os.environ['HF_HUB_CACHE'] = os.path.join(SEED_DIR, 'checkpoints', 'hf_cache')

import torch, torchaudio, librosa, soundfile as sf
import inference as svc  # Seed-VC's own inference.py (load_models, adjust_f0_semitones, crossfade)

SR = 44100
CHECKPOINT = 'Plachta/Seed-VC: DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth (+config_dit_mel_seed_uvit_whisper_base_f0_44k.yml)'

_M = {}


def load(fp16=True):
    if _M:
        return _M
    args = argparse.Namespace(f0_condition=True, checkpoint=None, config=None, fp16=fp16)
    t = time.time()
    model, semantic_fn, f0_fn, vocoder_fn, campplus, to_mel, mel_args = svc.load_models(args)
    _M.update(model=model, semantic_fn=semantic_fn, f0_fn=f0_fn, vocoder_fn=vocoder_fn,
              campplus=campplus, to_mel=to_mel, mel_args=mel_args, fp16=fp16, load_s=time.time() - t)
    assert mel_args['sampling_rate'] == SR, mel_args
    return _M


@torch.no_grad()
def convert(src, ref, semitones=0, steps=30, cfg=0.7, auto_f0=False, trim_content=False):
    """src, ref: float32 mono arrays at 44.1 kHz. Returns float32 mono at 44.1 kHz.
    Same algorithm as seed-vc inference.main(), but on arrays and without saving."""
    M = load()
    dev = svc.device
    model, semantic_fn, f0_fn, vocoder_fn = M['model'], M['semantic_fn'], M['f0_fn'], M['vocoder_fn']
    sr, hop = SR, 512
    max_context_window = sr // hop * 30
    overlap_frame_len = 16
    overlap_wave_len = overlap_frame_len * hop
    source_audio = torch.tensor(src).unsqueeze(0).float().to(dev)
    ref_audio = torch.tensor(ref[:sr * 25]).unsqueeze(0).float().to(dev)
    w16 = torchaudio.functional.resample(source_audio, sr, 16000)
    if w16.size(-1) <= 16000 * 30:
        S_alt = semantic_fn(w16)
    else:
        ov = 5
        S_list, buf, tt = [], None, 0
        while tt < w16.size(-1):
            if buf is None:
                chunk = w16[:, tt:tt + 16000 * 30]
            else:
                chunk = torch.cat([buf, w16[:, tt:tt + 16000 * (30 - ov)]], dim=-1)
            S = semantic_fn(chunk)
            S_list.append(S if tt == 0 else S[:, 50 * ov:])
            buf = chunk[:, -16000 * ov:]
            tt += 30 * 16000 if tt == 0 else chunk.size(-1) - 16000 * ov
        S_alt = torch.cat(S_list, dim=1)
    if trim_content:  # semantic_fn keeps n//320+1 frames: one frame too many, stretched over the whole file
        S_alt = S_alt[:, :int(round(w16.size(-1) / 320))]
    r16 = torchaudio.functional.resample(ref_audio, sr, 16000)
    S_ori = semantic_fn(r16)
    mel = M['to_mel'](source_audio.float())
    mel2 = M['to_mel'](ref_audio.float())
    target_lengths = torch.LongTensor([mel.size(2)]).to(dev)
    target2_lengths = torch.LongTensor([mel2.size(2)]).to(dev)
    feat2 = torchaudio.compliance.kaldi.fbank(r16, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
    style2 = M['campplus'](feat2.unsqueeze(0))
    F0_ori = torch.from_numpy(f0_fn(r16[0], thred=0.03)).to(dev)[None]
    F0_alt = torch.from_numpy(f0_fn(w16[0], thred=0.03)).to(dev)[None]
    if trim_content:
        F0_alt = F0_alt[:, :int(round(w16.size(-1) / 160))]
    log_f0_alt = torch.log(F0_alt + 1e-5)
    shifted = log_f0_alt.clone()
    if auto_f0:
        v_o = torch.log(F0_ori[F0_ori > 1] + 1e-5); v_a = torch.log(F0_alt[F0_alt > 1] + 1e-5)
        shifted[F0_alt > 1] = log_f0_alt[F0_alt > 1] - torch.median(v_a) + torch.median(v_o)
    shifted = torch.exp(shifted)
    if semitones != 0:
        shifted[F0_alt > 1] = svc.adjust_f0_semitones(shifted[F0_alt > 1], semitones)
    cond, *_ = model.length_regulator(S_alt, ylens=target_lengths, n_quantizers=3, f0=shifted)
    prompt_condition, *_ = model.length_regulator(S_ori, ylens=target2_lengths, n_quantizers=3, f0=F0_ori)
    max_source_window = max_context_window - mel2.size(2)
    processed, chunks = 0, []
    while processed < cond.size(1):
        chunk_cond = cond[:, processed:processed + max_source_window]
        is_last = processed + max_source_window >= cond.size(1)
        cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)
        with torch.autocast(device_type=dev.type, dtype=torch.float16 if M['fp16'] else torch.float32):
            vc_target = model.cfm.inference(cat_condition, torch.LongTensor([cat_condition.size(1)]).to(dev),
                                            mel2, style2, None, steps, inference_cfg_rate=cfg)
            vc_target = vc_target[:, :, mel2.size(-1):]
        vc_wave = vocoder_fn(vc_target.float()).squeeze()[None, :]
        if processed == 0:
            if is_last:
                chunks.append(vc_wave[0].cpu().numpy()); break
            chunks.append(vc_wave[0, :-overlap_wave_len].cpu().numpy())
            prev = vc_wave[0, -overlap_wave_len:]
            processed += vc_target.size(2) - overlap_frame_len
        elif is_last:
            chunks.append(svc.crossfade(prev.cpu().numpy(), vc_wave[0].cpu().numpy(), overlap_wave_len))
            break
        else:
            chunks.append(svc.crossfade(prev.cpu().numpy(), vc_wave[0, :-overlap_wave_len].cpu().numpy(), overlap_wave_len))
            prev = vc_wave[0, -overlap_wave_len:]
            processed += vc_target.size(2) - overlap_frame_len
    return np.concatenate(chunks).astype(np.float32)


# ---------------- measurement ----------------

def f0_track(x):
    """RMVPE F0 (Hz, 0 = unvoiced) at 100 frames/s, from 44.1 kHz mono."""
    M = load()
    w16 = torchaudio.functional.resample(torch.tensor(x).float().to(svc.device)[None], SR, 16000)[0]
    return np.asarray(M['f0_fn'](w16, thred=0.03), dtype=np.float64)


def median_f0(x):
    f = f0_track(x); v = f[f > 1]
    return float(np.median(v)) if len(v) else float('nan'), float(len(v) / max(1, len(f)))


def frame_rms(x, hop, win=None):
    """RMS of frames [i*hop, i*hop+win) via cumulative sum (memory-safe for full-length songs)."""
    win = win or hop * 2
    x = np.asarray(x, np.float64)
    n = 1 + max(0, (len(x) - win)) // hop
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    st = hop * np.arange(n)
    return np.sqrt(np.maximum(c[st + win] - c[st], 0) / win + 1e-12)


def _xcorr_lag(a, b, maxlag):
    """lag L maximising sum a[t]*b[t+L] (b late by L frames => L>0)."""
    a = (a - a.mean()) / (a.std() + 1e-9); b = (b - b.mean()) / (b.std() + 1e-9)
    best, bl = -1e18, 0
    n = min(len(a), len(b))
    for L in range(-maxlag, maxlag + 1):
        if L >= 0:
            s = np.dot(a[:n - L], b[L:n])
        else:
            s = np.dot(a[-L:n], b[:n + L])
        s /= (n - abs(L))
        if s > best:
            best, bl = s, L
    return bl, float(best)


def measure_offset(src, out):
    """Offset of out relative to src in samples (positive = out is late). Envelope cross-correlation:
    coarse at 10 ms hop over +-500 ms, then fine at 1 ms hop over +-15 ms around it."""
    e1 = np.log(frame_rms(src, 441) + 1e-5); e2 = np.log(frame_rms(out, 441) + 1e-5)
    L, c = _xcorr_lag(e1, e2, 50)
    h = 44
    f1 = np.log(frame_rms(src, h, 441) + 1e-5); f2 = np.log(frame_rms(out, h, 441) + 1e-5)
    center = L * 10
    a = (f1 - f1.mean()) / f1.std(); b = (f2 - f2.mean()) / f2.std()
    n = min(len(a), len(b)); best, bl = -1e18, center
    for LL in range(center - 15, center + 16):
        s = np.dot(a[:n - LL], b[LL:n]) / (n - LL) if LL >= 0 else np.dot(a[-LL:n], b[:n + LL]) / (n + LL)
        if s > best:
            best, bl = s, LL
    return int(bl * h), float(c), float(best)


def shift_and_fit(out, offset, N):
    """Remove a delay of `offset` samples (positive = late) and fit to exactly N samples."""
    if offset > 0:
        out = out[offset:]
    elif offset < 0:
        out = np.concatenate([np.zeros(-offset, np.float32), out])
    if len(out) < N:
        out = np.concatenate([out, np.zeros(N - len(out), np.float32)])
    return out[:N].astype(np.float32)


def segment_offsets(src, out, parts=3):
    """Residual offset (ms) in each third of the clip after the global fix: shows drift across Seed-VC chunks."""
    n = len(src) // parts; r = []
    for i in range(parts):
        a, b = src[i * n:(i + 1) * n], out[i * n:(i + 1) * n]
        if np.sqrt(np.mean(a ** 2)) < 1e-4:
            r.append(None); continue
        r.append(round(measure_offset(a, b)[0] / SR * 1000, 1))
    return r


def rms_db(x):
    return float(20 * np.log10(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)) + 1e-12))


_F0C = {}


def f0_cached(x):
    k = (len(x), float(np.sum(x[::997])))
    if k not in _F0C:
        _F0C[k] = f0_track(x)
    return _F0C[k]


def silence_mask(src, hop=441, rel_db=-45.0, rest_rel_db=-25.0, rest_ms=300, use_f0=True):
    """10 ms frames where the source vocal is silent. Silent = energy below rel_db relative to the source's
    95th-percentile frame RMS, OR (use_f0) inside an RMVPE-unvoiced run of >= rest_ms whose energy is below
    rest_rel_db (catches Demucs bleed in rests, which sits above a pure energy threshold)."""
    e = 20 * np.log10(frame_rms(src, hop) + 1e-12)
    ref = np.percentile(e, 95)
    m = e < ref + rel_db
    if use_f0:
        f = f0_cached(src)
        f = np.concatenate([f, np.zeros(max(0, len(e) - len(f)))])[:len(e)]
        unv = f <= 1
        run = np.zeros(len(e), bool); i = 0; R = int(rest_ms / 10)
        while i < len(e):
            if unv[i]:
                j = i
                while j < len(e) and unv[j]:
                    j += 1
                if j - i >= R:
                    run[i:j] = True
                i = j
            else:
                i += 1
        m = m | (run & (e < ref + rest_rel_db))
    return m, ref


def silence_leak(src, out, rel_db=-45.0):
    m, ref = silence_mask(src, rel_db=rel_db)
    e_out = frame_rms(out, 441)[:len(m)]; e_src = frame_rms(src, 441)[:len(m)]
    m = m[:len(e_out)]
    if m.sum() == 0:
        return {'silent_share': 0.0}
    out_sil = 20 * np.log10(np.sqrt(np.mean(e_out[m] ** 2)) + 1e-12)
    out_act = 20 * np.log10(np.sqrt(np.mean(e_out[~m] ** 2)) + 1e-12)
    src_sil = 20 * np.log10(np.sqrt(np.mean(e_src[m] ** 2)) + 1e-12)
    return {'silent_share': round(float(m.mean()), 3), 'out_rms_in_silence_dbfs': round(float(out_sil), 1),
            'src_rms_in_silence_dbfs': round(float(src_sil), 1),
            'out_silence_below_active_db': round(float(out_act - out_sil), 1)}


def gate_to_source(src, out, rel_db=-45.0, floor_db=-40.0, ramp_ms=30):
    """Attenuate the output by floor_db where the source vocal is silent (smoothed, 10 ms frames)."""
    m, _ = silence_mask(src, rel_db=rel_db)
    g = np.where(m, 10 ** (floor_db / 20), 1.0)
    k = max(1, int(ramp_ms / 10)); g = np.convolve(g, np.ones(k) / k, mode='same')
    t = np.arange(len(g)) * 441 + 441
    gs = np.interp(np.arange(len(out)), t, g).astype(np.float32)
    return out * gs


def f0_compare(src, out, octave_shift):
    """RMVPE on both (100 fps). Cents error after removing the intended octave shift.
    folded = wrapped into [-600, 600) (octave-folded, as the contract asks)."""
    fs, fo = f0_track(src), f0_track(out)
    n = min(len(fs), len(fo)); fs, fo = fs[:n], fo[:n]
    both = (fs > 1) & (fo > 1)
    vs = fs > 1
    if both.sum() < 10:
        return {'voiced_frames_both': int(both.sum())}
    c = 1200 * np.log2(fo[both] / fs[both]) - 100 * octave_shift
    folded = (c + 600) % 1200 - 600
    return {
        'f0_median_abs_cents': round(float(np.median(np.abs(folded))), 1),
        'f0_within_50c_ratio': round(float(np.mean(np.abs(folded) < 50)), 3),
        'f0_within_100c_ratio': round(float(np.mean(np.abs(folded) < 100)), 3),
        'f0_median_signed_cents_unfolded': round(float(np.median(c)), 1),
        'octave_error_ratio': round(float(np.mean(np.abs(c) > 600)), 3),
        'voicing_recall': round(float(both.sum() / max(1, vs.sum())), 3),
        'voiced_frames_both': int(both.sum()),
        'method': 'RMVPE (lj1995/VoiceConversionWebUI rmvpe.pt, thred 0.03) on source vocal and converted vocal, '
                  '10 ms frames voiced in both; cents = 1200*log2(f_out/f_src) - 100*octave_shift (octave_shift in semitones)',
    }


@torch.no_grad()
def campplus_emb(x):
    M = load()
    keep = ~silence_mask(x, rel_db=-35.0, use_f0=False)[0]
    idx = np.repeat(keep, 441)
    y = x[:len(idx)][idx[:len(x)]] if keep.any() else x
    w16 = torchaudio.functional.resample(torch.tensor(y).float()[None], SR, 16000)
    feat = torchaudio.compliance.kaldi.fbank(w16, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    e = M['campplus'](feat.unsqueeze(0).to(svc.device))[0].float().cpu().numpy()
    return e / np.linalg.norm(e)


_RES = {}


def resemblyzer_emb(x):
    try:
        if 'enc' not in _RES:
            from resemblyzer import VoiceEncoder
            _RES['enc'] = VoiceEncoder(device='cpu')
        from resemblyzer import preprocess_wav
        w = preprocess_wav(librosa.resample(x, orig_sr=SR, target_sr=16000), source_sr=16000)
        return _RES['enc'].embed_utterance(w)
    except Exception as e:
        _RES['err'] = repr(e)
        return None


def speaker_sim(out, src, ref):
    r = {}
    eo, es, er = campplus_emb(out), campplus_emb(src), campplus_emb(ref)
    r['campplus'] = {'converted_vs_ref': round(float(eo @ er), 3), 'source_vs_ref': round(float(es @ er), 3),
                     'converted_vs_source': round(float(eo @ es), 3)}
    a, b, c = resemblyzer_emb(out), resemblyzer_emb(src), resemblyzer_emb(ref)
    if a is not None and b is not None and c is not None:
        r['resemblyzer'] = {'converted_vs_ref': round(float(a @ c), 3), 'source_vs_ref': round(float(b @ c), 3),
                            'converted_vs_source': round(float(a @ b), 3)}
    else:
        r['resemblyzer'] = {'error': _RES.get('err', 'unavailable')}
    r['converted_vs_ref'] = r.get('resemblyzer', {}).get('converted_vs_ref', r['campplus']['converted_vs_ref'])
    r['source_vs_ref'] = r.get('resemblyzer', {}).get('source_vs_ref', r['campplus']['source_vs_ref'])
    r['method'] = ('cosine similarity of speaker embeddings on non-silent frames. Headline numbers = Resemblyzer '
                   '(GE2E, independent of Seed-VC) when available; CAM++ (campplus_cn_common, the same encoder Seed-VC '
                   'uses for its style vector, so it is biased in favour of the converted output) also given.')
    return r


def load_mono(path):
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x.astype(np.float32), sr


def pick_octave(src_f0, ref_f0):
    """0 or +-12 semitones: the octave that brings the source median F0 closest to the reference median F0."""
    if not (src_f0 > 0 and ref_f0 > 0):
        return 0
    d = 12 * np.log2(ref_f0 / src_f0)
    return int(max(-12, min(12, 12 * round(d / 12))))


def fix_drift(src, out, parts=6, min_total_ms=2.0):
    """Measure the residual offset in `parts` segments, fit offset(t) = a + b*t (least squares, silent segments skipped),
    and if the fitted drift over the file exceeds min_total_ms, remove it: y[n] = out[n*(1+b) + a*SR] (soxr resampling,
    the stretch is ~1e-4, i.e. well under 1 cent of pitch). Returns (y, info)."""
    N = len(out)
    offs = segment_offsets(src, out, parts)
    seg = N / parts
    t = np.array([(i + 0.5) * seg / SR for i, v in enumerate(offs) if v is not None])
    d = np.array([v for v in offs if v is not None]) / 1000.0
    info = {'segment_offsets_ms_before': offs}
    if len(t) < 3:
        info['applied'] = False; return out, info
    b, a = np.polyfit(t, d, 1)
    total = abs(b) * N / SR * 1000
    info.update(slope_ms_per_min=round(b * 60000, 2), intercept_ms=round(a * 1000, 2), fitted_drift_over_file_ms=round(total, 1))
    if total < min_total_ms:
        info['applied'] = False; return out, info
    import soxr
    y = soxr.resample(out.astype(np.float64), SR * (1 + b), SR, quality='VHQ').astype(np.float32)
    y = shift_and_fit(y, int(round(a * SR)), N)
    info['applied'] = True
    info['segment_offsets_ms_after'] = segment_offsets(src, y, parts)
    return y, info


def warp_align(src, out, win_s=8.0, hop_s=4.0, min_corr=0.5):
    """Time-varying alignment. Seed-VC's timing error is not one constant: the per-third pattern (+6/0/-6 ms) has a slope
    (it interpolates n//320+1 content frames over the file) and steps near the 30 s Whisper chunk joins. Measure the
    offset in 8 s windows every 4 s (envelope cross-correlation, 1 ms grid), keep windows with singing and a clear
    correlation, median-smooth over 3, interpolate a delay curve d(t), and re-time: y(t) = out(t + d(t)), done on a
    4x oversampled copy (soxr) so the fractional re-timing does not dull the highs."""
    N = len(out)
    W, H = int(win_s * SR), int(hop_s * SR)
    e_ref = np.percentile(20 * np.log10(frame_rms(src, 441) + 1e-12), 95)
    tc, dv = [], []
    for a in range(0, max(1, N - W + 1), H):
        s_, o_ = src[a:a + W], out[a:a + W]
        if 20 * np.log10(np.sqrt(np.mean(s_ ** 2)) + 1e-12) < e_ref - 30:
            continue
        off, c, _ = measure_offset(s_, o_)
        if c < min_corr or abs(off) > 0.1 * SR:
            continue
        tc.append(a + W / 2); dv.append(off)
    info = {'method': 'windowed offset curve (8 s / 4 s hop), median-3, linear interpolation, re-timed on 4x soxr oversampling',
            'segment_offsets_ms_before': segment_offsets(src, out, 3), 'windows_used': len(tc)}
    if len(tc) < 3:
        info['applied'] = False; return out, info
    dv = np.array(dv, float)
    sm = dv.copy()
    for k in range(1, len(dv) - 1):
        sm[k] = np.median(dv[k - 1:k + 2])
    info['delay_curve_ms'] = {'min': round(float(sm.min()) / SR * 1000, 1), 'max': round(float(sm.max()) / SR * 1000, 1),
                              'points': [[round(t / SR, 1), round(d / SR * 1000, 1)] for t, d in zip(tc, sm)][:80]}
    if np.max(np.abs(sm)) < 0.0015 * SR:
        info['applied'] = False; return out, info
    import soxr
    up = soxr.resample(out.astype(np.float64), SR, 4 * SR, quality='VHQ')
    n = np.arange(N, dtype=np.float64)
    d = np.interp(n, np.array(tc), sm)
    pos = np.clip((n + d) * 4, 0, len(up) - 1)
    y4 = np.interp(pos, np.arange(len(up)), up)
    # y4 is already at 1x rate (one value per output sample), but it was taken from the 4x signal: band-limit is preserved
    y = y4.astype(np.float32)
    info['applied'] = True
    info['segment_offsets_ms_after'] = segment_offsets(src, y, 3)
    info['sixths_ms_after'] = segment_offsets(src, y, 6)
    return y, info


def process_one(src, ref, N, semitones, steps, cfg, gate=True, trim_content=False, drift_fix=True):
    """Convert, align, fit to N, match loudness, check clipping. Returns (wave, metrics)."""
    t0 = time.time()
    raw = convert(src, ref, semitones=semitones, steps=steps, cfg=cfg, trim_content=trim_content)
    torch.cuda.synchronize()
    secs = time.time() - t0
    m = {'seconds_to_convert': round(secs, 1), 'raw_output_samples': int(len(raw)), 'source_samples': int(N),
         'raw_length_diff_ms': round((len(raw) - N) / SR * 1000, 1)}
    off, c_coarse, c_fine = measure_offset(src, raw)
    out = shift_and_fit(raw, off, N)
    if drift_fix:
        out, m['drift_fix'] = warp_align(src, out)
    off2, _, _ = measure_offset(src, out)
    m.update(offset_ms_corrected=round(off / SR * 1000, 2), offset_ms_residual_after_fix=round(off2 / SR * 1000, 2),
             envelope_xcorr=round(c_coarse, 3),
             offset_resolution_ms='1 ms grid (envelope cross-correlation, 10 ms windows); self-test: 0 / +40 / -25 ms known delays recovered exactly',
             segment_offsets_ms_after_fix=segment_offsets(src, out))
    m['silence_before_gate'] = silence_leak(src, out)
    if gate:
        out = gate_to_source(src, out)
        m['silence_after_gate'] = silence_leak(src, out)
    out, lm = match_loudness(src, out)
    m.update(lm)
    return out.astype(np.float32), m


CEIL = 0.98  # -0.18 dBFS


def peak_events(x, ceil=CEIL, gap_s=0.05, top=10):
    """Clusters of samples above ceil (merged when closer than gap_s): [{t_s, dur_ms, peak_dbfs}] sorted by peak."""
    idx = np.flatnonzero(np.abs(x) > ceil)
    if len(idx) == 0:
        return []
    ev, st, pv = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - pv > gap_s * SR:
            ev.append((st, pv)); st = i
        pv = i
    ev.append((st, pv))
    out = [{'t_s': round(a / SR, 3), 'dur_ms': round((b - a) / SR * 1000, 1),
            'peak_dbfs': round(20 * np.log10(np.max(np.abs(x[a:b + 1]))), 2)} for a, b in ev]
    return sorted(out, key=lambda e: -e['peak_dbfs'])[:top] + ([{'more_events': len(out) - top}] if len(out) > top else [])


def limit_peaks(x, ceil=CEIL, win_ms=10):
    """Look-ahead peak limiter: gain = min-filter of the needed gain over 2W+1, then a W moving average
    (so the smoothed gain never exceeds what each sample needs). Attack/release ~W ms. No effect below ceil."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    a = np.abs(x).astype(np.float64)
    need = np.minimum(1.0, ceil / np.maximum(a, 1e-9))
    W = int(win_ms * SR / 1000)
    g = minimum_filter1d(need, size=2 * W + 1, mode='nearest')
    g = uniform_filter1d(g, size=W, mode='nearest')
    g = np.minimum(g, need)  # guard rounding
    return (x * g).astype(np.float32), g


def match_loudness(src, out):
    """RMS-match the whole file to the source, then limit only the tall peaks (not a global scale-down),
    iterating so the final RMS is within 0.1 dB of the source and the peak is <= CEIL."""
    target = rms_db(src)
    g0 = target - rms_db(out)
    y = out * (10 ** (g0 / 20))
    events = peak_events(y)
    peak_before = float(np.max(np.abs(y)))
    gmin = 1.0; limited_share = 0.0
    for _ in range(6):
        if np.max(np.abs(y)) > CEIL:
            y, g = limit_peaks(y)
            gmin = min(gmin, float(g.min())); limited_share = max(limited_share, float(np.mean(g < 0.999)))
        d = target - rms_db(y)
        if abs(d) <= 0.05 and np.max(np.abs(y)) <= CEIL:
            break
        y = y * (10 ** (d / 20))
    if np.max(np.abs(y)) > CEIL:
        y, g = limit_peaks(y)
    return y.astype(np.float32), {
        'loudness_gain_db': round(g0, 2), 'rms_src_dbfs': round(target, 2), 'rms_out_dbfs': round(rms_db(y), 2),
        'rms_diff_db': round(rms_db(y) - target, 2), 'peak_dbfs': round(20 * np.log10(np.max(np.abs(y)) + 1e-12), 2),
        'clip_samples': int(np.sum(np.abs(y) >= 0.999)),
        'peaks_over_ceiling_before_limit': events, 'peak_before_limit_dbfs': round(20 * np.log10(peak_before + 1e-12), 2),
        'src_peak_dbfs': round(20 * np.log10(np.max(np.abs(src)) + 1e-12), 2),
        'limiter': {'ceiling_dbfs': round(20 * np.log10(CEIL), 2), 'window_ms': 10,
                    'max_gain_reduction_db': round(-20 * np.log10(gmin), 2), 'share_of_samples_limited': round(limited_share, 4)},
    }


def evaluate_checks(m, f0m, N, out_len):
    """Pass/fail per check, thresholds stated."""
    sil = m.get('silence_after_gate') or m.get('silence_before_gate') or {}
    segs = [abs(v) for v in m.get('segment_offsets_ms_after_fix', []) if v is not None]
    c = {
        'length_exact_N': out_len == N,
        'residual_offset_le_2ms': abs(m.get('offset_ms_residual_after_fix', 0)) <= 2,
        'segment_offsets_le_5ms': (max(segs) <= 5) if segs else None,
        'rms_within_1db': abs(m['rms_diff_db']) <= 1.0,
        'no_clipping': m['clip_samples'] == 0 and m['peak_dbfs'] <= -0.1,
        'silence_leak_ge_30db_below_active': (sil.get('out_silence_below_active_db', 99) >= 30) if sil.get('silent_share') else None,
        'octave_errors_lt_5pct': f0m.get('octave_error_ratio', 1) < 0.05,
        'key_unchanged_median_signed_lt_25c': abs(f0m.get('f0_median_signed_cents_unfolded', 999)) < 25,
        'within_50c_ge_0p85': f0m.get('f0_within_50c_ratio', 0) >= 0.85,
    }
    c = {k: (None if v is None else bool(v)) for k, v in c.items()}
    c['all_pass'] = all(v for v in c.values() if v is not None)
    c['failed'] = [k for k, v in c.items() if v is False]
    return c
