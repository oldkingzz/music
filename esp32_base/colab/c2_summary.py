import json, os
R='/content/drive/MyDrive/duet_colab_run'
for song in ['frost_dreamers', 'makemi_scarborough_fair']:
    d=f'{R}/vocals_vc/{song}'; print('==', song, sorted(os.listdir(d)))
    if not os.path.exists(f'{d}/vc.json'): continue
    vc=json.load(open(f'{d}/vc.json')); print('all_checks_pass', vc.get('all_checks_pass'), 'src', vc.get('source_f0_hz'), 'notes', vc.get('notes'), 'full', [b['file'] for b in vc.get('full',[])], 'transposed', [b['file'] for b in vc.get('transposed',[])])
    for v in vc['voices']:
        c=v['checks']; f=v['f0_detail']; s=v['speaker_similarity']
        print(v['voice_id'], v['ref_sha1'][:12], 'k', v['octave_shift'], 'secs', v['seconds_to_convert'], 'off', v['offset_ms_corrected'], 'resid', c.get('offset_ms_residual_after_fix'), 'segs', c.get('segment_offsets_ms_after_fix'),
              '| cents', f.get('f0_median_abs_cents'), 'w50', f.get('f0_within_50c_ratio'), 'oct', f.get('octave_error_ratio'), 'signed', f.get('f0_median_signed_cents_unfolded'), 'vrec', f.get('voicing_recall'),
              '| rms', c['rms_diff_db'], 'peak', c['peak_dbfs'], 'peak_pre', c.get('peak_before_limit_dbfs'), 'src_peak', c.get('src_peak_dbfs'), 'lim', c.get('limiter'), 'clip', c['clip_samples'],
              '| sil', c.get('silence_after_gate'), '| sim res', s.get('resemblyzer'), 'cam', s['campplus'],
              '| raw_len_ms', c.get('raw_length_diff_ms'), '| range', v['range_check'], '| fails', v['checks_pass']['failed'], '| prov', v['provenance'][:30])
        print('   peaks', c.get('peaks_over_ceiling_before_limit'))
    print('previews', vc.get('previews'))
