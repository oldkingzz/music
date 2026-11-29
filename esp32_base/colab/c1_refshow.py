import json
for r in json.load(open('/content/duet/refs_screen.json')):
    f=r.get('f0') or {}
    print(r['id'], r.get('artist'), '| share full/win', r.get('vocal_energy_share_full'), r.get('vocal_energy_share_window'), '| win', r.get('window'), '| act', r.get('active_ratio'), '| voiced', f.get('voiced_frame_ratio'), '| f0 med/p10/p90', f.get('median_f0_hz'), f.get('f0_p10_hz'), f.get('f0_p90_hz'), '| gap', r.get('gap_floor_db'), '|', r.get('source_signal'), r.get('error','')[:100])
