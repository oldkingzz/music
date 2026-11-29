import json, subprocess
for r in json.load(open('/content/duet/refs_screen.json')):
    print(r['id'], r.get('error','')[:80], r.get('window'), r.get('active_ratio'), r.get('f0'), r.get('gap_floor_db'))
for u in ['https://ccmixter.org/content/snowflake/snowflake_-_In_Peace.flac','https://ccmixter.org/content/BoHeart/BoHeart_-_Wayfaring_Stranger.flac','http://ccmixter.org/content/BoHeart/BoHeart_-_Wayfaring_Stranger.flac']:
    print(subprocess.run(['curl','-sIL','--max-time','20','-A','Mozilla/5.0',u],capture_output=True,text=True).stdout[:400])
