import json, os, subprocess
os.makedirs('/content/duet/batch_dry', exist_ok=True)
json.dump({'candidates': [{'id': 'zz_dry_dreamers', 'rank': 1, 'title': 'Dreamers', 'title_ascii': 'Dreamers', 'artist': 'Edith Frost',
  'language': 'en', 'singer_gender_guess': 'female', 'source_url': 'https://archive.org/details/csr027',
  'audio_url': 'https://archive.org/download/csr027/csr027_edith-frost_06_dreamers.mp3', 'license': 'CC BY-NC 1.0',
  'license_url': 'http://creativecommons.org/licenses/by-nc/1.0/', 'attribution': 'dry run'}]}, open('/content/duet/batch_dry/batch_candidates.json', 'w'))
subprocess.Popen('export C2B_DRY=1; (python3 /content/duet/c2b_sep.py zz_dry_dreamers && cd /content/duet/seed-vc && /content/duet/svenv/bin/python /content/duet/c2b_vc.py zz_dry_dreamers) > /content/duet/logs/c2b_dry.log 2>&1 &', shell=True)
print('dry launched')
