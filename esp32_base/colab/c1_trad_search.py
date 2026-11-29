# Runs on duet1: search Wikimedia Commons and Internet Archive for free-licensed recordings of traditional songs.
import json, subprocess, urllib.parse
def get(u):
    r = subprocess.run(['curl', '-s', '--max-time', '40', '-A', 'duet-research/0.1', u], capture_output=True, text=True)
    return json.loads(r.stdout)
API = 'https://commons.wikimedia.org/w/api.php?'
for q in ['Scarborough Fair', 'Greensleeves sung', 'Danny Boy', 'Londonderry Air', 'Amazing Grace sung', 'Shenandoah song',
          'Auld Lang Syne', '茉莉花', '送别', 'Mo Li Hua', 'folk song sung voice guitar']:
    u = API + urllib.parse.urlencode(dict(action='query', format='json', generator='search', gsrsearch=q + ' filetype:audio',
                                          gsrnamespace=6, gsrlimit=12, prop='imageinfo', iiprop='url|size|extmetadata|mediatype',
                                          iiextmetadatafilter='LicenseShortName|Artist|ImageDescription'))
    try:
        d = get(u)
    except Exception as e:
        print('ERR', q, e); continue
    print('== commons', q)
    for p in (d.get('query', {}).get('pages', {}) or {}).values():
        ii = p.get('imageinfo', [{}])[0]; em = ii.get('extmetadata', {})
        desc = (em.get('ImageDescription', {}).get('value', '') or '').replace('\n', ' ')[:90]
        print('  ', p['title'][:70], '|', em.get('LicenseShortName', {}).get('value'), '|', ii.get('size'), '|', desc)
for q in ['title:("scarborough fair") AND mediatype:audio', 'title:(greensleeves) AND mediatype:audio', 'title:("danny boy") AND mediatype:audio',
          'title:("amazing grace") AND mediatype:audio', 'title:(shenandoah) AND mediatype:audio', 'title:("auld lang syne") AND mediatype:audio']:
    u = 'https://archive.org/advancedsearch.php?' + urllib.parse.urlencode(
        {'q': q + ' AND licenseurl:*creativecommons*', 'fl[]': ['identifier', 'title', 'creator', 'licenseurl', 'downloads'], 'rows': 12,
         'sort[]': 'downloads desc', 'output': 'json'}, doseq=True)
    d = get(u)
    print('== IA', q, d['response']['numFound'])
    for x in d['response']['docs']:
        print('  ', x.get('identifier'), '|', str(x.get('title'))[:50], '|', str(x.get('creator'))[:30], '|', x.get('licenseurl'))
