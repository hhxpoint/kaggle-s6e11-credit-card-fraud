import json, os, subprocess, urllib.parse, sys, time
sys.stdout.reconfigure(encoding='utf-8')

k = json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))
BASE = "https://www.kaggle.com/api/v1/competitions/playground-series-s6e11/leaderboard/view"
AUTH = f"{k['username']}:{k['key']}"


def fetch(url):
    for i in range(4):
        p = subprocess.run(['curl.exe', '-s', '-m', '60', '-u', AUTH, '-H', 'Accept: application/json', url],
                           capture_output=True)
        out = p.stdout.decode('utf-8', 'replace')
        try:
            return json.loads(out)
        except Exception:
            time.sleep(2)
    raise RuntimeError('bad json: ' + out[:200])


rows, tok, pages = [], None, 0
while True:
    url = BASE + (f"?pageToken={urllib.parse.quote(tok, safe='')}" if tok else "")
    d = fetch(url)
    subs = d.get('submissions', [])
    rows.extend(subs)
    pages += 1
    tok = d.get('nextPageToken')
    if not tok or not subs or pages > 250:
        break
    if pages % 25 == 0:
        print('pages', pages, 'rows', len(rows), flush=True)

print('total rows', len(rows), 'pages', pages)
json.dump(rows, open('lb_view.json', 'w', encoding='utf-8'), ensure_ascii=False)
idx = [i for i, r in enumerate(rows) if (r.get('teamName') or '').lower() == 'pointgoat']
print('our index (0-based):', idx)
if idx:
    print('our row:', rows[idx[0]])
print('first row:', rows[0])
print('last row:', rows[-1])
scores = [float(r['score']) for r in rows if r.get('score')]
print('n scores', len(scores), 'max', max(scores), 'min', min(scores))

