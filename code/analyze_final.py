import json, glob, zipfile, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

rows = json.load(open('lb_view.json', encoding='utf-8'))
df = pd.DataFrame([{'teamId': r.get('teamId'), 'teamName': r.get('teamName'), 'score': float(r['score'])}
                   for r in rows if r.get('score')])
df = df.sort_values('score', ascending=False).reset_index(drop=True)
df['rank_view'] = np.arange(1, len(df) + 1)
print('view rows', len(df), 'max', df.score.max(), 'min', df.score.min())

# public leaderboard
z = zipfile.ZipFile(glob.glob('lbfinal/*.zip')[0])
pub = pd.read_csv(z.open(z.namelist()[0]))
pub = pub.rename(columns={'TeamId': 'teamId', 'Score': 'public', 'Rank': 'public_rank', 'TeamName': 'pub_name'})
print('public rows', len(pub), 'max', pub.public.max())

m = pub.merge(df, on='teamId', how='inner')
print('joined', len(m))
m['drop'] = m.public - m.score
print('mean drop', round(m['drop'].mean(), 5), 'median', round(m['drop'].median(), 5))
print('corr(public, private)', round(np.corrcoef(m.public, m.score)[0, 1], 4))

for lo, hi in [(1, 50), (51, 100), (101, 200), (201, 500), (501, 1000), (1001, 2000), (2001, 4000)]:
    s = m[(m.public_rank >= lo) & (m.public_rank <= hi)]
    if len(s):
        print(f'public rank {lo:>4}-{hi:<4} n={len(s):>4} mean public {s.public.mean():.5f} mean private {s.score.mean():.5f} drop {s["drop"].mean():+.5f}')

# top public teams
print('\nTop 15 public teams and their private scores:')
top = m.nsmallest(15, 'public_rank')[['public_rank', 'pub_name', 'public', 'score', 'rank_view']]
print(top.to_string(index=False))

# us
us = m[m.pub_name.str.lower() == 'pointgoat']
print('\nOUR ROW:')
print(us.to_string(index=False))
if len(us):
    pr = int(us.iloc[0]['rank_view'])
    print('our private rank (view):', pr, 'of', len(df), 'top pct', round(100 * pr / len(df), 2))
    print('score above us:', (df.score > us.iloc[0]['score']).sum())
print('\nTop 10 of view:')
print(df.head(10).to_string(index=False))
