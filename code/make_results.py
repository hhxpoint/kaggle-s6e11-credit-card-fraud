"""Build result tables used by the report: public/private leaderboards, buckets, summary.

Inputs (not shipped in the repo):
  - lbfinal/*.zip                      : Kaggle public leaderboard download
  - lb_view.json                       : private leaderboard pulled via leaderboard/view (code/lb_view2.py)
Outputs (results/):
  - public_leaderboard.csv, private_leaderboard.csv, leaderboard_buckets.csv, summary.json
"""
import glob, json, os, sys, zipfile
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'results')
os.makedirs(RES, exist_ok=True)
OUR_TEAM_ID = 17483783


def load_public():
    zips = glob.glob(os.path.join(ROOT, 'lbfinal', '*.zip'))
    if not zips:
        return None
    z = zipfile.ZipFile(zips[0])
    df = pd.read_csv(z.open(z.namelist()[0]))
    return df.rename(columns={'TeamId': 'teamId', 'Score': 'public', 'Rank': 'public_rank',
                              'TeamName': 'team_name', 'SubmissionCount': 'submissions'})


def load_private():
    p = os.path.join(ROOT, 'lb_view.json')
    if not os.path.exists(p):
        return None
    rows = json.load(open(p, encoding='utf-8'))
    df = pd.DataFrame([{'teamId': r.get('teamId'), 'team_name': r.get('teamName'),
                        'private': float(r['score'])} for r in rows if r.get('score')])
    return df.sort_values('private', ascending=False).reset_index(drop=True)


def main():
    pub = load_public()
    priv = load_private()
    if pub is None or priv is None:
        print('missing leaderboard inputs; put lbfinal/*.zip and lb_view.json at the repo root')
        return
    pub.to_csv(os.path.join(RES, 'public_leaderboard.csv'), index=False)
    priv.to_csv(os.path.join(RES, 'private_leaderboard.csv'), index=False)
    priv['private_rank'] = np.arange(1, len(priv) + 1)

    m = pub.merge(priv, on='teamId', how='inner')
    m['drop'] = m.public - m.private
    buckets = [(1, 50), (51, 100), (101, 200), (201, 500), (501, 1000), (1001, 2000), (2001, 10**9)]
    rows = []
    for lo, hi in buckets:
        s = m[(m.public_rank >= lo) & (m.public_rank <= hi)]
        if len(s):
            label = f'{lo}-{hi}' if hi < 10**9 else f'{lo}+'
            rows.append({'public_rank_bucket': label, 'teams': len(s),
                         'public_mean': round(s.public.mean(), 5),
                         'private_mean': round(s.private.mean(), 5),
                         'drop_mean': round(s['drop'].mean(), 5)})
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'leaderboard_buckets.csv'), index=False)

    me = m[m.teamId == OUR_TEAM_ID].iloc[0]
    summary = {
        'teams_public': int(len(pub)),
        'teams_private': int(len(priv)),
        'public_score': float(me.public),
        'public_rank': int(me.public_rank),
        'private_score': float(me.private),
        'private_rank': int(me.private_rank),
        'private_rank_pct': round(100 * me.private_rank / len(priv), 2),
        'public_top50_score': float(np.sort(pub.public.values)[::-1][49]),
        'private_top50_score': float(priv.private.values[49]),
        'private_gap_to_top50': round(float(priv.private.values[49]) - float(me.private), 5),
        'corr_public_private': round(float(np.corrcoef(m.public, m.private)[0, 1]), 4),
        'mean_drop_public_top50': round(float(m[m.public_rank <= 50]['drop'].mean()), 5),
        'mean_drop_all': round(float(m['drop'].mean()), 5),
        'our_drop': round(float(me.public - me.private), 5),
    }
    json.dump(summary, open(os.path.join(RES, 'summary.json'), 'w', encoding='utf-8'), indent=2)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
