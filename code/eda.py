import pandas as pd, numpy as np, sys
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding='utf-8')

base = 'data'
tr = pd.read_csv(base + '/train.csv')
te = pd.read_csv(base + '/test.csv')
y = tr['is_fraud'].astype(int).values
print("shape", tr.shape, "pos rate", y.mean())

feats = [c for c in tr.columns if c not in ('id', 'is_fraud')]
num = [c for c in feats if tr[c].dtype != object]
cat = [c for c in feats if tr[c].dtype == object]
bool_cols = [c for c in feats if tr[c].dtype == bool]
print("num", len(num), "cat", len(cat), "bool", len(bool_cols))

print("\n=== univariate AUC ===")
rows = []
for c in num:
    v = tr[c].values.astype(float)
    m = ~np.isnan(v)
    if len(np.unique(v[m])) < 2:
        continue
    a = roc_auc_score(y[m], v[m])
    rows.append((c, a, len(np.unique(v[m])), v[m].min(), v[m].max()))
for c, a, nu, lo, hi in sorted(rows, key=lambda r: -abs(r[1] - 0.5)):
    print(f"{c:32s} auc={a:.4f} nunique={nu:>8} range=({lo:.2f},{hi:.2f})")

print("\n=== bool/cat target rates ===")
for c in bool_cols + cat:
    g = tr.groupby(c)['is_fraud'].agg(['mean', 'count'])
    g = g.sort_values('mean', ascending=False)
    print(f"-- {c}")
    print(g.head(12).to_string())

print("\n=== id vs target ===")
tr['idbin'] = pd.qcut(tr['id'], 20, labels=False)
print(tr.groupby('idbin')['is_fraud'].mean().round(5).to_string())

print("\n=== duplicates ===")
key = num + cat + bool_cols
trk = tr[key].astype(str).agg('|'.join, axis=1)
tek = te[key].astype(str).agg('|'.join, axis=1)
print("train dup rows (same feature vector):", trk.duplicated().sum())
print("test rows matching train rows:", tek.isin(set(trk)).sum(), "/", len(tek))
print("target mean among train dups:", tr.loc[trk.duplicated(keep=False), 'is_fraud'].mean())
