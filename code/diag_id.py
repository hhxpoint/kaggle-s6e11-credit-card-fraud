import numpy as np, pandas as pd, sys
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding='utf-8')

tr = pd.read_csv('data/train.csv')
y = tr['is_fraud'].astype(int).values
n = len(y)

# 1) autocorrelation of target along id
print("=== target autocorrelation along id ===")
for k in [1, 2, 5, 10, 50, 100, 500]:
    a = y[:-k].astype(float)
    b = y[k:].astype(float)
    print(f"lag {k:>4}: corr={np.corrcoef(a, b)[0,1]:.5f}")

# rolling mean window 500 / 2000 and its AUC
s = pd.Series(y)
for w in [200, 1000, 5000]:
    rm = s.rolling(w, min_periods=1, center=True).mean()
    print(f"rolling{w} AUC={roc_auc_score(y, rm):.5f} std={rm.std():.5f}")

# 2) fraud rate by id mod small numbers (generator artifacts)
for m in [2, 3, 5, 7, 10, 100]:
    g = pd.DataFrame({'y': y, 'm': np.arange(n) % m}).groupby('m')['y'].mean()
    print(f"id mod {m}: min={g.min():.5f} max={g.max():.5f}")

# 3) categorical combo cardinality
cats = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
combo = tr[cats].astype(str).agg('|'.join, axis=1)
print("unique cat combos:", combo.nunique(), "mean rows per combo:", len(tr)/combo.nunique())
g = tr.groupby(combo)['is_fraud'].agg(['mean', 'count'])
print("combo rate std:", g['mean'].std(), "min/max:", g['mean'].min(), g['mean'].max())

# 4) target rate by rounded feature values to spot step functions
for c in ['merchant_risk_score', 'velocity_score', 'amount_usd', 'hours_since_last_txn']:
    v = tr[c]
    print(f"{c}: n_unique={v.nunique()}, min={v.min()}, max={v.max()}, decimals sample={v.head(5).tolist()}")
