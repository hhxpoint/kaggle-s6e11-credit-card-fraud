import pandas as pd, numpy as np, sys
sys.stdout.reconfigure(encoding='utf-8')

orig = pd.read_csv('data/credit_card_fraud_2026.csv')
tr = pd.read_csv('data/train.csv')
te = pd.read_csv('data/test.csv')
print('orig', orig.shape, 'fraud rate', orig.is_fraud.mean())
print('train', tr.shape, 'test', te.shape)
print(orig.dtypes.value_counts())
print(orig.describe().T.head(30).to_string())

feats = [c for c in orig.columns if c not in ('transaction_id', 'is_fraud')]
print('\nfeature set equal:', set(feats) == set(c for c in tr.columns if c not in ('id', 'is_fraud')))

# exact match of orig rows inside competition train
def keyify(df):
    d = df[feats].copy()
    for c in feats:
        if d[c].dtype == bool:
            d[c] = d[c].astype(int)
        elif d[c].dtype != object:
            d[c] = d[c].round(4)
    return d.astype(str).agg('|'.join, axis=1)

ko = keyify(orig)
kt = keyify(tr)
ke = keyify(te)
print('\norig rows matched in comp train:', ko.isin(set(kt)).sum(), '/', len(ko))
print('orig rows matched in comp test :', ko.isin(set(ke)).sum(), '/', len(ko))
print('comp train rows matched in orig:', kt.isin(set(ko)).sum(), '/', len(kt))
print('comp test  rows matched in orig:', ke.isin(set(ko)).sum(), '/', len(ke))

# label agreement on matched train rows
m = kt.isin(set(ko))
km = dict(zip(ko, orig.is_fraud))
if m.sum():
    lab = tr.loc[m, 'is_fraud'].map(lambda x: km.get(x, np.nan))
    print('label agreement on matched train rows:', (lab == tr.loc[m, 'is_fraud']).mean(), 'n=', m.sum())
