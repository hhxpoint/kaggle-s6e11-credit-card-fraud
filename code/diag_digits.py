import numpy as np, pandas as pd, sys
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding='utf-8')

tr = pd.read_csv('data/train.csv')
y = tr['is_fraud'].values
base = y.mean()
NUMS = ['amount_usd', 'hours_since_last_txn', 'txn_count_last_24h', 'distance_from_home_km',
        'card_age_months', 'customer_age', 'account_balance_usd', 'cvv_retry_count',
        'velocity_score', 'time_of_day_hour', 'day_of_week', 'merchant_risk_score', 'prior_disputes']

print(f'base rate {base:.5f}\n')
for c in NUMS:
    v = tr[c].values
    dec = 2 if c in ('amount_usd', 'hours_since_last_txn', 'distance_from_home_km', 'account_balance_usd') else 1
    iv = np.rint(v * (10 ** dec)).astype(np.int64)
    last = iv % 10
    g = pd.DataFrame({'y': y, 'd': last}).groupby('d')['y'].agg(['mean', 'count'])
    spread = g['mean'].max() - g['mean'].min()
    print(f'{c:28s} dec={dec} last-digit spread={spread:.4f}  min={g["mean"].min():.4f} max={g["mean"].max():.4f}')
    if spread > 0.004:
        print(g.round(4).to_string())

print('\n=== roundness / decimal count ===')
for c in ['amount_usd', 'hours_since_last_txn', 'distance_from_home_km', 'account_balance_usd', 'velocity_score']:
    s = tr[c].astype(str)
    ndec = s.str.split('.').str[1].fillna('').str.len()
    g = pd.DataFrame({'y': y, 'n': ndec}).groupby('n')['y'].agg(['mean', 'count'])
    print(f'-- {c}')
    print(g.round(4).to_string())

print('\n=== integer part target rate (amount) ===')
g = pd.DataFrame({'y': y, 'a': tr['amount_usd'].astype(int).clip(0, 50)}).groupby('a')['y'].agg(['mean', 'count'])
print(g.head(25).round(4).to_string())
