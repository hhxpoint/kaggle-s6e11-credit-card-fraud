"""Shared data loading + feature engineering for Playground S6E11."""
import numpy as np, pandas as pd

BASE = 'data'
CATS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
BOOLS = ['is_foreign_transaction', 'is_new_merchant', 'used_vpn', 'ip_country_mismatch',
         'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']


def load_raw():
    tr = pd.read_csv(BASE + '/train.csv')
    te = pd.read_csv(BASE + '/test.csv')
    return tr, te


def fe(df, cat_codes=None):
    d = pd.DataFrame(index=df.index)
    # raw numerics
    for c in ['amount_usd', 'hours_since_last_txn', 'txn_count_last_24h', 'distance_from_home_km',
              'card_age_months', 'customer_age', 'account_balance_usd', 'cvv_retry_count',
              'velocity_score', 'time_of_day_hour', 'day_of_week', 'merchant_risk_score', 'prior_disputes']:
        d[c] = df[c].astype(np.float32)
    for c in BOOLS:
        d[c] = df[c].astype(np.int8)

    amt = df['amount_usd'].astype(np.float32)
    bal = df['account_balance_usd'].astype(np.float32)
    d['log_amount'] = np.log1p(amt)
    d['amount_over_balance'] = (amt / (bal + 1.0)).astype(np.float32)
    d['balance_after'] = (bal - amt).astype(np.float32)
    d['amount_vs_bal'] = (amt - bal).astype(np.float32)
    d['log_balance'] = np.log1p(bal)
    d['log_hours'] = np.log1p(df['hours_since_last_txn'].astype(np.float32))
    d['amount_per_txn24'] = (amt / (df['txn_count_last_24h'].astype(np.float32) + 1.0)).astype(np.float32)
    d['velocity_per_txn'] = (df['velocity_score'].astype(np.float32) / (df['txn_count_last_24h'].astype(np.float32) + 1.0)).astype(np.float32)
    d['risk_flags'] = df[BOOLS].astype(np.int8).sum(axis=1).astype(np.int8)
    d['risk_score_x_flags'] = (df['merchant_risk_score'].astype(np.float32) * (1 + d['risk_flags'])).astype(np.float32)
    d['risk_score_x_newmerch'] = (df['merchant_risk_score'].astype(np.float32) * (1 + df['is_new_merchant'].astype(np.int8))).astype(np.float32)
    d['velocity_x_flags'] = (df['velocity_score'].astype(np.float32) * (1 + d['risk_flags'])).astype(np.float32)
    d['cvv_x_risk'] = (df['cvv_retry_count'].astype(np.float32) * df['merchant_risk_score'].astype(np.float32))
    d['age_x_risk'] = (df['customer_age'].astype(np.float32) * df['merchant_risk_score'].astype(np.float32))
    d['dist_x_amt'] = (df['distance_from_home_km'].astype(np.float32) * np.log1p(amt))
    d['hour_sin'] = np.sin(2 * np.pi * df['time_of_day_hour'].astype(np.float32) / 24).astype(np.float32)
    d['hour_cos'] = np.cos(2 * np.pi * df['time_of_day_hour'].astype(np.float32) / 24).astype(np.float32)
    d['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'].astype(np.float32) / 7).astype(np.float32)
    d['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'].astype(np.float32) / 7).astype(np.float32)

    for c in CATS:
        if cat_codes is None:
            d[c] = df[c].astype('category')
        else:
            d[c] = pd.Categorical(df[c], categories=cat_codes[c])
    return d


def get_folds(y, n_splits=5, seed=2024):
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))
