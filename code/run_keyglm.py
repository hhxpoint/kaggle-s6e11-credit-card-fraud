"""Faithful implementation of the 'key-GLM' approach for S6E11.

66 keys (24 raw value keys + 42 decimal/digit keys) -> target encodings (logit, scaled)
+ one-hot of keys -> L2 logistic regression (C=0.01).
Plus a LightGBM on 96 views (raw 24 + 24 value TEs + 6 cent keys + 42 digit TEs),
blended 0.8*tree + 0.2*glm.
"""
import argparse, json, os, sys, time, gc, warnings
import numpy as np, pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder, TargetEncoder
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

OUT = 'preds'
os.makedirs(OUT, exist_ok=True)
FLOATS = ['amount_usd', 'hours_since_last_txn', 'distance_from_home_km', 'account_balance_usd',
          'velocity_score', 'merchant_risk_score']
RAW = [c for c in pd.read_csv('data/train.csv', nrows=1).columns if c not in ('id', 'is_fraud')]


def digit_keys(frame):
    keys = {}
    for col in FLOATS:
        value = frame[col].to_numpy(dtype=np.float64)
        cents = np.rint(100 * value).astype(np.int64)
        integer = cents // 100
        length = np.ones(len(value), dtype=np.int64)
        positive = integer > 0
        length[positive] = np.floor(np.log10(integer[positive])).astype(int) + 1
        leading1 = np.zeros(len(value), dtype=np.int64)
        leading2 = leading1.copy()
        leading1[positive] = integer[positive] // 10 ** (length[positive] - 1)
        wide = length >= 2
        leading2[wide] = integer[wide] // 10 ** (length[wide] - 2)
        leading2[positive & ~wide] = leading1[positive & ~wide]
        for name, values in zip(["cent", "integer", "tens", "tenths", "leading1", "leading2", "length"],
                                [cents % 100, integer, cents // 1000, cents // 10, leading1, leading2, length]):
            keys[f"{col}__{name}"] = values
    return pd.DataFrame(keys, index=frame.index)


def make_key_frames(df):
    raw = df[RAW].copy()
    for c in raw.columns:
        if raw[c].dtype == bool:
            raw[c] = raw[c].astype(np.int8)
    return pd.concat([raw.reset_index(drop=True), digit_keys(df).reset_index(drop=True)], axis=1)


def encoded_views(frames, labels):
    """TargetEncoder fitted on frames[0] (fit rows), applied to all frames."""
    arrays = [np.empty((len(f), len(frames[0].columns)), dtype=np.float64) for f in frames]
    for j, col in enumerate(frames[0].columns):
        vals = [f[[col]] for f in frames]
        enc = TargetEncoder(target_type='binary', smooth=20.0, cv=5, shuffle=True, random_state=0)
        arrays[0][:, j] = enc.fit_transform(vals[0], labels).ravel()
        for k in (1, 2):
            arrays[k][:, j] = enc.transform(vals[k]).ravel()
    return [pd.DataFrame(a, columns=['te_' + c for c in frames[0].columns]) for a in arrays]


def probability_logits(values):
    p = np.clip(values, 1e-5, 1 - 1e-5)
    return np.log(p) - np.log1p(-p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--tag', default='kg1')
    ap.add_argument('--maxfolds', type=int, default=99)
    ap.add_argument('--C', type=float, default=0.01)
    ap.add_argument('--tree_weight', type=float, default=0.8)
    args = ap.parse_args()

    t0 = time.time()
    tr, te = common.load_raw()
    y = tr['is_fraud'].astype(int).values
    yy = y.astype(np.float64)
    folds = common.get_folds(y, args.folds, seed=42)

    oof_glm = np.zeros(len(tr)); oof_lgb = np.zeros(len(tr)); oof_bl = np.zeros(len(tr))
    tst_glm = np.zeros(len(te)); tst_lgb = np.zeros(len(te)); tst_bl = np.zeros(len(te))

    for fi, (itr, iva) in enumerate(folds[:args.maxfolds]):
        t1 = time.time()
        fit_df = tr.iloc[itr].reset_index(drop=True)
        val_df = tr.iloc[iva].reset_index(drop=True)
        frames = [fit_df, val_df, te]
        keys = [make_key_frames(f) for f in frames]
        print(f'fold {fi}: keys {keys[0].shape} ({time.time()-t1:.0f}s)', flush=True)

        # ---- target encodings of 66 keys
        tenc = encoded_views(keys, y[itr])
        logits = [probability_logits(v.to_numpy()) for v in tenc]
        sc = StandardScaler()
        logits[0] = sc.fit_transform(logits[0])
        logits[1] = sc.transform(logits[1])
        logits[2] = sc.transform(logits[2])
        print(f'  te {time.time()-t1:.0f}s', flush=True)

        # ---- one-hot of keys (min_frequency=5)
        ohe = OneHotEncoder(min_frequency=5, handle_unknown='infrequent_if_exist', sparse_output=True)
        Oh = [ohe.fit_transform(keys[0])]
        Oh.append(ohe.transform(keys[1])); Oh.append(ohe.transform(keys[2]))
        mats = [sp.hstack([Oh[j], sp.csr_matrix(logits[j].astype(np.float32))], format='csr') for j in range(3)]
        print(f'  onehot {mats[0].shape} nnz={mats[0].nnz/1e6:.1f}M ({time.time()-t1:.0f}s)', flush=True)

        glm = LogisticRegression(C=args.C, solver='lbfgs', max_iter=1000, tol=1e-6, random_state=42)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            glm.fit(mats[0], y[itr])
        oof_glm[iva] = glm.predict_proba(mats[1])[:, 1]
        tst_glm += glm.predict_proba(mats[2])[:, 1] / args.folds
        a_glm = roc_auc_score(y[iva], oof_glm[iva])
        print(f'  glm auc={a_glm:.6f} iters={int(glm.n_iter_[0])} ({time.time()-t1:.0f}s)', flush=True)
        del mats, Oh, glm
        gc.collect()

        # ---- tree views: raw 24 + 24 value TEs + 6 cent keys + 42 digit TEs
        views = []
        for j, f in enumerate(frames):
            raw = f[RAW].copy()
            for c in raw.columns:
                if raw[c].dtype == bool:
                    raw[c] = raw[c].astype(np.int8)
                elif raw[c].dtype == object:
                    raw[c] = raw[c].astype('category')
            cent = keys[j][[f'{c}__cent' for c in FLOATS]].reset_index(drop=True)
            v = pd.concat([raw.reset_index(drop=True), tenc[j].iloc[:, :24].reset_index(drop=True),
                           cent, tenc[j].iloc[:, 24:].reset_index(drop=True)], axis=1)
            views.append(v)

        params = dict(objective='binary', metric='auc', learning_rate=0.03, num_leaves=4,
                      min_child_samples=100, reg_lambda=1.0, subsample=0.8, subsample_freq=1,
                      colsample_bytree=0.5, random_state=42, n_jobs=14, verbosity=-1)
        dtr = lgb.Dataset(views[0], y[itr]); dva = lgb.Dataset(views[1], y[iva])
        m = lgb.train(params, dtr, 2400, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(0)])
        oof_lgb[iva] = m.predict(views[1], num_iteration=m.best_iteration)
        tst_lgb += m.predict(views[2], num_iteration=m.best_iteration) / args.folds
        a_lgb = roc_auc_score(y[iva], oof_lgb[iva])
        print(f'  lgb auc={a_lgb:.6f} iter={m.best_iteration} ({time.time()-t1:.0f}s)', flush=True)

        oof_bl[iva] = args.tree_weight * oof_lgb[iva] + (1 - args.tree_weight) * oof_glm[iva]

    # final blend of saved predictions (avoids recompute)
    oof_bl = args.tree_weight * oof_lgb + (1 - args.tree_weight) * oof_glm
    tst_bl = args.tree_weight * tst_lgb + (1 - args.tree_weight) * tst_glm
    for name, oof, tst in [('glm', oof_glm, tst_glm), ('lgb', oof_lgb, tst_lgb), ('bl', oof_bl, tst_bl)]:
        a = roc_auc_score(y, oof)
        print(f'== {args.tag} {name} OOF AUC={a:.6f}', flush=True)
        np.save(f'{OUT}/{args.tag}_{name}_oof.npy', oof)
        np.save(f'{OUT}/{args.tag}_{name}_test.npy', tst)
        json.dump({'tag': f'{args.tag}_{name}', 'auc': float(a)}, open(f'{OUT}/{args.tag}_{name}_meta.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
