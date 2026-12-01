"""Train LightGBM with CV; save OOF and test predictions.
Usage: python run_lgb.py --tag base1 --folds 5 [--params p.json] [--seed 42]
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

OUT = 'preds'
os.makedirs(OUT, exist_ok=True)

p = argparse.ArgumentParser()
p.add_argument('--tag', default='base1')
p.add_argument('--folds', type=int, default=5)
p.add_argument('--seed', type=int, default=42)
p.add_argument('--params', default='')
p.add_argument('--rounds', type=int, default=4000)
p.add_argument('--lr', type=float, default=0.03)
p.add_argument('--leaves', type=int, default=64)
p.add_argument('--minchild', type=int, default=100)
p.add_argument('--ff', type=float, default=0.7)
p.add_argument('--bf', type=float, default=0.8)
p.add_argument('--l2', type=float, default=5.0)
p.add_argument('--nthread', type=int, default=14)
p.add_argument('--full', action='store_true', help='use all data, no CV')
args = p.parse_args()

t0 = time.time()
tr, te = common.load_raw()
y = tr['is_fraud'].astype(int).values
cats = {c: sorted(tr[c].unique()) for c in common.CATS}
X = common.fe(tr, cat_codes=cats)
XT = common.fe(te, cat_codes=cats)
print('features', X.shape, 'test', XT.shape, flush=True)

params = dict(objective='binary', metric='auc', learning_rate=args.lr, num_leaves=args.leaves,
              min_child_samples=args.minchild, feature_fraction=args.ff, bagging_fraction=args.bf,
              bagging_freq=1, lambda_l2=args.l2, n_jobs=args.nthread, verbosity=-1, seed=args.seed,
              max_bin=255)
if args.params:
    params.update(json.load(open(args.params)))

folds = common.get_folds(y, args.folds, seed=args.seed)
oof = np.zeros(len(y))
test_pred = np.zeros(len(XT))
best_iters = []
for i, (itr, iva) in enumerate(folds):
    dtr = lgb.Dataset(X.iloc[itr], y[itr])
    dva = lgb.Dataset(X.iloc[iva], y[iva])
    m = lgb.train(params, dtr, num_boost_round=args.rounds, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(0)])
    oof[iva] = m.predict(X.iloc[iva], num_iteration=m.best_iteration)
    test_pred += m.predict(XT, num_iteration=m.best_iteration) / len(folds)
    a = roc_auc_score(y[iva], oof[iva])
    best_iters.append(m.best_iteration)
    print(f'fold {i} auc={a:.6f} best_iter={m.best_iteration} elapsed={time.time()-t0:.0f}s', flush=True)

auc = roc_auc_score(y, oof)
print(f'== {args.tag} OOF AUC={auc:.6f} mean_iter={np.mean(best_iters):.0f} time={time.time()-t0:.0f}s')
np.save(f'{OUT}/{args.tag}_oof.npy', oof)
np.save(f'{OUT}/{args.tag}_test.npy', test_pred)
json.dump({'tag': args.tag, 'auc': float(auc), 'params': {k: str(v) for k, v in params.items()},
           'best_iters': [int(b) for b in best_iters], 'folds': args.folds, 'seed': args.seed},
          open(f'{OUT}/{args.tag}_meta.json', 'w'), indent=1)
imp = pd.Series(m.feature_importance('gain'), index=X.columns).sort_values(ascending=False)
print(imp.head(25).round(0).to_string())
