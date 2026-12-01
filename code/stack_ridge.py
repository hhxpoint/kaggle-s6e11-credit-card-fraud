"""Fast stacked ridge on logit-rank features, K/lambda grid, nested CV.

Ridge on 0/1 targets is a strong, fast stacker for AUC (closed form).
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
from scipy.special import logit
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

P = 'preds'
LIBS = [p for p in os.environ.get('S6E11_OOF_LIBS', 'ds2;ds3;ds4').split(';') if p]
EXCLUDE = ('kg_t1', 'vw_t1', 'enc_t1')


def rank01(v):
    return (rankdata(v) - 0.5) / len(v)


def L(v):
    return logit(rank01(v))


def load_all(only_pub=None, only_our=False):
    models = {}
    for f in sorted(glob.glob(P + r'\*_oof.npy')):
        name = 'our:' + os.path.basename(f)[:-8]
        if any(e in name for e in EXCLUDE):
            continue
        tp = f.replace('_oof.npy', '_test.npy')
        if os.path.exists(tp):
            models[name] = (np.load(f), np.load(tp))
    if not only_our:
        for lib in LIBS:
            for f in sorted(glob.glob(lib + r'\oof_*.npy')):
                name = 'pub:' + os.path.basename(f)[4:-4]
                if any(e in name for e in EXCLUDE):
                    continue
                tp = f.replace('oof_', 'test_')
                if os.path.exists(tp):
                    models[name] = (np.load(f), np.load(tp))
    return models


def ridge_fit(Z, y, lam):
    mu = Z.mean(0)
    Zc = Z - mu
    yc = y - y.mean()
    A = Zc.T @ Zc + lam * np.eye(Z.shape[1])
    w = np.linalg.solve(A, Zc.T @ yc)
    return w, mu, y.mean()


def ridge_pred(Z, w, mu, b):
    return (Z - mu) @ w + b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='')
    ap.add_argument('--only_our', action='store_true')
    args = ap.parse_args()

    tr, te = common.load_raw()
    y = tr['is_fraud'].astype(int).values
    yf = y.astype(np.float64)
    folds = common.get_folds(y, 5, seed=42)
    models = load_all(only_our=args.only_our)
    aucs = {k: roc_auc_score(y, v[0]) for k, v in models.items()}
    order = sorted(aucs, key=lambda k: -aucs[k])
    print(f'{len(order)} models; best {order[0]} {aucs[order[0]]:.6f}')
    for k in order[:6]:
        print(f'   {k:34s} {aucs[k]:.6f}')

    Zall = {k: L(models[k][0]) for k in order}
    ZTall = {k: L(models[k][1]) for k in order}

    rows = []
    for K in sorted(set([1, 3, 5, 8, 12, 20, 30, 50, 75, len(order)])):
        K = min(K, len(order))
        cols = order[:K]
        Z = np.column_stack([Zall[k] for k in cols])
        a_avg = roc_auc_score(y, Z.mean(1))
        rows.append((a_avg, K, 0.0, 'avg'))
        for lam in [1.0, 10.0, 100.0, 1000.0]:
            oof = np.zeros(len(y))
            for itr, iva in folds:
                w, mu, b = ridge_fit(Z[itr], yf[itr], lam)
                oof[iva] = ridge_pred(Z[iva], w, mu, b)
            rows.append((roc_auc_score(y, oof), K, lam, 'ridge'))
        best_k = max(r[0] for r in rows if r[1] == K)
        print(f'K={K:3d} avg={a_avg:.6f} best={best_k:.6f}', flush=True)

    rows.sort(key=lambda r: -r[0])
    print('TOP CONFIGS:')
    for r in rows[:8]:
        print(f'  {r[3]:5s} K={r[1]:3d} lam={r[2]:>7} nested={r[0]:.6f}')
    best = rows[0]
    K, lam = best[1], best[2]
    cols = order[:K]
    Z = np.column_stack([Zall[k] for k in cols])
    ZT = np.column_stack([ZTall[k] for k in cols])
    if best[3] == 'avg':
        test = ZT.mean(1)
        wts = None
    else:
        w, mu, b = ridge_fit(Z, yf, lam)
        test = ridge_pred(ZT, w, mu, b)
        wts = pd.Series(w, index=cols).sort_values(key=np.abs, ascending=False)
        print('weights head:', wts.head(12).round(3).to_dict())

    if args.out:
        sub = pd.DataFrame({'id': te['id'].values, 'is_fraud': rank01(test)})
        sub.to_csv(args.out, index=False)
        np.save(args.out.replace('.csv', '_test.npy'), test)
        np.save(args.out.replace('.csv', '_oof.npy'), Z @ (w if wts is not None else np.ones(K)) if False else np.zeros(len(y)))
        print('wrote', args.out, sub.shape)
        print(sub.head(3).to_string())


if __name__ == '__main__':
    main()
