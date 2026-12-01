"""Family-level stacking: average within model family, then combine across families."""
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


def family_of(name):
    n = name.lower()
    if 'realmlp' in n: return 'realmlp'
    if 'tabm' in n: return 'tabm'
    if 'tabpfn' in n: return 'tabpfn'
    if 'cat' in n: return 'catboost'
    if 'xgb' in n or 'gbx' in n: return 'xgboost'
    if 'lgb' in n or '_gb' in n or n.endswith(':gb_bag5') or 'gb_' in n: return 'lgbm'
    if 'mlp' in n or 'gbn' in n: return 'mlp'
    if 'ebm' in n: return 'ebm'
    if 'glm' in n or 'logreg' in n: return 'glm'
    if 'bpe' in n: return 'bpe'
    if 'svm' in n or 'lr' in n: return 'linear'
    return 'other'


def load_all():
    models = {}
    for f in sorted(glob.glob(P + r'\*_oof.npy')):
        name = 'our:' + os.path.basename(f)[:-8]
        if any(e in name for e in EXCLUDE):
            continue
        tp = f.replace('_oof.npy', '_test.npy')
        if os.path.exists(tp):
            models[name] = (np.load(f), np.load(tp))
    for lib in LIBS:
        if not os.path.isdir(lib):
            continue
        for f in sorted(glob.glob(lib + r'\oof_*.npy')):
            name = 'pub:' + os.path.basename(f)[4:-4]
            tp = f.replace('oof_', 'test_')
            if os.path.exists(tp):
                models[name] = (np.load(f), np.load(tp))
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    tr, te = common.load_raw()
    y = tr['is_fraud'].astype(int).values
    folds = common.get_folds(y, 5, seed=42)
    models = load_all()
    aucs = {k: roc_auc_score(y, v[0]) for k, v in models.items()}
    fams = {}
    for k in models:
        fams.setdefault(family_of(k), []).append(k)
    print('families:')
    for f, ks in sorted(fams.items(), key=lambda kv: -max(aucs[k] for k in kv[1])):
        best = max(ks, key=lambda k: aucs[k])
        print(f'  {f:10s} n={len(ks):3d} best={aucs[best]:.6f} ({best})')

    # family score = mean logit-rank of members (optionally only members above threshold)
    fam_Z, fam_ZT, fam_best = {}, {}, {}
    for f, ks in fams.items():
        ks = [k for k in ks if aucs[k] > 0.94]
        if not ks:
            continue
        fam_Z[f] = np.mean([L(models[k][0]) for k in ks], axis=0)
        fam_ZT[f] = np.mean([L(models[k][1]) for k in ks], axis=0)
        fam_best[f] = roc_auc_score(y, fam_Z[f])
    order = sorted(fam_Z, key=lambda f: -fam_best[f])
    print('family averages:')
    for f in order:
        print(f'  {f:10s} {fam_best[f]:.6f}')

    Z = np.column_stack([fam_Z[f] for f in order])
    ZT = np.column_stack([fam_ZT[f] for f in order])
    print(f'equal family avg {roc_auc_score(y, Z.mean(1)):.6f}')
    best = None
    for K in range(1, len(order) + 1):
        Zk = Z[:, :K]
        a = roc_auc_score(y, Zk.mean(1))
        # nested ridge
        for lam in [10.0, 100.0]:
            oof = np.zeros(len(y))
            for itr, iva in folds:
                mu = Zk[itr].mean(0); yc = y[itr] - y[itr].mean()
                A = (Zk[itr] - mu).T @ (Zk[itr] - mu) + lam * np.eye(Zk.shape[1])
                w = np.linalg.solve(A, (Zk[itr] - mu).T @ yc)
                oof[iva] = (Zk[iva] - mu) @ w + y[itr].mean()
            ar = roc_auc_score(y, oof)
            if best is None or ar > best[0]:
                best = (ar, K, lam, 'ridge')
        if best is None or a > best[0]:
            best = (a, K, None, 'avg')
    print('best', best)
    ar, K, lam, kind = best
    Zk, ZTk = Z[:, :K], ZT[:, :K]
    if kind == 'avg':
        test = ZTk.mean(1)
    else:
        mu = Zk.mean(0); yc = y - y.mean()
        A = (Zk - mu).T @ (Zk - mu) + lam * np.eye(K)
        w = np.linalg.solve(A, (Zk - mu).T @ yc)
        test = (ZTk - mu) @ w + y.mean()
    if args.out:
        sub = pd.DataFrame({'id': te['id'].values, 'is_fraud': rank01(test)})
        sub.to_csv(args.out, index=False)
        print('wrote', args.out, sub.shape)


if __name__ == '__main__':
    main()
