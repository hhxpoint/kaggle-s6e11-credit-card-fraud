"""Build the final submission: rank-average of the top-K models by OOF AUC."""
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


def load(only_ours=False):
    models = {}
    for f in sorted(glob.glob(P + r'\*_oof.npy')):
        name = 'our:' + os.path.basename(f)[:-8]
        if any(e in name for e in EXCLUDE):
            continue
        tp = f.replace('_oof.npy', '_test.npy')
        if os.path.exists(tp):
            models[name] = (np.load(f), np.load(tp))
    if not only_ours:
        for lib in LIBS:
            for f in sorted(glob.glob(lib + r'\oof_*.npy')):
                name = 'pub:' + os.path.basename(f)[4:-4]
                tp = f.replace('oof_', 'test_')
                if os.path.exists(tp):
                    models[name] = (np.load(f), np.load(tp))
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='submission.csv')
    ap.add_argument('--K', type=int, default=12)
    ap.add_argument('--only_ours', action='store_true')
    args = ap.parse_args()
    tr, te = common.load_raw()
    y = tr['is_fraud'].astype(int).values
    models = load(args.only_ours)
    aucs = {k: roc_auc_score(y, v[0]) for k, v in models.items()}
    order = sorted(aucs, key=lambda k: -aucs[k])[:args.K]
    print(f'blending {len(order)} models (K={args.K}, only_ours={args.only_ours}):')
    for k in order:
        print(f'  {k:34s} {aucs[k]:.6f}')
    Z = np.column_stack([rank01(models[k][1]) for k in order])
    oofZ = np.column_stack([rank01(models[k][0]) for k in order]).mean(1)
    print(f'OOF AUC of the same rank-average: {roc_auc_score(y, oofZ):.6f}')
    pred = Z.mean(1)
    sub = pd.DataFrame({'id': te['id'].values, 'is_fraud': pred})
    sub.to_csv(args.out, index=False)
    print('wrote', args.out, sub.shape, 'range', pred.min(), pred.max())


if __name__ == '__main__':
    main()
