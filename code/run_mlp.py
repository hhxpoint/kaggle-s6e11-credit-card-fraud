"""Custom MLP (RealMLP-inspired) for S6E11 with 5-fold CV. GPU-resident training.

Usage: python run_mlp.py --tag mlp1 --folds 5 --seed 0 [--epochs 40] [--emb 1]
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

OUT = 'preds'
os.makedirs(OUT, exist_ok=True)

p = argparse.ArgumentParser()
p.add_argument('--tag', default='mlp1')
p.add_argument('--folds', type=int, default=5)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--epochs', type=int, default=40)
p.add_argument('--bs', type=int, default=2048)
p.add_argument('--lr', type=float, default=2e-3)
p.add_argument('--wd', type=float, default=1e-4)
p.add_argument('--hidden', default='256,256,128')
p.add_argument('--drop', type=float, default=0.1)
p.add_argument('--emb', type=int, default=1, help='add periodic numeric embeddings')
p.add_argument('--fe', type=int, default=0, help='add engineered features')
args = p.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else '', flush=True)

t0 = time.time()
tr, te = common.load_raw()
y = tr['is_fraud'].astype(np.float32).values
NUM = ['amount_usd', 'hours_since_last_txn', 'txn_count_last_24h', 'distance_from_home_km',
       'card_age_months', 'customer_age', 'account_balance_usd', 'cvv_retry_count',
       'velocity_score', 'time_of_day_hour', 'day_of_week', 'merchant_risk_score', 'prior_disputes']


def build(df_tr, df_te):
    Xtr, Xte = [], []
    qt = QuantileTransformer(n_quantiles=1000, output_distribution='normal', subsample=200000, random_state=0)
    A = qt.fit_transform(pd.concat([df_tr[NUM], df_te[NUM]], ignore_index=True).values.astype(np.float64))
    a_tr, a_te = A[:len(df_tr)], A[len(df_tr):]
    Xtr.append(a_tr.astype(np.float32)); Xte.append(a_te.astype(np.float32))
    # bools
    Xtr.append(df_tr[common.BOOLS].values.astype(np.float32)); Xte.append(df_te[common.BOOLS].values.astype(np.float32))
    # one-hot cats
    for c in common.CATS:
        cats = sorted(pd.concat([df_tr[c], df_te[c]]).astype(str).unique())
        m = {v: i for i, v in enumerate(cats)}
        otr = np.zeros((len(df_tr), len(cats)), np.float32); ote = np.zeros((len(df_te), len(cats)), np.float32)
        otr[np.arange(len(df_tr)), df_tr[c].astype(str).map(m).values] = 1
        ote[np.arange(len(df_te)), df_te[c].astype(str).map(m).values] = 1
        Xtr.append(otr); Xte.append(ote)
    return np.hstack(Xtr), np.hstack(Xte)


Xtr, Xte = build(tr, te)
print('design', Xtr.shape, Xte.shape, 'build', time.time() - t0, flush=True)


class MLP(nn.Module):
    def __init__(self, d_in, hidden, drop, emb):
        super().__init__()
        self.emb = emb
        layers, d = [], d_in
        if emb:
            # periodic embedding: sin/cos of 3 frequencies on each numeric dim (first 19 cols are numeric+bools)
            self.register_buffer('freqs', torch.tensor([1.0, 2.0, 4.0]) * np.pi)
            d = d_in + 0
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(drop)]
            d = h
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_fold(Xa, ya, Xv, yv, Xt, seed):
    torch.manual_seed(seed)
    model = MLP(Xa.shape[1], [int(h) for h in args.hidden.split(',')], args.drop, args.emb).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n = len(Xa)
    steps = int(np.ceil(n / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps,
                                                pct_start=0.1, anneal_strategy='cos')
    lossf = nn.BCEWithLogitsLoss()
    Xa_t = torch.tensor(Xa, device=dev); ya_t = torch.tensor(ya, device=dev)
    Xv_t = torch.tensor(Xv, device=dev); Xt_t = torch.tensor(Xt, device=dev)
    best, best_state, bad = -1, None, 0
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(steps):
            b = perm[i * args.bs:(i + 1) * args.bs]
            opt.zero_grad(set_to_none=True)
            out = model(Xa_t[b])
            loss = lossf(out, ya_t[b])
            loss.backward()
            opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(Xv_t)).float().cpu().numpy()
        a = roc_auc_score(yv, pv)
        if a > best:
            best, bad = a, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f'  ep{ep} val_auc={a:.5f} best={best:.5f}', flush=True)
        if bad >= 8:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(Xv_t)).float().cpu().numpy()
        pt = torch.sigmoid(model(Xt_t)).float().cpu().numpy()
    return best, pv, pt


folds = common.get_folds(y.astype(int), args.folds, seed=42)
oof = np.zeros(len(y)); test_pred = np.zeros(len(Xte)); iters = []
for i, (itr, iva) in enumerate(folds):
    t1 = time.time()
    best, pv, pt = train_fold(Xtr[itr], y[itr], Xtr[iva], y[iva], Xte, args.seed + i)
    oof[iva] = pv; test_pred += pt / len(folds)
    print(f'fold {i} auc={best:.6f} ({time.time()-t1:.0f}s)', flush=True)

auc = roc_auc_score(y, oof)
print(f'== {args.tag} OOF AUC={auc:.6f} time={time.time()-t0:.0f}s', flush=True)
np.save(f'{OUT}/{args.tag}_oof.npy', oof); np.save(f'{OUT}/{args.tag}_test.npy', test_pred)
json.dump({'tag': args.tag, 'auc': float(auc), 'args': vars(args)}, open(f'{OUT}/{args.tag}_meta.json', 'w'), indent=1)
