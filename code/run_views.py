"""Per-fold 'views' pipeline: 96 features (raw + value TEs + cent keys + digit TEs).

Trains: GLM (views), LGBM boosted from GLM logit, XGB on views, MLP on views.
Saves OOF/test predictions for stacking.
"""
import argparse, json, os, sys, time, gc, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import xgboost as xgb
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from run_keyglm import digit_keys, make_key_frames, encoded_views, probability_logits, FLOATS

OUT = 'preds'
os.makedirs(OUT, exist_ok=True)
RAW = [c for c in pd.read_csv('data/train.csv', nrows=1).columns if c not in ('id', 'is_fraud')]
CATS = common.CATS
NUMCOLS = [c for c in RAW if c not in CATS]


def build_views(fit_df, val_df, te_df, y_fit):
    frames = [fit_df, val_df, te_df]
    keys = [make_key_frames(f) for f in frames]
    tenc = encoded_views(keys, y_fit)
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
    return views, tenc


class MLP(nn.Module):
    def __init__(self, d_in, hidden=(512, 256, 128), drop=0.15):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(drop)]
            d = h
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(Xa, ya, Xv, yv, Xt, seed, epochs=35, bs=4096, lr=1.5e-3):
    dev = 'cuda'
    torch.manual_seed(seed)
    model = MLP(Xa.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = int(np.ceil(len(Xa) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.15)
    lossf = nn.BCEWithLogitsLoss()
    Xa_t = torch.tensor(Xa, device=dev); ya_t = torch.tensor(ya, dtype=torch.float32, device=dev)
    Xv_t = torch.tensor(Xv, device=dev); Xt_t = torch.tensor(Xt, device=dev)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xa), device=dev)
        for i in range(steps):
            b = perm[i * bs:(i + 1) * bs]
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(Xa_t[b]), ya_t[b])
            loss.backward(); opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(Xv_t)).float().cpu().numpy()
        a = roc_auc_score(yv, pv)
        if a > best:
            best, best_state = a, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(Xv_t)).float().cpu().numpy()
        pt = torch.sigmoid(model(Xt_t)).float().cpu().numpy()
    return best, pv, pt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='vw1')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--maxfolds', type=int, default=99)
    ap.add_argument('--models', default='glm,boost,mlp')
    args = ap.parse_args()
    models = args.models.split(',')

    t0 = time.time()
    tr, te = common.load_raw()
    y = tr['is_fraud'].astype(int).values
    folds = common.get_folds(y, 5, seed=42)
    oof = {m: np.zeros(len(tr)) for m in models}
    tst = {m: np.zeros(len(te)) for m in models}

    for fi, (itr, iva) in enumerate(folds[:args.maxfolds]):
        t1 = time.time()
        views, tenc = build_views(tr.iloc[itr].reset_index(drop=True), tr.iloc[iva].reset_index(drop=True), te, y[itr])
        print(f'fold {fi} views {views[0].shape} ({time.time()-t1:.0f}s)', flush=True)
        ya, yv = y[itr], y[iva]

        # dense matrix for GLM/MLP: TE logits + cent + raw numerics + one-hot cats
        def dense(V, T):
            raw = V[RAW]
            num = raw[NUMCOLS].to_numpy(np.float32)
            boo = raw[common.BOOLS].to_numpy(np.float32)
            cats = np.column_stack([pd.Categorical(V[c]).codes for c in CATS]).astype(np.float32)
            te_log = np.clip(T.to_numpy(), 1e-5, 1 - 1e-5)
            te_log = np.log(te_log) - np.log1p(-te_log)
            cent = V[[f'{c}__cent' for c in FLOATS]].to_numpy(np.float32)
            return np.hstack([num, boo, cats, te_log.astype(np.float32), cent]).astype(np.float32)

        Da = dense(views[0], tenc[0]); Dv = dense(views[1], tenc[1]); Dt = dense(views[2], tenc[2])
        sc = StandardScaler()
        Da_s = sc.fit_transform(Da).astype(np.float32)
        Dv_s = sc.transform(Dv).astype(np.float32)
        Dt_s = sc.transform(Dt).astype(np.float32)

        if 'glm' in models:
            glm = LogisticRegression(C=0.05, max_iter=300, n_jobs=14)
            glm.fit(Da_s, ya)
            pv = glm.predict_proba(Dv_s)[:, 1]; pt = glm.predict_proba(Dt_s)[:, 1]
            oof['glm'][iva] = pv; tst['glm'] += pt / args.folds
            print(f'  glm auc={roc_auc_score(yv, pv):.6f} ({time.time()-t1:.0f}s)', flush=True)
        else:
            glm = LogisticRegression(C=0.05, max_iter=300, n_jobs=14).fit(Da_s, ya)
            pv = glm.predict_proba(Dv_s)[:, 1]; pt = glm.predict_proba(Dt_s)[:, 1]

        glm_logit_a = np.log(np.clip(glm.predict_proba(Da_s)[:, 1], 1e-6, 1 - 1e-6) / (1 - np.clip(glm.predict_proba(Da_s)[:, 1], 1e-6, 1 - 1e-6)))
        glm_logit_v = np.log(np.clip(pv, 1e-6, 1 - 1e-6) / (1 - np.clip(pv, 1e-6, 1 - 1e-6)))
        glm_logit_t = np.log(np.clip(pt, 1e-6, 1 - 1e-6) / (1 - np.clip(pt, 1e-6, 1 - 1e-6)))

        if 'boost' in models:
            params = dict(objective='binary', metric='auc', learning_rate=0.03, num_leaves=4,
                          min_child_samples=100, reg_lambda=1.0, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.5, n_jobs=14, verbosity=-1, seed=42)
            dtr = lgb.Dataset(views[0], ya, init_score=glm_logit_a)
            dva = lgb.Dataset(views[1], yv, init_score=glm_logit_v)
            m = lgb.train(params, dtr, 3000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(0)])
            ra = m.predict(views[1], num_iteration=m.best_iteration, raw_score=True) + glm_logit_v
            rt = m.predict(views[2], num_iteration=m.best_iteration, raw_score=True) + glm_logit_t
            pv2 = 1 / (1 + np.exp(-ra)); pt2 = 1 / (1 + np.exp(-rt))
            oof['boost'][iva] = pv2; tst['boost'] += pt2 / args.folds
            print(f'  boost auc={roc_auc_score(yv, pv2):.6f} iter={m.best_iteration} ({time.time()-t1:.0f}s)', flush=True)

        if 'xgb' in models:
            dtr = xgb.DMatrix(views[0], ya, enable_categorical=True)
            dva = xgb.DMatrix(views[1], yv, enable_categorical=True)
            dte = xgb.DMatrix(views[2], enable_categorical=True)
            params = dict(objective='binary:logistic', eval_metric='auc', eta=0.03, max_depth=3,
                          subsample=0.8, colsample_bytree=0.4, min_child_weight=50, reg_lambda=5.0,
                          nthread=14, tree_method='hist')
            xm = xgb.train(params, dtr, 3000, evals=[(dva, 'va')], early_stopping_rounds=150, verbose_eval=False)
            pv3 = xm.predict(dva, iteration_range=(0, xm.best_iteration + 1))
            pt3 = xm.predict(dte, iteration_range=(0, xm.best_iteration + 1))
            oof['xgb'][iva] = pv3; tst['xgb'] += pt3 / args.folds
            print(f'  xgb auc={roc_auc_score(yv, pv3):.6f} iter={xm.best_iteration} ({time.time()-t1:.0f}s)', flush=True)

        if 'mlp' in models:
            best, pv4, pt4 = train_mlp(Da_s, ya, Dv_s, yv, Dt_s, seed=100 + fi)
            oof['mlp'][iva] = pv4; tst['mlp'] += pt4 / args.folds
            print(f'  mlp auc={best:.6f} ({time.time()-t1:.0f}s)', flush=True)

        del Da, Dv, Dt, Da_s, Dv_s, Dt_s, views, tenc
        gc.collect(); torch.cuda.empty_cache()
        print(f'fold {fi} done ({time.time()-t1:.0f}s)', flush=True)

    for mo in models:
        a = roc_auc_score(y, oof[mo])
        print(f'== {args.tag} {mo} OOF AUC={a:.6f}', flush=True)
        np.save(f'{OUT}/{args.tag}_{mo}_oof.npy', oof[mo]); np.save(f'{OUT}/{args.tag}_{mo}_test.npy', tst[mo])
        json.dump({'tag': f'{args.tag}_{mo}', 'auc': float(a)}, open(f'{OUT}/{args.tag}_{mo}_meta.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

