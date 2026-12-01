# 04 · 模型与验证协议

## 4.1 验证协议

- **折划分**：`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`，所有模型共用（OOF 可堆叠）。
- **主指标**：整份 OOF 的 ROC-AUC；同时看逐折 AUC 以判断稳定性。
- **决策规则**：任何 <0.001 的差异视为噪声，必须用嵌套 CV 或多 seed 复核后才采纳。
- **早停**：LightGBM/XGBoost 用验证折早停（patience 150）。这会让 OOF 略微乐观（约 0.0002），
  但所有模型口径一致，不影响相互比较；最终提交用的是同一口径选出的成员。
- **交叉拟合**：所有目标编码在 fit 折内部再做 5 折，验证/测试用 fit 折的完整映射。

逐折 AUC 的波动（以公开 `boost_j` 为例）：

| fold | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| AUC | 0.9500 | 0.9518 | 0.9560 | 0.9514 | 0.9460 |

跨度 0.010，主要来自每折仅约 2,300 个正例的抽样波动——**这也是为什么不能看单折差异下结论**。

## 4.2 模型清单

### 4.2.1 `base1`：手工特征 + LightGBM（0.945583）

43 维手工特征（风险旗标和、金额/余额比、log 变换、风险分×旗标、时间正余弦、velocity/笔数等）。

```python
params = dict(objective='binary', metric='auc', learning_rate=0.03, num_leaves=64,
              min_child_samples=100, feature_fraction=0.7, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=5.0, n_jobs=14, max_bin=255)
# 早停 200，平均 best_iter ≈ 383
```

### 4.2.2 `vw1_glm`：96 维 views 上的 L2 逻辑回归（0.949927）

```python
LogisticRegression(C=0.05, max_iter=300, n_jobs=14)
# 输入：数值(分位变换) + 布尔 + 类别码 + 66 个 logit-TE + 6 个 cent
```

### 4.2.3 `vw1_boost`：GLM 残差提升的 LightGBM（0.950617）★ 我方最佳

```python
params = dict(objective='binary', metric='auc', learning_rate=0.03, num_leaves=4,
              min_child_samples=100, reg_lambda=1.0, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.5, n_jobs=14, seed=42)

dtr = lgb.Dataset(views_train, y_train, init_score=glm_logit_train)
model = lgb.train(params, dtr, 3000, valid_sets=[dva], callbacks=[early_stopping(150)])

# 预测时必须把 offset 加回来
raw = model.predict(views_valid, raw_score=True) + glm_logit_valid
p   = 1 / (1 + np.exp(-raw))
```

要点：
- 树只有 **4 叶**、`min_child_samples=100`——残差提升只需要拟合 GLM 没解释的部分，**越浅越好**；
- `colsample_bytree=0.5` 防止树过度依赖某几个 TE 列；
- 单折 best_iter 约 500–1,300。

### 4.2.4 `vw1_mlp`：96 维 views 上的 MLP（0.946070）

```
输入(96) → Linear(512) → BatchNorm → SiLU → Dropout(0.15)
        → Linear(256) → BN → SiLU → Dropout
        → Linear(128) → BN → SiLU → Dropout
        → Linear(1)
优化：AdamW(lr=1.5e-3, wd=1e-4)，OneCycle(pct_start=0.15)，batch 4096，35 epoch
```

在 views 上 NN 仍不如 GLM/树（0.9461 vs 0.9499/0.9506），说明这份数据的**加性结构**更适合线性+浅树。

### 4.2.5 `kg_glm` / `kg_lgb`：66 键 one-hot + 强 L2 GLM（单折 0.9492 / 0.9495）

见 [03-features-digit-keys.md](03-features-digit-keys.md) §3.3.1。单折耗时：TE 76s、one-hot 50s、GLM 200s、LGB 310s。
完整 5 折约 55 分钟（本仓库保留了可运行脚本，本次因时间只跑了单折验证）。

### 4.2.6 XGBoost（单折 0.948802）

```python
params = dict(objective='binary:logistic', eval_metric='auc', eta=0.03, max_depth=3,
              subsample=0.8, colsample_bytree=0.4, min_child_weight=50, reg_lambda=5.0,
              tree_method='hist')
```
比同族 LGBM 弱约 0.0015 且训练慢 2 倍，未进入最终流程（在 `run_views.py --models` 中可选）。

## 4.3 结果汇总

| 模型 | 5-fold OOF | 相对 GLM |
|---|---|---|
| `base1`（手工特征 LGBM） | 0.945583 | −0.0043 |
| `mlp1`（原始特征 MLP） | 0.940701 | −0.0092 |
| `vw1_glm` | 0.949927 | — |
| **`vw1_boost`** | **0.950617** | **+0.0007** |
| `vw1_mlp` | 0.946070 | −0.0039 |
| 12 模型秩平均（提交） | 0.9515 | +0.0016 |

## 4.4 训练成本

| 步骤 | 单折 | 5 折 |
|---|---|---|
| views 构建（TE 66 列 × cv=5） | 55–85 s | 5–7 min |
| GLM（96 维） | 60 s | 5 min |
| GLM-boost LGBM | 100–200 s | 10–15 min |
| MLP（GPU 4060） | 150 s | 12 min |
| key-GLM（one-hot 52k 列） | 600 s | ~55 min |

环境：i7-13700H / 16 GB / RTX 4060 Laptop 8 GB；LightGBM 4.7、XGBoost 3.2、CatBoost 1.2、PyTorch 2.11。
