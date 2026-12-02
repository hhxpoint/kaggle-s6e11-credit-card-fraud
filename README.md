# Kaggle Playground S6E11 · Predicting Credit Card Fraud — 完整方案与思考过程

> 一个诚实的 Kaggle 竞赛复盘：从 0.9456 的 GBDT 基线，到 0.9515 的 digit-key + GLM 残差提升 + 堆叠；
> 以及一个更重要的结论——**这个榜的公榜前 50 是"拟合公榜"的产物，不是模型能力**。赛后私榜全量核对验证了这一点。

| 指标 | 分数 | 名次 |
|---|---|---|
| Public LB | **0.95158** | 1,279 / 3,784（前 33.8%） |
| **Private LB** | **0.94860** | **727 / 3,769（前 19.3%）** |
| 本地 5-fold OOF | 0.9515 | — |
| 私榜前 50 门槛 | 0.94961 | 我们差 0.00101 |

**一句话结论**：公榜前 50 的门槛（提交时快照 0.95821，最终 0.95825） 从未在诚实模型的可达范围内（公开 SOTA ≈0.9523，宽池嵌套 CV ≈0.9525）；
赛后核对显示**公榜前 50 的私榜均值只有 0.94683，比我们低 0.00177**，公榜前 50 平均从 0.96061 跌到 0.94683（−0.01378），
而我们的诚实模型只跌 0.00298。诚实模型在私榜上比公榜**前进 552 名**。

---

## 1. 问题与数据

- 赛题：[`playground-series-s6e11`](https://www.kaggle.com/competitions/playground-series-s6e11)，二分类，指标 **ROC-AUC**。
- 数据：699,960 行训练 / 299,984 行测试，24 个特征，正例率 **1.6699%**。
- 特征：13 个数值（金额、时长、速度分、风险分、距离、账龄、年龄、余额、CVV 重试、24h 交易数、争议数、小时、星期），
  6 个布尔风控旗标，5 个类别（商户类别/卡组织/认证方式/渠道/设备）。
- 合成数据，源头是公开数据集 [`uditjain13/credit-card-fraud-detection-2026`](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)（2 万行，同 schema）。

详细 EDA 与泄漏排查见 [docs/01-problem-and-data.md](docs/01-problem-and-data.md)。

## 2. 核心结论（先看这个）

1. **信号弱且分散**：单特征最高 AUC 只有 0.749（`merchant_risk_score`），没有 id / 重复行 / 原始数据泄漏。
2. **决定性的特征是"十进制位"**：把浮点数按 `cent / integer / tens / tenths / leading1 / leading2 / length`
   拆成 42 个 digit key，加上 24 个原始值键，做交叉拟合目标编码 + one-hot，喂强 L2 逻辑回归——单模从 0.9456 跳到 0.9499。
3. **最强的单模是"GLM 残差提升"**：把 GLM 的 logit 作为 LightGBM 的 `init_score`，0.9506。
4. **堆叠在 0.9515 饱和**：98 个成员（含公开 OOF 库）做嵌套 CV，K=1 最好 0.95151，K=12 等权 0.95149，
   K=98 反而 0.95090；按家族平均 0.95125；LightGBM 非线性堆叠 0.94849（过拟合）。成员秩相关普遍 >0.99。
5. **公榜 60k 行、约 1000 正例，AUC 标准误 ≈±0.0048**：0.9515 与 0.9582 只差 1.4σ，单队可用运气解释；
   但 318 队同时 >0.957，只能由系统性公榜拟合解释。
6. **赛后私榜清算**：公榜前 50 私榜均值 0.94683（低于我们），前 200 名 0.94724（仍低于我们）。

## 3. 方法总览

```
                    ┌─ 66 键（24 原始 + 42 十进制位）── TargetEncoder(smooth=20, cv=5) ─ logit/标准化 ─┐
raw 24 features ────┤                                                                              ├─ L2 Logistic (C=0.01) ── 0.9499
                    └─ 66 键 one-hot (min_frequency=5) ─────────────────────────────────────────────┘

96 维 views = 24 raw + 24 值编码 + 6 cent 键 + 42 digit 编码
    ├─ L2 Logistic                                 0.9499
    ├─ LightGBM(init_score=GLM logit, 4 leaves)    0.9506  ← 我方最佳
    ├─ XGBoost(depth=3)                            0.9488（单折）
    └─ MLP(512-256-128, BN+SiLU+Dropout)           0.9461

最终提交 = 前 12 名成员 logit-rank 等权平均（5-fold OOF 0.9515）
```

## 4. 仓库结构

```
.
├── README.md
├── requirements.txt
├── docs/
│   ├── 01-problem-and-data.md        # 赛题、数据、EDA、泄漏排查
│   ├── 02-exploration-log.md         # 完整探索日志（含失败路径与决策依据）
│   ├── 03-features-digit-keys.md     # digit-key 定义、目标编码与交叉拟合细节
│   ├── 04-models-and-validation.md   # 模型、超参、5 折协议、消融
│   ├── 05-stacking.md                # 堆叠实验：LR / ridge / 家族 / LGB / 饱和分析
│   ├── 06-leaderboard-postmortem.md  # 公榜解剖 + 赛后私榜清算（含图）
│   └── 07-lessons-and-reuse.md       # 经验、可复用清单、下一届怎么做
├── code/                             # 14 个可运行脚本（相对路径，已通过编译检查）
├── results/                          # 指标表、榜单快照、分析输出
└── figures/                          # 报告用图（公榜分布、公私散点、跌幅、模型对比）
```

## 5. 快速开始

```bash
# 1) 依赖
pip install -r requirements.txt

# 2) 数据（需先接受比赛规则）
kaggle competitions download -c playground-series-s6e11 -p data
cd data && unzip playground-series-s6e11.zip && cd ..

# 3) 复现主流程（Windows / Linux 均可，脚本使用相对路径）
python code/eda.py                     # EDA 与单特征 AUC
python code/diag_id.py                 # id / 重复行泄漏排查
python code/diag_digits.py             # 十进制位信号分析
python code/run_views.py --tag vw1     # 96 维 views：GLM / GLM-boost LGBM / MLP（约 45 分钟，CPU+GPU）
python code/run_keyglm.py --tag kg     # 66 键 one-hot GLM（约 55 分钟）
python code/make_sub.py --K 12         # 生成 submission.csv
```

说明：
- 脚本默认从 `data/` 读数据、写 `preds/`；可用 `S6E11_DATA` / `S6E11_PREDS` 覆盖。
- 堆叠脚本会扫描 `ds2/ds3/ds4` 下的公开 OOF 库（见 §7 致谢）；没有这些目录时会自动只用自有模型，
  可用 `S6E11_OOF_LIBS="dir1;dir2"` 指定。
- `code/lb_view2.py`、`code/analyze_final.py` 用于赛后拉取私榜并做公私对照（需要 Kaggle 凭据）。

## 6. 主要结果

### 6.1 模型对比（5-fold OOF，同一 seed=42 划分）

| 模型 | 说明 | OOF AUC |
|---|---|---|
| `base1` | LightGBM + 手工交互特征 | 0.945583 |
| `mlp1` | 自写 MLP（分位变换 + one-hot） | 0.940701 |
| `vw1_glm` | 96 维 views 上的 L2 Logistic | 0.949927 |
| **`vw1_boost`** | **LightGBM + GLM logit init_score** | **0.950617** |
| `vw1_mlp` | 96 维 views 上的 MLP | 0.946070 |
| `kg_glm`（单折） | 66 键 one-hot + L2 GLM | 0.949186 |
| `kg_lgb`（单折） | 66 键 views 上的 LGBM | 0.949538 |
| 公开 17 模型栈 | LR 堆叠 | 0.951056 |
| 98 成员 ridge/等权 | 嵌套 CV | 0.951506（K=1）/ 0.951490（K=12） |
| **最终提交** | 前 12 名 logit-rank 等权 | **0.9515** |

### 6.2 公榜 vs 私榜

| 榜 | 分数 | 名次 |
|---|---|---|
| Public | 0.95158 | 1,279 / 3,784 |
| Private | 0.94860 | 727 / 3,769 |

赛后按公榜名次分组的私榜表现（同批队伍）：

| 公榜名次 | 队数 | 公榜均值 | 私榜均值 | 跌幅 |
|---|---|---|---|---|
| 1–50 | 49 | 0.96061 | 0.94683 | −0.01378 |
| 51–100 | 49 | 0.95815 | 0.94696 | −0.01119 |
| 101–200 | 99 | 0.95800 | 0.94724 | −0.01076 |
| 201–500 | 295 | 0.95689 | 0.94746 | −0.00944 |
| 501–1000 | 500 | 0.95355 | 0.94892 | −0.00462 |
| 1001–2000 | 996 | 0.95102 | 0.94780 | −0.00322 |
| 2001+ | 1780 | 0.92989 | 0.92607 | −0.00381 |
| **我们** | — | 0.95158 | **0.94860** | **−0.00298** |

<!-- project-chart:start -->

## Project Composition

<a href="assets/project-composition.svg"><img src="assets/project-composition.svg" alt="File type composition of hhxpoint/kaggle-s6e11-credit-card-fraud" width="100%"></a>

<sub>39 files by type · snapshot 2026-12-02</sub>
<!-- project-chart:end -->

## 7. 参考与致谢

本方案站在公开社区的肩膀上，明确标注来源：

- **digit-key 思路**：`denpugovkin/s6e11-scale-aware-digit-glm`（66 键定义、one-hot + logit-TE + C=0.01 的 GLM 配方）、
  `arizalfirdaus123/s6e11-digit-keys-target-encoding-open-oof`。
- **GLM 残差提升（init_score）**：`megayak` 的配方，经 `mathsonchain` 复盘文章传播。
- **公榜/私榜关系分析**：`asteriospanoras/s6e11-lb-0-95799-will-the-top-survive-private`、
  `rishabhbafnaiiitd/s6e11-beginner-to-sota-guide-lb-0-95798`（其阶梯图明确显示 0.95234 之后全是 Board Step）。
- **公开 OOF 库（堆叠成员，CC0/CC-BY）**：
  `mathsonchain/s6e11-fraud-oof-test-17-single-models`（17 个）、
  `wenimohamed/s6e11-diverse-bpe-realmlp-tabm-oof-pack`（7 个）、
  `goodpjw2008/s6e11-oof-bank`（70 个）。
- **数据**：`uditjain13/credit-card-fraud-detection-2026`。

## 8. 免责声明

- 本仓库不包含比赛原始数据与第三方 OOF 文件（体积/许可原因），请按 §5 自行下载。
- 最终提交是"自有模型 + 公开 OOF 库"的秩平均；自有模型的单独版本见 `results/submission_own.csv`
  以及 `code/make_sub.py --only_ours`。
- 没有做任何公榜拟合（public-board fitting）；所有结论均可由 `results/` 中的原始榜单数据复核。
