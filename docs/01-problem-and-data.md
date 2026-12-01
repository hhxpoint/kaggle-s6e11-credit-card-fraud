# 01 · 赛题、数据与 EDA

## 1.1 赛题

| 项 | 值 |
|---|---|
| 比赛 | `playground-series-s6e11`（Kaggle Playground Series Season 6 Episode 11） |
| 标题 | Predicting Credit Card Fraud |
| 任务 | 二分类：预测 `is_fraud` |
| 指标 | ROC-AUC（提交值只比排序，不比校准） |
| 训练集 | 699,960 行 × 24 特征 + 标签 |
| 测试集 | 299,984 行 |
| 正例率 | 1.6699%（11,689 个正例） |
| 截止 | 2026-11-30 23:59 UTC |
| 规模 | 3,684 队（截止时）/ 3,784 队（最终公榜） |

## 1.2 特征字典

**数值（13）**

| 特征 | 含义 | 观察 |
|---|---|---|
| `amount_usd` | 交易金额（2 位小数） | 单特征 AUC 0.545 |
| `hours_since_last_txn` | 距上一笔交易小时数（2 位小数） | **反向**：AUC 0.432，越近越可疑 |
| `txn_count_last_24h` | 24h 内交易笔数 | 0–11，AUC 0.620 |
| `distance_from_home_km` | 距家距离（2 位小数） | AUC 0.504（单独几乎无用） |
| `card_age_months` | 卡龄（月） | AUC 0.502 |
| `customer_age` | 客户年龄 | AUC 0.625 |
| `account_balance_usd` | 账户余额（2 位小数） | AUC 0.506 |
| `cvv_retry_count` | CVV 重试次数 | 0–3，AUC 0.708 |
| `velocity_score` | 交易速度分（1 位小数） | AUC 0.711 |
| `time_of_day_hour` | 小时 | AUC 0.500 |
| `day_of_week` | 星期 | AUC 0.508 |
| `merchant_risk_score` | 商户风险分（1 位小数，0–100） | **最强单特征**，AUC 0.749 |
| `prior_disputes` | 历史争议数 | 0–4，AUC 0.532 |

**布尔（6）**：`is_foreign_transaction`(12.6% 正例)、`is_new_merchant`(4.7%)、`used_vpn`(6.5%)、
`ip_country_mismatch`(16.5%)、`billing_shipping_mismatch`(13.0%)、`is_ai_generated_scam_attempt`(15.2%)。
六个旗标叠加（`risk_flags`）是最有用的手工特征之一。

**类别（5）**：`merchant_category`(12 类)、`card_type`(5)、`auth_method`(5)、`channel`(5)、`device_type`(8)。

## 1.3 单特征 AUC 全表

```
merchant_risk_score            0.7489
velocity_score                 0.7108
cvv_retry_count                0.7081
is_new_merchant                0.6422
customer_age                   0.6247
txn_count_last_24h             0.6203
ip_country_mismatch            0.5730
is_foreign_transaction         0.5574
used_vpn                       0.5502
amount_usd                     0.5448
billing_shipping_mismatch      0.5446
prior_disputes                 0.5322
is_ai_generated_scam_attempt   0.5136
day_of_week                    0.5081
account_balance_usd            0.5063
distance_from_home_km          0.5039
card_age_months                0.5019
time_of_day_hour               0.4998
hours_since_last_txn           0.4318  (反向)
```

结论：**没有任何单点强特征**，AUC 0.9515 来自大量弱信号的组合；这决定了"深树暴力拟合"会过拟合，
而"因子化（每个键一个效应）+ 轻量交互"的结构更合适。

## 1.4 泄漏排查（全部为负）

| 假设 | 检验 | 结果 |
|---|---|---|
| id 顺序泄漏 | 按 id 分 20 档看正例率；id mod 2/3/5/7/10/100 | 全部在 0.0159–0.0175 波动，无结构 |
| id 邻域自相关 | lag 1/2/5/10/50/100/500 的标签相关 | −0.0013 ~ +0.0008，纯噪声 |
| 重复行 | 24 特征精确匹配 | train 内部 0 重复；test 命中 train 0 行 |
| 原始数据重叠 | 与 `credit_card_fraud_2026.csv` 精确匹配 | 双向 0 行 |
| 近邻泄漏 | 20k 原始行上做 1-NN（54 维秩归一化） | 1-NN 标签一致率 98.1%，但加权 kNN 打分 AUC 只有 **0.840**，远低于模型 |

近邻实验的细节：匹配距离中位数 4.32，最近 1% 距离 2.36；`pred_pos=0.0037` 远低于 `act_pos=0.0165`，
说明**合成行不是原始行的近似拷贝**，而是生成模型的新样本。这条线索被彻底排除。

## 1.5 原始数据集（2 万行）作为额外训练数据的价值

- 源数据：`uditjain13/credit-card-fraud-detection-2026`，20,000 行，正例率 1.695%，同 schema。
- 分布差异：合成集把部分长尾截断了（`distance_from_home_km` 原 0–216 → 合成 0–58；`account_balance` 12.7 万 → 10 万）。
- 把它当"教师"（先在 2 万行上训练，再迁移）或直接拼进训练集，公开复盘的 `lgb_teacher` CV 只有 **0.94628**，
  低于纯合成数据的 0.94689——**没有增益**，本方案未采用。

## 1.6 十进制位信号（digit signal）

数值特征都是定点小数（score 类 1 位、金额/时长类 2 位），末位数字带有生成过程的痕迹：

| 特征 | 末位数字正例率跨度 | 说明 |
|---|---|---|
| `velocity_score` | **0.0083** | 末位 0 → 1.10%；1/4/9 → 1.88%/1.93%/1.92% |
| `merchant_risk_score` | 0.0029 | 0 位偏低 |
| `hours_since_last_txn` | 0.0032 | 弱 |
| `amount_usd` | 0.0029 | 弱 |
| `distance_from_home_km` | 0.0030 | 弱 |

单独看很弱（0.0083 的跨度），但把 42 个 digit key 全部做目标编码后，它们合起来把 GLM 从 0.9434 推到 0.9503——
这是本赛题最大的"特征红利"。原因推测：生成器对连续量做了定点舍入，舍入模式与潜在欺诈强度相关，
而 digit key 把这种相关性变成了可学习的类别效应。

## 1.7 为什么 CV 的折间方差这么大

同一模型五折 AUC：0.9501 / 0.9516 / 0.9560 / 0.9514 / 0.9460（以 `boost_j` 为例）。
折 2 明显偏易、折 4 偏难，跨度 0.010。这不是模型不稳，而是**正例少（每折约 2,300 个）**导致的抽样波动。
因此本方案所有比较都用**同一套 seed=42 划分**，并用嵌套 CV 而不是单次 holdout 做决策。
