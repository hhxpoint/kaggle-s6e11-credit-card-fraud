# 03 · 特征工程：digit-key、目标编码与视图矩阵

这一篇是本方案的核心。朴素特征只能到 0.9456，digit-key 目标编码把它推到 0.9499，GLM 残差提升到 0.9506。

## 3.1 66 个键的构造

### 3.1.1 24 个原始值键

把 24 个特征**原样当作类别键**——包括连续值。例如 `amount_usd=61.16` 就是一个类别，
目标编码会估计"金额恰好为 61.16 的交易"的欺诈率（并靠平滑向先验收缩）。

高基数键的规模（训练集）：

| 键 | 唯一值数 | 平均样本/值 |
|---|---|---|
| `account_balance_usd` | 43,317 | 16 |
| `amount_usd` | 13,387 | 52 |
| `distance_from_home_km` | 4,365 | 160 |
| `hours_since_last_txn` | 3,633 | 193 |
| `merchant_risk_score` | 950 | 737 |
| `velocity_score` | 666 | 1,051 |
| 其余 | ≤ 81 | ≥ 8,600 |

### 3.1.2 42 个十进制位键

对 6 个浮点列（`amount_usd`、`hours_since_last_txn`、`distance_from_home_km`、
`account_balance_usd`、`velocity_score`、`merchant_risk_score`），令 `cents = round(100*x)`：

| 键名 | 定义 | 含义 | 基数示例 |
|---|---|---|---|
| `cent` | `cents % 100` | 末两位小数 | 100 |
| `integer` | `cents // 100` | 整数部分 | 数千 |
| `tens` | `cents // 1000` | 整数部分的十位 | 数百 |
| `tenths` | `cents // 10` | 第一位小数 | 数千 |
| `leading1` | 整数首位数字 | 1–9 | 9 |
| `leading2` | 整数前两位 | 10–99 | 90 |
| `length` | 整数位数 | 1–4 | 4 |

6 列 × 7 键 = **42 个 digit 键**；加上 24 个原始值键 = **66 个键**。

实现（`code/run_keyglm.py`）：

```python
def digit_keys(frame):
    keys = {}
    for col in FLOATS:                      # 6 个浮点列
        value  = frame[col].to_numpy(np.float64)
        cents  = np.rint(100 * value).astype(np.int64)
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
        for name, values in zip(
            ["cent", "integer", "tens", "tenths", "leading1", "leading2", "length"],
            [cents % 100, integer, cents // 1000, cents // 10, leading1, leading2, length]):
            keys[f"{col}__{name}"] = values
    return pd.DataFrame(keys, index=frame.index)
```

### 3.1.3 为什么是这些位

- `cent`：直接对应"定点舍入的末两位"，是最强的 digit 信号来源（`velocity_score` 末位 0 的正例率 1.10% vs 1.9%）。
- `leading1/leading2/length`：**scale-aware**——12.34、123.40、1234.00 的首位都是 1，但它们的"量级"不同；
  用 `length` 做条件，就能把"同首位、不同量级"的样本分开，这是普通分箱做不到的。
- `tens/tenths`：提供比 `cent` 更粗的粒度，用于稳定估计。

## 3.2 目标编码：交叉拟合 + 平滑

```python
enc = TargetEncoder(target_type='binary', smooth=20.0, cv=5, shuffle=True, random_state=0)
te_fit  = enc.fit_transform(keys_fit,  y_fit)   # 训练折内部再 5 折交叉拟合
te_val  = enc.transform(keys_val)               # 用整个 fit 折的映射
te_test = enc.transform(keys_test)
```

**为什么必须交叉拟合**：高基数键（如 `amount_usd` 的 13k 个值）如果直接用自己的标签算编码，
模型会拿到"自己的标签"，CV 会虚高。`TargetEncoder(cv=5)` 保证训练行的编码来自**不含自己的其余 4 份**。

**平滑**：`smooth=20` 意味着
`te = (Σy + prior×20) / (n + 20)`；样本少的键向全局先验 0.0167 收缩。

## 3.3 两条建模路径

### 3.3.1 路径 A：one-hot + logit-TE 的强 L2 GLM（复现公开配方）

```python
logits = logit(clip(te, 1e-5, 1-1e-5)); logits = StandardScaler().fit_transform(logits)
Oh = OneHotEncoder(min_frequency=5, handle_unknown='infrequent_if_exist', sparse_output=True)
X  = sparse.hstack([Oh.fit_transform(keys_fit), sparse.csr_matrix(logits)])
glm = LogisticRegression(C=0.01, solver='lbfgs', max_iter=1000).fit(X, y)
```

- one-hot 部分：66 个键的**逐类别截距**（`min_frequency=5` 把稀有类别并入 infrequent 桶），
  单折约 **52,366 列**、7,390 万非零元；
- logit-TE 部分：66 个连续特征，提供跨键的线性组合；
- `C=0.01` 的强 L2 是配方的一部分——键很多，必须重收缩。

单折结果：**0.949186**（公开同配方 fold0 0.94961）。

### 3.3.2 路径 B：96 维 views（给树和 NN 用）

```
24 raw（类别转 category，布尔转 int8）
+ 24 值编码（logit）
+ 6 个 cent 键（原始整数，树可以直接切）
+ 42 个 digit 编码（logit）
= 96 列
```

树模型在这里能同时利用"原始数值的切分"和"digit 效应的查表"，比纯 one-hot 更适合做残差提升。

## 3.4 特征消融（单折 / 5 折，同一 seed=42）

| 特征集 | 模型 | AUC | 说明 |
|---|---|---|---|
| raw 24 | LGBM(255 leaves) | 0.9415 | 基线 |
| raw + 手工交互 | LGBM(64 leaves) | 0.9456 | 5 折 |
| 66 键 one-hot + logit-TE | L2 GLM | 0.9492 | 单折 |
| 96 views | L2 GLM | 0.9491 | 单折 |
| 96 views | LGBM + GLM init_score | **0.9503** | 单折 |
| 96 views | MLP | 0.9519 | 单折（折 2，偏易） |

## 3.5 试过但没用的特征

| 尝试 | 结果 | 原因 |
|---|---|---|
| 频次编码（value counts） | 与 TE 高度共线，无增益 | TE 已含样本量信息 |
| 数值分箱目标编码（32 分位） | 0.9419（逻辑回归） | 分箱丢失了 digit 信息 |
| 原始 2 万行数据的教师模型 | 0.9463 | 分布不同、信息量更低 |
| id 相关特征 | 无用 | 无泄漏（见 01） |
| 时间正余弦 | 中性 | 小时/星期本身几乎无信号 |
