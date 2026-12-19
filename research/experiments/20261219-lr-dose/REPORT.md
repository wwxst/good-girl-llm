# P0c：预算归一化学习率剂量探针报告

- 实验 ID：`20261219-lr-dose`
- 预注册：[`PROTOCOL.md`](PROTOCOL.md)（2026-12-19，提交 `1221a78`；运行前写入，未因结果改判据）
- 状态：完成；结论等级 **R（有边界）**——单语料、两规模、固定 `lr0_ref`、3 种子、字符 GRU
- 运行：单次运行，`exit_code=0`，`wall_sec_total=1515.3 s`（约 25.3 分钟）；无中断
- 环境：Python 3.14.7、torch 2.13.0+cpu、16 线程、CPU
- 原始数据：[`raw.json`](raw.json)；checkpoint：[`checkpoint.json`](checkpoint.json)（18/18 cell，签名与 `raw.json` 的 data/env/config/source 一致）；自动汇总：[`ANALYSIS.md`](ANALYSIS.md)；分析脚本：[`analyze.py`](analyze.py)

## 1. 问题

P0b（[`../20261219-online-collapse/REPORT.md`](../20261219-online-collapse/REPORT.md)，R）在固定 `lr0=3e-3`、无 val 调参下发现：梯度裁剪、余弦衰减、近期回放三种单因素规则都没有把 M=16 纯在线恢复到 M=4 水平（`H_none`）；其中余弦衰减是最强部分缓解（M=16 两档 3/3 种子改善 +0.4236 / +0.7758 bpc），但 M=16 仍差于 M=4，且 M=4 时衰减本身变差。

固定 `lr0` 时，总学习率剂量（`Σ lr_s`，即所有更新步学习率之和）随 M 线性增长：以 M=4 baseline 总剂量 `D = lr0·194·4` 为单位，M=4/8/16 的 baseline 总剂量为 1D/2D/4D；P0b `decay` 臂的总剂量为 0.55D/1.1D/2.2D，仍随 M 线性增长。本实验只回答：

> 在完全沿用 P0/P0b 数据、模型、评估与总 FLOPs 口径下，把总学习率剂量归一化到与 M 无关（`lr ∝ 1/M`），能否把 medium/large 的 M=16 纯在线恢复到 M=4 baseline 水平？

预注册假设：

- **H_dose_const**：`lr_s = lr0·(M_ref/M)` 常数、总剂量恒为 1D，可恢复高预算表现。
- **H_dose_cos**：峰值 `lr` 按 `1/M` 缩放叠加余弦（峰值→10% 峰值）、总剂量恒约 0.55D，可恢复高预算表现。
- **H_shape**（次要，描述性）：相同峰值 `lr` 下余弦臂在 M=16 是否优于常数臂；两臂总剂量不同（0.55D vs 1D），不作干净形状归因。
- **H_none**：两个剂量臂都没有达到绝对恢复；则总 lr 剂量不是充分解释。

## 2. 方法

### 2.1 数据与划分（与 P0/P0b 完全一致）

- 语料：`model-lab/examples/foundation/pretraining.txt`，100,175 字符、2,472 字符词表、507 个非空段落，sha256 `dd0f23a88e2cae217e9c2471ba9fe6db8a0e6ac66c3cd7dc1f5c4c298508a1a9`。
- 同分布划分：`split_seed=20261218`，70%/15%/15% → train/val/test = 72,529 / 15,176 / 12,465 字符。
- 非重叠 64 字符块（块内目标右移 1，每块重置 GRU 隐状态）：train 1,133 / val 237 / test 194 块；测试目标字符 `T=12,416`；uniform bpc = `log2(2472)=11.2715`。
- 只使用同分布 test；不使用 topic-shift；不使用 val 调参。

### 2.2 模型与预算

- `CharGRU`：`Embedding(V,E) → GRU(E,H) → Linear(H,V)`。
  - medium：`(E,H)=(24,64)`，237,288 参数。
  - large：`(E,H)=(32,128)`，460,200 参数。
- 初始化种子 `{0,1,2}`；`torch.manual_seed(seed)` 后构造模型，与 P0/P0b 相同。
- 预算 `M ∈ {4,8,16}`；每块执行 M 个 AdamW 更新步，目标更新字符步 `M·T`。M=4 为锚点，M=8 为过渡，M=16 为主判定端点。
- 固定参考学习率 `lr0_ref=3e-3`（沿用 P0 在 medium/large 的 M=4/8/16 经 val 选出的 Pure online 学习率）；本轮**不做任何 val/test 超参搜索**。
- 线程数固定 16（P0/P0b 数值路径；16 线程下 baseline 逐位复现 P0/P0b）。

### 2.3 三个臂（单因素剂量改动，按 seed 配对）

令 `S = 194·M` 为总更新步数，`s=0..S-1` 为全局步，`M_ref=4`，`D = lr0_ref·194·M_ref`。

1. **`baseline`**：完全复制 P0/P0b `online_stream_gru`，所有步 `lr_s = lr0_ref`。总剂量 1D/2D/4D（M=4/8/16）。该臂同时是复现门。
2. **`dose_const`**：所有步 `lr_s = lr0_ref·(M_ref/M)`，常数日程。M=4/8/16 的 `lr` 为 3e-3 / 1.5e-3 / 7.5e-4；总剂量恒为 1D。M=4 与 baseline 完全相同。
3. **`dose_cos`**：`lr_s = lr0_ref·(M_ref/M)·g(s)`，`g(s) = 0.1 + 0.9·0.5·(1 + cos(π·s/(S−1)))`。峰值 3e-3 / 1.5e-3 / 7.5e-4，末步为峰值的 10%；总剂量恒约 0.55D。M=4 与 P0b `decay` 逐位相同（实现门）。

三臂模型 FLOPs 完全相同；学习率调度只改标量。每块总梯度步数仍为 M，每步处理一个 64 字符块。

### 2.4 评估与总 FLOPs 记账

- Prequential：按 test 块顺序 i=0..193，先对当前块计算预测 loss（`step=0` 更新前）并计入 bpc，再对该块执行更新；bpc = 块平均 cross-entropy / ln2，测试字符 194×64=12,416。
- 按 P0/P0b 口径（解析估计，1 MAC = 2 FLOPs；每字符一次前向+反向 `6N`；不计采样/内存/标量 Python 开销）：三臂均为 `6N·M·T` FLOPs。
- 无 val 搜索开销；无单独冻结评估前向（在线计分用第 0 步前向已计入）。
- 记录墙钟；FLOPs 不做 profiler 校准。

## 3. 健全性与复现门

自动检查：18 个 cell、54 个 run；FLOPs 公式/均值/剂量比错误 0。剂量比如下表（逐 run 精确为 1/2/4、1、0.55；`dose_cos` 离散余弦和恰为 0.55）：

| scale | M | baseline | dose_const | dose_cos |
|---|---:|---:|---:|---:|
| medium | 4 | 1.0000 | 1.0000 | 0.5500 |
| medium | 8 | 2.0000 | 1.0000 | 0.5500 |
| medium | 16 | 4.0000 | 1.0000 | 0.5500 |
| large | 4 | 1.0000 | 1.0000 | 0.5500 |
| large | 8 | 2.0000 | 1.0000 | 0.5500 |
| large | 16 | 4.0000 | 1.0000 | 0.5500 |

### 3.1 复现门 1：baseline vs P0b baseline（容差 0.005 bpc）

| scale | M | P0b baseline | P0c baseline | diff | 判定 |
|---|---:|---:|---:|---:|---|
| medium | 4 | 8.8855 | 8.8855 | +0.00000 | PASS |
| medium | 8 | 8.9656 | 8.9656 | +0.00000 | PASS |
| medium | 16 | 9.9198 | 9.9198 | +0.00000 | PASS |
| large | 4 | 8.7993 | 8.7993 | +0.00000 | PASS |
| large | 8 | 9.4295 | 9.4295 | +0.00000 | PASS |
| large | 16 | 10.9214 | 10.9214 | +0.00000 | PASS |

**复现门 1 PASS（6/6）**。

### 3.2 实现门 2：dose_cos M=4 vs P0b decay M=4（容差 0.005 bpc）

| scale | P0b decay M=4 | P0c dose_cos M=4 | diff | 判定 |
|---|---:|---:|---:|---|
| medium | 8.9864 | 8.9864 | +0.00000 | PASS |
| large | 8.8270 | 8.8270 | +0.00000 | PASS |

**实现门 2 PASS（2/2）**。两道门均逐位一致（最大绝对差 0），说明新臂实现与 P0b 一致、数值路径可确定性复现。

## 4. 主结果

### 4.1 测试 bpc（3 种子均值±总体标准差）

| scale | M | baseline | dose_const | dose_cos |
|---|---:|---:|---:|---:|
| medium | 4 | 8.8855±0.0114 | 8.8855±0.0114 | 8.9864±0.0103 |
| medium | 8 | 8.9656±0.0120 | **8.7767±0.0113** | 8.8879±0.0065 |
| medium | 16 | 9.9198±0.0193 | **8.7177±0.0120** | 8.8426±0.0053 |
| large | 4 | **8.7993±0.0165** | **8.7993±0.0165** | 8.8270±0.0177 |
| large | 8 | 9.4295±0.0144 | 8.7433±0.0052 | **8.7410±0.0024** |
| large | 16 | 10.9214±0.0511 | 8.7672±0.0132 | **8.7346±0.0128** |

粗体为同 `(scale, M)` 三臂中最好（M=4 的 baseline 与 dose_const 完全相同，同为最好）。

### 4.2 预注册主判据（M=16 主端点）

`Δ16 = baseline(M16) 均值 − 剂量臂(M16) 均值`，正数表示剂量臂更好。相对恢复（P0b 兼容）：`Δ16 ≥ 0.2`、3/3 配对 seed 改善、剂量臂 M16 ≤ 剂量臂 M4；绝对恢复：相对恢复且剂量臂 M16 ≤ baseline M4。

| scale | arm | baseline M16 | dose M16 | Δ16 | seeds 改善 | dose M4 | M16≤M4 | M16≤baseline M4 | 状态 |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| medium | dose_const | 9.9198 | 8.7177 | +1.2020 | 3/3 | 8.8855 | 是 | 是 | **ABSOLUTE-RECOVERY** |
| medium | dose_cos | 9.9198 | 8.8426 | +1.0772 | 3/3 | 8.9864 | 是 | 是 | **ABSOLUTE-RECOVERY** |
| large | dose_const | 10.9214 | 8.7672 | +2.1542 | 3/3 | 8.7993 | 是 | 是 | **ABSOLUTE-RECOVERY** |
| large | dose_cos | 10.9214 | 8.7346 | +2.1868 | 3/3 | 8.8270 | 是 | 是 | **ABSOLUTE-RECOVERY** |

- `dose_const`：medium 与 large **都**达到 `ABSOLUTE-RECOVERY`（两档支持）→ **H_dose_const 支持**。
- `dose_cos`：medium 与 large **都**达到 `ABSOLUTE-RECOVERY`（两档支持）→ **H_dose_cos 支持**。
- 两臂任一档都有绝对恢复 → **H_none 不成立**。
- 相对恢复（P0b 兼容）也 4/4 成立；绝对锚点使结论更强。

### 4.3 主结果要点

- baseline 的 M=16 崩溃在 P0c 中逐位复现（medium 9.9198、large 10.9214）。
- 剂量归一化消除了高预算崩溃，并且高预算略优于 M=4：
  - `dose_const`：medium M4→M8→M16 = 8.8855→8.7767→8.7177；large = 8.7993→8.7433→8.7672（M16 略高于 M8，但优于 M4）。
  - `dose_cos`：medium = 8.9864→8.8879→8.8426；large = 8.8270→8.7410→8.7346。
- 全场最好 P0c 条件：**8.7177 bpc（medium，dose_const，M=16）@ 282.83G**；large 最好 **8.7346 bpc（dose_cos，M=16）@ 548.53G**。二者均优于各自 baseline M4（8.8855 / 8.7993）。

## 5. 次要结果

### 5.1 M=8 与 M=16 的配对改善（vs baseline）

| scale | arm | Δ8 | seeds 改善 M8 | Δ16 | seeds 改善 M16 |
|---|---|---:|---:|---:|---:|
| medium | dose_const | +0.1890 | 3/3 | +1.2020 | 3/3 |
| medium | dose_cos | +0.0777 | 3/3 | +1.0772 | 3/3 |
| large | dose_const | +0.6862 | 3/3 | +2.1542 | 3/3 |
| large | dose_cos | +0.6885 | 3/3 | +2.1868 | 3/3 |

两剂量臂在 M=8 也全部 3/3 种子优于 baseline；large 的 Δ8 较大，因为 baseline 在 M=8 已明显退化（9.4295）。

### 5.2 剂量-反应（各臂 mean bpc vs M）

- baseline：medium 8.8855→8.9656→9.9198；large 8.7993→9.4295→10.9214（随 M 恶化）。
- dose_const：medium 8.8855→8.7767→8.7177（随 M 改善）；large 8.7993→8.7433→8.7672（M8、M16 均优于 M4）。
- dose_cos：medium 8.9864→8.8879→8.8426（随 M 改善）；large 8.8270→8.7410→8.7346（随 M 改善）。

剂量归一化后，M=8/16 不再崩溃；M=16 的剂量臂均不差于（且实际优于）M=4 baseline。

### 5.3 dose_cos vs dose_const（描述性；同峰值 lr，总剂量 0.55D vs 1D）

| scale | M | dose_const | dose_cos | const − cos（正=cos 更好） | seeds cos 更好 |
|---|---:|---:|---:|---:|---:|
| medium | 4 | 8.8855 | 8.9864 | −0.1009 | 0/3 |
| medium | 8 | 8.7767 | 8.8879 | −0.1112 | 0/3 |
| medium | 16 | 8.7177 | 8.8426 | −0.1249 | 0/3 |
| large | 4 | 8.7993 | 8.8270 | −0.0277 | 0/3 |
| large | 8 | 8.7433 | 8.7410 | +0.0023 | 2/3 |
| large | 16 | 8.7672 | 8.7346 | +0.0326 | 3/3 |

- medium：常数臂在所有 M 都更好（cos 差 0.10–0.12 bpc，0/3 种子 cos 更好）。
- large：cos 在 M=8/16 略好（M16 +0.0326、3/3；M8 +0.0023、仅 2/3），M=4 更差（−0.0277）。
- 日程形状/剂量水平效应较小且随 scale 变号；两臂总剂量不同（0.55D vs 1D），不能干净归因于形状。恢复本身在两种日程下都成立。

### 5.4 总 FLOPs 与 lr 剂量

总 FLOPs（三臂完全相同）：

| scale | M=4 | M=8 | M=16 |
|---|---:|---:|---:|
| medium | 70.71G | 141.42G | 282.83G |
| large | 137.13G | 274.26G | 548.53G |

峰值/末步 `lr`：baseline 恒 3e-3；dose_const 为 3e-3 / 1.5e-3 / 7.5e-4；dose_cos 峰值同 dose_const、末步为其 10%（3e-4 / 1.5e-4 / 7.5e-5）。所有 FLOPs 由公式逐 run 复核，错误 0。

### 5.5 与 P0 Offline / n-gram 对比

P0 Offline 为同分布、匹配总 FLOPs 锚点（实际 FLOPs 因 batch 取整比在线多约 2.9%–11.4%，对 Offline 有利）；n-gram 为 P0 固定强基线（不重跑）。

| scale | M | P0c 最好（臂） | FLOPs | P0 Offline 锚点 | FLOPs | P0c − Offline | 与 n-gram online 差 | FLOPs 倍数 vs n-gram |
|---|---:|---|---:|---|---:|---:|---:|---:|
| medium | 4 | 8.8855（baseline/dose_const） | 70.71G | 9.1708 | 78.79G | −0.2852 | +2.1324 | 11,094× |
| medium | 8 | 8.7767（dose_const） | 141.42G | 8.9501 | 149.95G | −0.1735 | +2.0235 | 22,187× |
| medium | 16 | 8.7177（dose_const） | 282.83G | 8.4601 | 291.09G | +0.2576 | +1.9646 | 44,374× |
| large | 4 | 8.7993（baseline/dose_const） | 137.13G | 9.0455 | 152.80G | −0.2462 | +2.0461 | 21,515× |
| large | 8 | 8.7410（dose_cos） | 274.26G | 8.6048 | 290.82G | +0.1361 | +1.9878 | 43,030× |
| large | 16 | 8.7346（dose_cos） | 548.53G | 7.9399 | 564.55G | +0.7946 | +1.9814 | 86,060× |

- P0c 最好条件仍比 n-gram online（6.7531 bpc @ 6,373,800 FLOPs）差 **+1.9646 bpc**、用 **44,374×** FLOPs；**没有任何 P0c 条件接近或超过 n-gram**。n-gram frozen 为 7.0739 bpc @ 5,937,700 FLOPs。
- 与同预算 P0 Offline：M=4 两档 P0c 更好；M=8 medium P0c 更好、large Offline 略好（+0.1361）；M=16 两档 Offline 仍更好（medium +0.2576，large +0.7946）。
- 对比 P0b：M=16 最好从 9.4961 / 10.1456 改善到 8.7177 / 8.7346；高预算差距缩小但未消失。

## 6. 解释（实测与推断分开）

**实测**

- 双门逐位通过（baseline 6/6、dose_cos M4 2/2，diff 均为 0）。
- 固定 `lr0` 的 baseline 崩溃复现：medium 8.8855→8.9656→9.9198；large 8.7993→9.4295→10.9214。
- 剂量归一化后崩溃消失：dose_const 与 dose_cos 在 medium/large 的 M=16 全部 `ABSOLUTE-RECOVERY`（Δ16 +1.0772 至 +2.1868 bpc、3/3 种子、M16≤M4 且≤baseline M4）；M=8 也全部 3/3 种子优于 baseline。
- 总剂量比逐 run 精确：baseline 1/2/4，dose_const 恒 1，dose_cos 恒 0.55；所有臂 FLOPs 相同。
- dose_cos 与 dose_const 的差异小且随 scale 变号：medium 常数臂各 M 均更好（0/3 种子 cos 更好）；large M16 cos 略好（+0.0326，3/3），M8 仅 +0.0023（2/3）。
- 与 P0 Offline：M=4 两档 P0c 更好；M=8 medium 更好、large Offline 略好；M=16 Offline 两档仍更好。
- n-gram 仍远强于全部神经条件（最好 8.7177 vs 6.7531，+1.9646 bpc，44,374× FLOPs）。

**推断（需后续验证）**

- 在固定 `lr0` 下，高预算崩溃主要是**总学习率剂量随 M 累积**造成的：把总剂量归一到与 M 无关（`lr ∝ 1/M`），M=8/16 即恢复到 M=4 水平甚至更好。这与 P0b `decay` 只能部分缓解一致——P0b decay 虽把每步日程降为 0.55 倍，但总剂量仍从 M=4 的 0.55D 线性增到 M=16 的 2.2D，并未归一化。
- 裁剪单独无效（AdamW 对全局梯度缩放近似不变）、decay 只部分有效、replay 低预算变差，都可以由「总剂量/有效步长累积是主因」统一解释；P0c 的直接操控（步数/FLOPs 不变，仅按 1/M 缩放 lr）补上了因果链。
- dose_cos 与 dose_const 的总剂量不同（0.55D vs 1D），且形状效应随 scale 变号；本实验不能分离日程形状、总剂量水平与 AdamW weight decay 剂量（权重衰减项也随 `Σ lr` 缩放）。因此只能说「在这个剂量归一化范围内恢复稳健」，不能说「日程形状无关」或「1D 最优」。
- M=16 时仍差于同预算 Offline（medium +0.2576、large +0.7946），可能来自数据多样性（在线只见 12,416 字符 test 流，Offline 见 72,529 字符 train）、剂量目标/日程未调优或优化噪声；本实验无法分离。
- 高预算崩溃不是「纯在线在短流上反复更新必然崩溃」的证据；P0/P0b 的固定-lr 结论仍有效，但其机制归因已被 P0c 修正为剂量可去除。

## 7. 局限

- **单一 100k 中文字料、单一划分、字符 GRU、medium/large 两档、3 种子**；不构成 ≥3 scale 的跨规模规律，也不能外推到其他语料/语言/模型规模。
- **固定 `lr0_ref=3e-3`，无 val 调参**：本轮只检验预注册剂量目标（1D 或 0.55D）下的恢复；不同 lr/剂量/日程可能更好或更差，不能声称 1/M 或 1D/0.55D 最优。
- 仅两个剂量臂（常数 1D、余弦 0.55D）；无中间剂量（如 1/√M、2D/4D）、无干净形状对照、无 weight-decay-only 或 AdamW eps 对照；dose_cos vs dose_const 混入总剂量差异。
- 绝对锚点是 baseline M4 均值；M4 baseline 本身并非 val 最优的绝对下限（dose_cos M4 更差即为例），但它是 P0/P0b 的已知未崩溃锚点。
- M=16 虽恢复，但仍差于同预算 P0 Offline（medium +0.2576、large +0.7946），更远差于 n-gram（+1.9646 bpc、44,374× FLOPs）；不得宣称超过 n-gram 或锁定在线/持续学习路线。
- 3 seeds、2 臂 × 2 scale 的筛选性判定，未做多重比较校正；单次运行、无中断；墙钟受负载影响，只作诊断。
- 未做 topic-shift、M=1/2、第二语料；结论限于同分布 test 流与上述协议。

## 8. 结论

1. **实现与复现双门通过**：baseline 6/6、dose_cos M4 2/2 逐位复现 P0b；FLOPs/剂量/均值错误 0。
2. **剂量归一化恢复高预算纯在线**：`dose_const` 与 `dose_cos` 在 medium/large 的 M=16 全部达到 `ABSOLUTE-RECOVERY`（Δ16 +1.0772 至 +2.1868 bpc、3/3 种子、M16≤M4 且≤baseline M4）。**H_dose_const 支持、H_dose_cos 支持、H_none 不成立**。
3. **机制结论**：固定 `lr0` 下的高预算崩溃主要是总学习率剂量随 M 累积所致；按 1/M 归一化后，M=8/16 不再崩溃，且 M=16 略优于 M=4 baseline。P0b decay 只部分缓解是因为其总剂量仍随 M 线性增长（0.55D→2.2D）。
4. **形状/剂量水平**：余弦 0.55D 也能恢复；与常数 1D 相比差异小且随 scale 变号（medium 常数更好，large M16 余弦略好），不能分离形状与剂量水平，不能声称日程形状无关。
5. **基线边界**：最好 8.7177 bpc（medium dose_const M16）仍差于同预算 P0 Offline at M=16（medium 8.4601、large 7.9399），更远差于 n-gram（6.7531，+1.9646 bpc、44,374× FLOPs）。不得宣称超过 n-gram 或锁定在线路线。
6. **下一步**：按预注册停止条件，下一轮先写**确认协议**（含 val 调参、独立设置，必要时第二语料/组合规则），不直接扩规模；同时保留第二语料外部效度作为独立探针。

## 9. 复现与产物

仓库根目录（Windows PowerShell）：

```powershell
# 运行（约 25 分钟，16 线程 CPU；逐 cell checkpoint，可续跑）
model-lab\.venv\Scripts\python.exe -X utf8 research\experiments\20261219-lr-dose\dose_probe.py *> research\experiments\20261219-lr-dose\run.log

# 只读分析（生成 ANALYSIS.md）
$env:PYTHONIOENCODING='utf-8'
cmd /c "model-lab\.venv\Scripts\python.exe -X utf8 research\experiments\20261219-lr-dose\analyze.py > research\experiments\20261219-lr-dose\ANALYSIS.md 2>&1"
```

- 环境：Python 3.14.7、torch 2.13.0+cpu、16 线程、CPU；`wall_sec_total=1515.3 s`，单次运行 exit 0，无中断。
- 产物：`PROTOCOL.md`、`dose_probe.py`、`analyze.py`、`raw.json`、`checkpoint.json`（18/18，签名与 raw 一致）、`ANALYSIS.md`、`REPORT.md`、`run.log`。
- 预注册提交 `1221a78`；判据未在结果后修改。

## 附录：逐种子 test bpc（seed 0/1/2）

**medium**

| M | arm | seed0 / seed1 / seed2 |
|---:|---|---|
| 4 | baseline | 8.8871/8.8986/8.8709 |
| 4 | dose_const | 8.8871/8.8986/8.8709 |
| 4 | dose_cos | 8.9854/8.9995/8.9744 |
| 8 | baseline | 8.9489/8.9765/8.9714 |
| 8 | dose_const | 8.7894/8.7787/8.7620 |
| 8 | dose_cos | 8.8953/8.8890/8.8795 |
| 16 | baseline | 9.8971/9.9178/9.9443 |
| 16 | dose_const | 8.7078/8.7345/8.7108 |
| 16 | dose_cos | 8.8383/8.8501/8.8393 |

**large**

| M | arm | seed0 / seed1 / seed2 |
|---:|---|---|
| 4 | baseline | 8.8133/8.7760/8.8086 |
| 4 | dose_const | 8.8133/8.7760/8.8086 |
| 4 | dose_cos | 8.8438/8.8024/8.8346 |
| 8 | baseline | 9.4430/9.4359/9.4095 |
| 8 | dose_const | 8.7506/8.7404/8.7389 |
| 8 | dose_cos | 8.7428/8.7375/8.7426 |
| 16 | baseline | 10.8706/10.9913/10.9023 |
| 16 | dose_const | 8.7629/8.7851/8.7535 |
| 16 | dose_cos | 8.7173/8.7480/8.7383 |
