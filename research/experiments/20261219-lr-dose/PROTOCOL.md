# P0c：预算归一化学习率剂量探针（2026-12-19 预注册）

预注册时间：2026-12-19 14:10 左右，**在运行任何本轮实验数据之前写入**。本实验是 P0b 之后的机制探针，不是路线定论，也不扩规模。

## 1. 问题与假设

P0b（[../20261219-online-collapse/REPORT.md](../20261219-online-collapse/REPORT.md)，R）在固定 `lr0=3e-3`、无 val 调参下发现：梯度裁剪、余弦衰减、近期回放三种单因素规则都没有把 M=16 纯在线恢复到 M=4 水平（`H_none`）；其中余弦衰减是最强部分缓解（M=16 两档 3/3 种子改善 +0.4236 / +0.7758 bpc），但 M=16 仍差于 M=4，且 M=4 时衰减本身变差。

固定 `lr0` 时，总学习率剂量（`Σ lr_s`，即所有更新步的学习率之和）随 M 线性增长：以 M=4 的 baseline 总剂量 `D = lr0·194·4` 为单位，M=4/8/16 的 baseline 总剂量分别为 1D/2D/4D；P0b 的 decay 臂在 M=4/8/16 的总剂量约为 0.55D/1.1D/2.2D（仍随 M 线性增长，M=16 约为 M=4 baseline 的 2.2 倍）。本实验只回答：

> 在完全沿用 P0/P0b 数据、模型、评估与总 FLOPs 口径下，把总学习率剂量归一化到与 M 无关（`lr ∝ 1/M`），能否把 medium/large 的 M=16 纯在线恢复到 M=4 baseline 水平？

预注册假设：

- **H_dose_const（剂量归一化，常数日程）**：`lr_s = lr0·(M_ref/M)` 常数，总剂量恒为 1D；若高预算崩溃主要由总 lr 剂量累积驱动，则 M=8/16 应恢复到 M=4 baseline 水平（M=4 与 baseline 完全相同）。
- **H_dose_cos（剂量归一化，余弦日程）**：峰值 `lr` 同样按 `1/M` 缩放，再叠加 P0b 的余弦形状（峰值→10% 峰值），总剂量恒为约 0.55D；若剂量归一化足以恢复，则该臂也应在 M=16 恢复，同时保留衰减对后期步长的抑制。
- **H_shape（次要，描述性）**：在相同峰值 `lr` 下，余弦臂在 M=16 是否优于常数臂。注意两臂总剂量不同（0.55D vs 1D），因此该比较同时混合了日程形状与剂量水平，只作描述，不作干净的形状归因。
- **H_none**：两个剂量臂都没有达到绝对恢复；则在本协议下，总 lr 剂量不是高预算崩溃的充分解释，下一探针应转向数据重复/流结构（第二语料或混合记忆），而不是继续调 lr。

若绝对恢复成立，下一轮先写确认协议（含 val 调参、独立设置、必要时组合规则），不直接扩规模。

## 2. 数据与划分（与 P0/P0b 完全一致）

- 语料：`model-lab/examples/foundation/pretraining.txt`，100,175 字符、2,472 字符词表、507 个非空段落，sha256 `dd0f23a88e2cae217e9c2471ba9fe6db8a0e6ac66c3cd7dc1f5c4c298508a1a9`。
- 同分布主划分：`split_seed=20261218`，70%/15%/15% → train/val/test = 72,529 / 15,176 / 12,465 字符。
- 非重叠 64 字符块（块内目标右移 1，每块重置 GRU 隐状态）：train 1,133 / val 237 / test 194 块；测试目标字符 `T=12,416`；uniform bpc = `log2(2472)=11.2715`。
- 只使用同分布 test 评估；**不使用 topic-shift**；不使用 val 调参。
- P0 固定 n-gram 强基线参考（不重跑，直接引用 P0 `raw.json`）：同分布 online 6.7531 bpc @ 6,373,800 FLOPs（75 FLOPs/字符）、frozen 7.0739 bpc @ 5,937,700 FLOPs。任何结果都必须同时与它比较。

## 3. 模型、预算与固定超参

- 模型：与 P0/P0b 相同的 `CharGRU`：`Embedding(V,E) → GRU(E,H) → Linear(H,V)`。
  - `medium`: `(E,H)=(24,64)`，`N=237,288`。
  - `large`: `(E,H)=(32,128)`，`N=460,200`。
  - 两档诊断，**不构成 ≥3 scale 的跨规模规律**。
- 初始化种子：`{0,1,2}`；`torch.manual_seed(seed)` 后构造模型，与 P0/P0b 相同。
- 预算：`M ∈ {4, 8, 16}`；每块执行 M 个 AdamW 更新步，目标更新字符步 `M·T`。M=4 为未崩溃锚点，M=8 为过渡，M=16 为主判定端点。
- 固定参考学习率：`lr0_ref = 3e-3`（沿用 P0 在 medium/large 的 M=4/8/16 经 val 选出的 Pure online 学习率）；本轮**不做任何 val/test 超参搜索**。结论限于「P0 选定 lr0_ref 下的剂量归一化效果」。
- AdamW 默认超参（与 P0/P0b 相同）。
- 评估：prequential。按 test 块顺序 i=0..193，先对当前块计算预测 loss（`step=0` 更新前）并计入 bpc，再对该块执行更新。bpc = 块平均 cross-entropy / ln2，测试字符 194×64=12,416。
- 线程数固定 16（P0/P0b 的数值路径；16 线程下 baseline 可逐位复现 P0/P0b；换线程会破坏复现门）。

## 4. 三个臂（单因素剂量改动，按 seed 配对）

对每个 `(scale, M, seed)` 使用相同初始化与相同 test 块顺序。令 `S = 194·M` 为总更新步数，`s=0..S-1` 为全局步，`M_ref=4`。

1. **`baseline`**：完全复制 P0/P0b 的 `online_stream_gru`：所有步 `lr_s = lr0_ref`；只在每块第 0 步更新前计分。总剂量 = `lr0_ref·S`（M=4/8/16 分别为 1D/2D/4D）。该臂同时是复现门。
2. **`dose_const`**：所有步 `lr_s = lr0_ref·(M_ref/M)`，常数日程。
   - M=4：`lr=3e-3`，与 baseline 完全相同；
   - M=8：`lr=1.5e-3`；
   - M=16：`lr=7.5e-4`。
   - 总剂量 = `lr0_ref·(M_ref/M)·S = lr0_ref·194·M_ref = D`，与 M 无关。
3. **`dose_cos`**：峰值按 `1/M` 缩放，再叠加与 P0b 完全相同的余弦形状：
   `lr_s = lr0_ref·(M_ref/M)·g(s)`，`g(s) = 0.1 + 0.9·0.5·(1 + cos(π·s/(S−1)))`（`S>1`）。
   - 峰值 = `lr0_ref·(M_ref/M)`，末步 = 峰值的 10%；
   - 总剂量 = `lr0_ref·(M_ref/M)·Σ_s g(s)`，由于 `Σ_s g(s) ≈ 0.55·S`，总剂量恒为约 `0.55D`，与 M 无关；
   - M=4 时该臂与 P0b 的 `decay` 臂**逐位相同**（峰值 3e-3、末步 3e-4、同一公式），用于实现校验：其 M=4 均值应与 P0b `decay` M=4 在 0.005 bpc 内一致。

三个臂的模型 FLOPs 完全相同（学习率调度只改标量，不增加前向/反向计算）；每个臂每块总梯度步数仍为 M，每步处理一个 64 字符块。

## 5. 总 FLOPs 记账

按 P0/P0b 口径（解析估计，1 MAC = 2 FLOPs；每字符一次前向+反向 `6N`；不计采样/内存/标量 Python 开销）：

- 三个臂均为 `6N·M·T` FLOPs；学习率调度不增加模型 FLOPs。
- 无 val 搜索开销；无单独冻结评估前向（在线计分用第 0 步前向已计入）。
- 记录墙钟；FLOPs 不做 profiler 校准。

参考量（P0 实际值，用于解释量级）：
- medium：M=4/8/16 匹配 Pure online FLOPs ≈ 70.71G / 141.42G / 282.83G；P0 Offline 同预算 ≈ 78.79G / 149.95G / 291.09G，test bpc = 9.1708 / 8.9501 / 8.4601。
- large：M=4/8/16 匹配 Pure online ≈ 137.13G / 274.26G / 548.53G；P0 Offline ≈ 152.80G / 290.82G / 564.55G，test bpc = 9.0455 / 8.6048 / 7.9399。
- n-gram online：6.7531 bpc @ 6.37M FLOPs（比本轮任何 6N·M·T 小 4–5 个数量级）。

## 6. 预注册判据（结果出来不改读）

### 0. 复现门（必须通过才解释剂量臂）

- **baseline 门**：`baseline` 在 medium/large 的 M=4/8/16 均值与 P0b `raw.json` 对应 baseline 均值差绝对值 ≤ 0.005 bpc（预期确定性逐位复现）。若不通过，停止并排查/归档，不解释剂量臂。
- **dose_cos 实现门**：`dose_cos` 在 medium/large 的 M=4 均值与 P0b `decay` M=4 均值差绝对值 ≤ 0.005 bpc（预期逐位复现）。若不通过，说明剂量臂实现与 P0b 不一致，停止并排查，不解释剂量臂。

### 1. 主判据（每个 scale × 每个剂量臂 R ∈ {dose_const, dose_cos} 分别判定）

- 主端点：`Δ16 = mean(baseline_bpc[M=16]) − mean(R_bpc[M=16])`（3 个 seed 均值）；正数表示剂量臂更好。
- **相对恢复（P0b 兼容定义）**：`Δ16 ≥ 0.2 bpc` **且** 3/3 个配对 seed 的 `R_bpc < baseline_bpc` **且** `mean(R_bpc M=16) ≤ mean(R_bpc M=4)`（不出现高预算反转）。
- **绝对恢复（本实验主判定）**：相对恢复 **且** `mean(R_bpc M=16) ≤ mean(baseline_bpc M=4)`（M=16 不差于已知的 M=4 baseline 锚点）。
- 状态标签：
  - `ABSOLUTE-RECOVERY`：绝对恢复成立；
  - `RELATIVE-ONLY`：相对恢复成立，但 M=16 仍高于 baseline M=4；
  - `POSITIVE-NOT-RECOVERED`：`Δ16 ≥ 0.2` 且 3/3 seed 改善，但 M=16 > R(M=4)；
  - `NO-SUPPORT`：其他（含 `Δ16 < 0.2` 或种子方向不一致）。
- 规则级「两档支持」：剂量臂在 medium 与 large **都**达到 `ABSOLUTE-RECOVERY`。只在一档达到记「单档恢复线索」，不声称跨规模规律。
- 假设判定：
  - `H_dose_const` 支持 = `dose_const` 两档 `ABSOLUTE-RECOVERY`；
  - `H_dose_cos` 支持 = `dose_cos` 两档 `ABSOLUTE-RECOVERY`；
  - `H_none` 成立 = 两个剂量臂在任一档都没有 `ABSOLUTE-RECOVERY`；
  - 其他组合（单档绝对恢复、或只有 `RELATIVE-ONLY`）如实报告为混合/部分结果，不强行归入上述三档。

### 2. 次要报告（不改变主判定）

- M=8 的配对改善 `Δ8` 与 3 个 seed 方向。
- `dose_cos` vs `dose_const` 在 M=16 与 M=4 的配对均值差与 seed 方向（描述性；两臂总剂量不同，不能干净归因于日程形状）。
- 各臂在 M=4/8/16 的均值±总体标准差与逐种子值。
- 实际总 lr 剂量（`Σ lr_s`）、剂量比 `Σ lr_s / D`、峰值/末步 lr；baseline 的剂量比应为 1/2/4，`dose_const` 应恒为 1，`dose_cos` 应恒为约 0.55。
- 相对 P0 Offline 锚点与 n-gram 的 bpc/FLOPs；实际总 FLOPs 逐 run 复核。
- 墙钟只作诊断，不作为受控指标。

### 3. 多重性与路线边界

- 2 剂量臂 × 2 scale 为筛选性诊断，未做多重比较校正；任何正信号都需新预注册复现。
- 即便绝对恢复，也不得宣称超过 n-gram（6.7531 bpc）或锁定在线/持续学习路线；若任何臂在 bpc 上未超过 n-gram，不得宣称优于强基线。
- 结论边界：单 100k 语料、字符 GRU、medium/large 两档、3 种子、固定 `lr0_ref`、无 val 调参；不能外推为通用学习律。

### 4. 停止条件

- 只跑 medium/large × M=4/8/16 × seeds 0/1/2 × 3 臂（18 个 cell / 54 个 run）；不扩 scale、不扩预算、不加 topic-shift、不临时加臂、不临时调 `lr0_ref` 或日程超参。
- 复现门失败：停止并归档，不解释剂量臂。
- 运行中断：保留日志，用同一命令与 checkpoint 续跑；不改判据、不改臂、不改数据。
- 无论结果如何，本轮结束只更新知识库/状态/决策：若绝对恢复，下一轮写确认协议（含 val 调参与独立设置）；若 `H_none`，下一轮改选第二语料外部效度或 n-gram/检索混合记忆，先预注册。

## 7. 产物与复现

- 目录：`research/experiments/20261219-lr-dose/`。
- 源码：`dose_probe.py`；只读分析：`analyze.py`。
- 运行（仓库根目录，Windows PowerShell；建议后台运行并保留日志）：
  `model-lab\.venv\Scripts\python.exe -X utf8 research\experiments\20261219-lr-dose\dose_probe.py *> research\experiments\20261219-lr-dose\run.log`
- 预期墙钟：按 P0b 重跑吞吐（24 cell/72 run，2,665 s）估算，本实验 18 cell/54 run 约 33 分钟；P0b 首次运行曾因后台负载显著变慢，故实际可能更长。工具后台调用有 60 分钟上限；`dose_probe.py` 每完成一个 `(scale, arm, M)` cell 写 `checkpoint.json`，若被终止，用同一命令续跑即可。
- 产物：`PROTOCOL.md`、`dose_probe.py`、`analyze.py`、`raw.json`（逐种子 bpc、FLOPs、lr 剂量、数据哈希、环境、墙钟）、`checkpoint.json`（签名与 raw 的 data/env/config/source 一致）、`ANALYSIS.md`（`analyze.py` 只读汇总）、`REPORT.md`、`run.log`；若发生中断，另存中断日志并写 `RUN_NOTES.md`。
- 预注册后运行；判据不在结果后修改。

## 8. 预注册声明

本文件在运行前写入。除修复实现 bug（必须记录在 `RUN_NOTES.md` 并说明不影响判据）外，不在看到结果后修改臂、数据、预算、判据或停止条件。
