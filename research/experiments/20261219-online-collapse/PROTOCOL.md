# P0b：高预算纯在线 GRU 崩溃诊断（2026-12-19 预注册）

预注册时间：2026-12-19，**在运行任何本轮实验数据之前写入**。本实验是 P0 协议修复后的机制诊断，不是路线定论，也不扩规模。

## 1. 问题与假设

P0（[../20261218-protocol-repair/REPORT.md](../20261218-protocol-repair/REPORT.md)，R）在同分布、匹配总 FLOPs 下观察到：medium / large 的 Pure online 在 M=16 明显崩溃（9.9198 / 10.9214 bpc），比各自 M=4（8.8855 / 8.7993）更差；small 也在 M=8→16 退化（8.9167→9.1597）。本实验只回答：

> 在完全沿用 P0 数据、模型、评估与总 FLOPs 口径下，崩溃能否复现？三种最小更新规则（梯度裁剪、余弦学习率衰减、近期 chunk 回放）能否在**相同总 FLOPs**下恢复高预算性能？

预注册假设：

- **H_clip（优化稳定性：梯度幅值）**：每步全局梯度范数裁剪到 1.0 可减轻高预算崩溃。
- **H_decay（学习率日程）**：总更新步内余弦衰减（`lr0→0.1·lr0`）可减轻高预算崩溃。
- **H_replay（局部重复过拟合）**：把每块除首步外的其余内步，从当前 64 字符块重复改成从已见近期块回放，可减轻崩溃。
- **H_none**：以上单因素规则都不能恢复；则在本协议下，崩溃不能由这三种单因素解释。

若恢复成立，下一轮才考虑组合/超参确认；本轮不因任何结果临时加臂或扩规模。

## 2. 数据与划分（与 P0 完全一致）

- 语料：`model-lab/examples/foundation/pretraining.txt`，100,175 字符、2,472 字符词表，sha256 `dd0f23a88e2cae217e9c2471ba9fe6db8a0e6ac66c3cd7dc1f5c4c298508a1a9`。
- 同分布主划分：507 个非空段落，`split_seed=20261218`，70%/15%/15% → train/val/test = 72,529 / 15,176 / 12,465 字符。
- 非重叠 64 字符块（块内目标右移 1，每块重置 GRU 隐状态）：train 1,133 / val 237 / test 194 块，测试目标字符 `T=12,416`。
- 只使用同分布 test 评估；**不使用 topic-shift**；uniform bpc = `log2(2472)=11.2715`。
- P0 固定 n-gram 强基线参考（不重跑，直接引用 P0 `raw.json`）：同分布 online 6.7531 bpc @ 6,373,800 FLOPs（75 FLOPs/字符）、frozen 7.0739 bpc。任何规则必须同时与它比较。

## 3. 模型、预算与固定超参

- 模型：与 P0 相同的 `CharGRU`：`Embedding(V,E) → GRU(E,H) → Linear(H,V)`。
  - `medium`: `(E,H)=(24,64)`，`N=237,288`。
  - `large`: `(E,H)=(32,128)`，`N=460,200`。
  - 选择 medium/large 是因为 P0 在这两档观察到高预算崩溃；这是两档诊断，**不构成 ≥3 scale 的跨规模规律**。
- 初始化种子：`{0,1,2}`；模型构造与 P0 相同（`torch.manual_seed(seed)` 后构造）。
- 预算：`M ∈ {4, 8, 16}`（M=4 作为未崩溃锚点，M=8 为过渡，M=16 为主判定端点）；目标更新字符步 `M·T`。
- 固定学习率：`lr0 = 3e-3`（直接沿用 P0 在 medium/large 的 M=4/8/16 经 val 选出的 Pure online lr），AdamW 默认超参，**本轮不做任何 val/test 超参搜索**。因此结论限于「P0 选定 lr 下的规则效果」；失败不等于调 lr 后也失败。固定 lr 也避免本轮新增验证集选择开销。
- 评估：prequential。按 test 块顺序 i=0..193，先对当前块计算预测 loss（取 `step=0` 更新前）并计入 bpc，再对该块执行更新。bpc = 块平均 cross-entropy / ln2，测试字符 194×64=12,416。

## 4. 四个臂（单因素，按 seed 配对）

对每个 `(scale, M, seed)` 以相同模型初始化和相同 test 块顺序运行：

1. **`baseline`**：原样复制 P0 `online_stream_gru`：对每个块执行 `M` 个 AdamW 步，全部使用当前块 `(x_i,y_i)`；只在第 0 步更新前计分。
2. **`clip`**：同 `baseline`，但每次 `loss.backward()` 后、`opt.step()` 前执行 `clip_grad_norm_(model.parameters(), 1.0)`。记录每步裁剪前梯度范数的均值/最大值以及触发裁剪的步占比（作为诊断记录；不计入模型 FLOPs）。梯度裁剪的范数/缩放开销按每步 `4N` FLOPs 计入总 FLOPs（见 §5）。
3. **`decay`**：同 `baseline`，但全局更新步 `s=0..S-1`（`S = 194·M`）的 AdamW 学习率为
   `lr_s = lr0 · (0.1 + 0.9 · 0.5 · (1 + cos(π·s/(S-1))))`（`S>1`），即从 `3e-3` 余弦衰减到 `3e-4`。计分仍在每块第 0 步更新前。标量调度不改变 FLOPs。
4. **`replay`**：维护容量 `B=64` 个 chunk 的先进先出回放环（最多 4,096 字符，即 T≈1/3 的过去数据）。对每个块 i：
   - 将当前块加入环（满则淘汰最旧块）；
   - 第 0 步：用当前块，更新前计分（与 baseline 相同）；
   - 第 1..M−1 步：每一步从环内所有块（含当前块与历史块）**独立均匀有放回**采样一个块，执行前向/反向/AdamW 更新；回放步不计分。
   - 采样器为独立 `random.Random(10000 + seed)`，只依赖 seed，不依赖模型/硬件；块 0 时环内只有当前块。
   - 所有梯度步都只使用当前或过去已见块（无未来信息），仍是 prequential；每块总梯度步数仍为 M，每步处理一个 64 字符块。

## 5. 总 FLOPs 记账

按 P0 口径（解析估计，1 MAC = 2 FLOPs；`6N`/字符用于一次前向+反向，batch 内每字符 `2N` 前向已含在内；不计采样/内存/标量 Python 开销）：

- `baseline` / `decay` / `replay`：每块 M 步 × 194 块 × 64 字符 × `6N` = `6N·M·T` FLOPs。三者整数级相同。
- `clip`：另加每梯度步计算全局范数与缩放约 `4N` FLOPs → `6N·M·T + 4N·194·M`（约多 `4/(6·64)=1.04%`）。
- 没有 val 搜索开销（固定 lr）；无单独冻结评估前向（在线计分用第 0 步前向已计入）。
- 记录墙钟；FLOPs 不做 profiler 校准。

参考量（P0 实际值，用于解释量级）：
- medium：M=4/8/16 匹配 Pure online FLOPs ≈ 70.71G / 141.42G / 282.83G；P0 Offline 同预算 ≈ 78.79G / 149.95G / 291.09G，test bpc = 9.1708 / 8.9501 / 8.4601。
- large：M=4/8/16 匹配 Pure online ≈ 137.13G / 274.26G / 548.53G；P0 Offline ≈ 152.80G / 290.82G / 564.55G，test bpc = 9.0455 / 8.6048 / 7.9399。
- n-gram online：6.7531 bpc @ 6.37M FLOPs（比本轮任何 6N·M·T 小 4–5 个数量级）。

## 6. 预注册判据（结果出来不改读）

**0. 复现门（必须通过才解释规则）**：`baseline` 在 medium/large 的 M=4/8/16 均值与 P0 `raw.json` 对应 Pure online 均值差绝对值 ≤ 0.005 bpc（预期确定性复现）。若不通过，停止并排查/归档，不解释规则臂。

**1. 单规则恢复判据**（对每个 `R ∈ {clip, decay, replay}` 与每个 `scale ∈ {medium, large}` 分别判定）：

- 主要端点：M=16 的配对均值改善 `Δ16 = mean(baseline_bpc[seed]) − mean(R_bpc[seed])`（3 个 seed 平均）。
- **恢复（recovery）**：`Δ16 ≥ 0.2 bpc` **且** 3/3 个 seed 的 `R_bpc < baseline_bpc` **且** `mean(R_bpc at M=16) ≤ mean(R_bpc at M=4)`（不出现高预算反转）。
- **正信号但未恢复**：`Δ16 ≥ 0.2 bpc` 且 3/3 seed 改善，但 `mean(R_bpc M=16) > mean(R_bpc M=4)`。
- 其他：无支持（含 Δ16 < 0.2 或种子不一致）。
- 规则级「两档支持」：在 medium 与 large **都**达到 recovery。只在一档达到记「单档恢复线索」；不声称跨规模规律。

**2. 次要报告（不改变主判定）**：M=8 对 baseline 的改善与种子方向；三臂在 M=4/8/16 的均值±总体标准差与逐种子值；相对 P0 Offline 锚点与 n-gram 的 bpc/FLOPs；clip 触发占比与梯度范数；实际总 FLOPs。

**3. 多重性与路线边界**：3 规则 × 2 scale × 3 预算为筛选性诊断，未做多重比较校正；任何结果都需新预注册复现。即便恢复，也不得宣称超过 n-gram（6.7531 bpc）或锁定在线/持续学习路线；若任何臂在 bpc 上未超过 n-gram，不得宣称优于强基线。

**4. 停止条件**：只跑 medium/large × M=4/8/16 × seeds 0/1/2 × 4 臂；不扩 scale、不扩预算、不加 topic-shift、不临时调 lr/规则超参。无论结果如何，本轮结束只更新知识库/状态/决策；若 H_none，则在下轮另选机制探针；若某规则恢复，则下轮先写确认协议（含 val 调参与独立设置）再跑。

## 7. 产物与复现

- 目录：`research/experiments/20261219-online-collapse/`。
- 源码：`collapse_probe.py`；运行（仓库根目录，Windows PowerShell）：
  `model-lab\.venv\Scripts\python.exe -X utf8 research/experiments/20261219-online-collapse/collapse_probe.py *> research/experiments/20261219-online-collapse/run.log`
- 产物：`raw.json`（逐种子原始结果、FLOPs、梯度范数统计、数据哈希、环境、墙钟）、`ANALYSIS.md`（`analyze.py` 只读汇总）、`REPORT.md`。
- 预注册后运行；若中断，保留日志并如实记录，不读取/修改判据。
