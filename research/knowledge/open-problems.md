# 失败案例、本仓库负结果、未解问题与自欺清单

## 1. 外部失败/存疑案例

- **Magic.dev LTM-2-mini（2024-08，A2）**：声称 1 亿 token 上下文、相对标准注意力 1000× 效率、融资超 5 亿美元；到 2026 年初无外部使用记录、无技术报告、无开源、无第三方复现。教训：同样的叙事两年后原样出现在 SubQ。
- **SubQ/SSA（2026-05，A3）**：详见 [architecture.md](architecture.md)。核心疑点：疑似基于开源稀疏注意力模型微调；「选择需要比较、比较是平方」未解；12M 只有 needle 成绩；无模型卡/独立复现。教训：先问复杂度搬到哪里去了。
- **纯线性注意力/SSM 单独使用（A1/A2）**：精确检索/复制掉分；Kimi Linear 采用 3:1 混合，Mamba/RWKV 无前沿 LLM 单独使用。
- **非反向传播/物理神经网络（A0 摘要）**：Nature 2025 综述确认无方法可规模化到 BP 水平；FF 推理每类一次前向。
- **持续学习/灾难性遗忘**：工业界无成熟方案；2025–2026 的 HOPE/NL（A0 全文：1.3B/100B 有同规模增益，但训练算力未逐 token 匹配、无种子方差、无官方代码，第三方复现自述 13 项偏离）、In-Place TTT（A0 全文：drop-in 需约 35B 持续训练 token；从零版本同 token 预算但未按 FLOPs 匹配）、MesaNet（A0 全文：推理额外 k 步 CG，O(k n_a²)）、Microfitting（A0 全文：Interval；冻结 284B 底座、按文档匹配独立 adapter、3 轮×10 篇/1 seed、只改善局部结构）、SHINE（A0 全文：冻结 Qwen3-8B + 6B token 超网络、max context 1,150 token、多轮随对话变长下降）都是部分进展而非通解。
- **验证/宣传陷阱**：speedrun 的 canonical token masking/固定小基准；「效率提升」混用推理 FLOPs、KV cache、通信量、墙钟。

## 2. 本仓库自己的负结果（R，归档在 `../archive/experiments/`）

- **历史研究线（合成小任务；只作经验，不外推通用 LLM）**：
  - 动态重连/自组织结构在多个合成任务上没有稳定超过简单基线（线性策略、表格 bandit、GRU/MLP）；详见 `dev-03b3/REPORT.md`、`dev-03b4/REPORT.md`。
  - A→B→局部变化→A 返回：快照补丁在 A 返回略快，但在 B/C 新变化上逊于滑动窗口，且快照碎片化（平均 15.5 份快照/24.5 次补丁）；未升级为核心；`dev-03b5b4b-20261205/REPORT.md`。
  - 主动识别：最大化任务身份信息增益 8 次返回 A 识别 80% vs 随机 60%，但 32 次新任务行动准确率 32.81% vs 均匀扫描 52.19% → **识别任务身份 ≠ 学会新任务**；`active-identification-20261205/REPORT.md`。
  - 自适应深度（2026-12-13）：阈值策略几乎不省计算（与 depth2 评估次数几乎相同）；`adaptive-depth-20261213/REPORT.md`。
  - 跨任务结构迁移：相似任务有早期收益、不相关任务负迁移；源任务预训练成本摊销后，六任务窗口内 K=0 持续学习最省；`dev-03b5d/REPORT.md`、`dev-03b5b/REPORT.md`。
  - 所有历史结果来自小型合成环境，部分候选结构/门控/先验由人设计，**不能宣称 AGI、开放自主发现或超过神经网络**。
- **在线学习 P1**：n-gram 混合 7.29 bpc（在线）/8.27（冻结）/均匀 11.27；75 FLOPs/字符；**7.29 是旧话题偏移划分**（P0 同分布 n-gram online 为 6.7531，topic-shift 7.2930 复现旧值）；离线 Transformer 锚点 v1 训练 bpc 2.62 → 评估 14.22（过拟合 + 话题偏移，无效锚点）。
- **P1b（char GRU）**：online 7.68 / offline 9.75 / offline+online 8.48 bpc，**但协议无效**：
  - 话题切分使 offline 在 OOD 上冻结评估，而 online 在评估段继续更新（对照不对称）；
  - `online_stream` 起点固定为 0，`offline+online` 实际先以 lr=0.01 顺序重跑 80% 训练段（代码 bug，且 FLOPs 少算这一段）；
  - 单种子、单 hidden=64、单 chunk=64；无同分布验证；在线 lr 在训练段上选后直接复用于适配条件；
  - 预注册判据写「差距 ≤0.5 成立 / >2 保留两阶段」，实测 |7.68−9.75|=2.07，报告按「在线更好」宣布满足——事后改读，判据作废；
  - 主要观察仅剩：话题偏移下在线适应优于冻结；7.68 仍不如 n-gram 7.29。P0 已复核该观察（见下），但 P1b 的 7.68/9.75/8.48 数字与 P0 不同协议，不能逐点对照。
- **P0 协议修复（R，2026-12-19 完成；[REPORT.md](../experiments/20261218-protocol-repair/REPORT.md)、`raw.json`）**：
  - 三 scale 健全性通过（Offline M=16 test 8.9837/8.4601/7.9399 < 均匀 11.2715；test−val −0.048/+0.013/−0.068）。
  - 同分布 Pure online 仅 M=1/2/4 三 scale 优于同预算 Offline（+0.25–1.79 bpc，3/3 种子），M=8/16 无优势/反转（medium/large M=16 差 1.46/2.98 bpc）；Off+On 仅 M=2/4 稳定改善（+0.15–1.28 bpc，3/3），M=8/16 无稳定收益。
  - 话题偏移：Off+On M=2/4/8/16 全部改善 +0.41–0.95 bpc，3/3 种子 → 支持「旧观察是话题偏移适应效应」；同分布无同等收益。
  - n-gram online 6.7531 bpc @ 6.37M FLOPs（75/字符）仍强于全部 42 个神经条件；最好 large Offline M=16 7.9399 @ 564.55G = 88,574×，仍差 +1.19 bpc，交叉 >88,574× 未达到。
  - 记账坑：Offline batch 取整使实际 FLOPs 比在线多 2–49%（对 Offline 有利）；Pure online 只见到 12,416 测试字符而 Offline 见 72,512 训练字符；topic-shift 复用同分布超参；3 种子/100k 字符/字符 GRU。首次运行被服务器重启中断，已用同源码重跑并保留中断日志（`RUN_NOTES.md`），未改判据。
- **P0b 高预算纯在线崩溃诊断（R，2026-12-19 完成；[REPORT.md](../experiments/20261219-online-collapse/REPORT.md)、`raw.json`）**：
  - 复现门 6/6 PASS：baseline 与 P0 Pure online 逐种子完全一致（medium 8.8855/8.9656/9.9198；large 8.7993/9.4295/10.9214）。
  - 预注册 recovery（M=16 Δ≥0.2、3/3 种子、M16≤M4）：clip +0.0448/+0.0813（no-support）；decay +0.4236/+0.7758（3/3，但 M16 仍 >M4 → positive-not-recovered）；replay medium −0.2446（0/3，no-support）/ large +0.5347（3/3，positive-not-recovered）。无任何规则 recovery → H_none（固定 lr0 单因素）。
  - decay 最强部分缓解（M=8 也 3/3 改善），但 M=4 变差；clip 单独不足（M=16 的 83%–91% 步超范数 1.0 而 Δ<0.1，与 AdamW 缩放不变性一致）；replay 绑定 cap=64 均匀设计，低预算两档变差、仅 large M=16 改善。
  - M=16 最好的 decay 仍不如同预算 Offline（medium 9.4961 vs 8.4601；large 10.1456 vs 7.9399）；全场最好 8.7993 @137.13G 仍差 n-gram 6.7531 @6.37M +2.0461 bpc / 21,515×。
  - 局限：单语料、两 scale、固定 lr0、无 val 调参、3 种子、未做多重比较校正；首次运行被 60 分钟工具超时终止，加 checkpoint 后重跑，逻辑/判据未变（`RUN_NOTES.md`）。
- **P0c 预算归一化学习率剂量探针（R，2026-12-19 预注册并完成；[REPORT.md](../experiments/20261219-lr-dose/REPORT.md)、`raw.json`）**：
  - 双复现门 6/6 + 2/2 逐位一致（baseline 与 P0b baseline；dose_cos M=4 与 P0b decay M=4）；18 cell/54 run 记账 0 错误。
  - 预注册主判据 4/4 ABSOLUTE-RECOVERY：dose_const medium +1.2020（8.7177 vs 9.9198，3/3）、large +2.1542（8.7672 vs 10.9214，3/3）；dose_cos medium +1.0772（8.8426，3/3）、large +2.1868（8.7346，3/3）；均 M16≤M4 且 M16≤baseline M4。H_dose_const/H_dose_cos 支持，H_none 不成立。
  - 机制修正：固定 lr0 下高预算崩溃主要由总 lr 剂量（Σlr）随 M 线性累积驱动；按 1/M 归一化总剂量后恢复。P0b decay 只部分缓解是因为其总剂量 0.55D→2.2D 仍随 M 增长，而非日程形状无效。AdamW weight decay 剂量同样随 Σlr 缩放，不能分离。
  - 不能过度解读：仅 1D 常数 / 0.55D 余弦两目标；cos 与 const 差异小且随 scale 变号（medium const 全胜，large M16 cos 略好 +0.0326），总剂量不同，形状与剂量水平混杂。M=16 仍差于同预算 Offline（medium 8.7177 vs 8.4601；large 8.7346 vs 7.9399）；全场最好 8.7177 @282.83G 仍差 n-gram 6.7531 @6.37M +1.9646 bpc / 44,374×。单语料/两 scale/3 种子/无 val 调参/单次运行无中断（1515.3 s）。
  - 记账坑补充：AdamW 的 weight decay 与学习率耦合，改变 lr 日程/总量同时改变有效 weight decay 剂量；lr 调度本身不计模型 FLOPs，三臂 FLOPs 相同。

## 3. 尚未解决的核心问题

1. **样本效率与信息下界之间的巨大空白**：前沿用 10^13+ token；局部高方差梯度远未榨干数据信息。在线学习能否在公平设置下把每 FLOP 信息量提高一个量级，未知。
2. **算力不累积**：换代即重训；持续学习要么依赖任务边界/文档 ID（Microfitting），要么多时间尺度未独立验证（HOPE），要么回放/正则成本随任务数增长。
3. **容量-计算解耦与精确检索的矛盾**：MoE 证明容量 ≠ 算力；压缩/稀疏注意力在精确检索掉分；内容相关选择面临 O(n²) 循环。
4. **训练信号与硬件**：BP 的规模优势 vs 生物/物理硬件局部性，无两全方案。
5. **算力聚合的最后一公里**：低通信在 10B 级可行，前沿结果仍集中集群；从零去中心化收敛代价曲线未量化。
6. **持续/在线学习不是空白但未解决**：2026 年活跃工作（In-Place TTT、MesaNet、HOPE、SHINE、LiT、MemoryBench）都依赖预训练底座/超网络/文档 ID/任务边界/额外推理 FLOPs；「从零、无边界、总成本下降」仍无已核实证据。本仓库 P0（R）进一步显示：在同分布/匹配预算下，纯在线与离线+在线仅低预算有小幅正信号，高预算反转；话题偏移下适应优势成立。P0b（R）显示高预算崩溃在固定 lr0 下不由 clip/decay/replay 单因素恢复（H_none），decay 仅部分缓解（M=16 最好 9.50/10.15 仍差于同预算 Offline 8.46/7.94）。P0c（R）把固定 lr0 崩溃机制定位到总学习率剂量：总剂量归一到 1D（常数）或 0.55D（余弦）后 M=16 绝对恢复（8.72–8.84，4/4，3/3 种子），但仍差于同预算 Offline（8.46/7.94）；n-gram 6.75 bpc @75 FLOPs/字符 仍远强于神经（最好 8.72 @44,374×）。
7. **训练动力学仍是黑盒**：DeepSeek-V4 承认压 loss spike 的两种技巧有效但机理不明。
8. **精确检索 vs 压缩**：所有前沿方案都是压缩/稀疏 + 少量全注意力兜底，无全压缩无损证明。

## 4. 反自欺检查清单（每次实验/调研后自查）

- 这个数字是什么口径？训练 FLOPs / 推理 FLOPs / KV / 通信 / 墙钟是否被混在一起？
- 基线是否公平：同数据、同评估、同预算、同调参预算、同 tokenizer、同容量？离线基线是否在同分布验证上健康？
- 评估集是否泄漏（topic、验证集调参、n-gram 表、canonical masking）？
- 数字是实测、原文、二手、推断还是猜测？证据等级是什么？
- 单种子/单规模/单点能否支撑趋势结论？缩放斜率如何？
- 省下的算力是不是被转移到了预处理、搜索、存储、推理或人工先验？
- 这个结果能否推翻/改变一个已记录的决策？若不能，价值何在？
- 失败与 bug 是否写进报告并回写知识库？是否保留了原始数据与复现命令？

## 5. 待核验队列（下一轮精读）

HOPE 官方代码/论文规模独立复现与种子方差；In-Place TTT 图 4 精确开销数字；SHINE 仓库内容复现；modded-nanogpt 逐记录 PR 归因与 n-gram hints 泄漏核查；LLaDA 2.0/DiffusionGemma；Qwen3.5；INTELLECT-2/3；2026 神经形态；港大 ICML 2026；Doc-to-LoRA、HY-WU。
