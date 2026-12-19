# 学习机制：优化器、持续/在线学习、TTT、记忆与数据配方

## 1. 算法进步的历史速率

- **Ho et al. 2024, *Algorithmic progress in language models***（arXiv 2403.05812，A1，摘要级）：达到固定语言建模性能的有效算力约每 8 个月减半（约 2–3×/年）。启示：1000× 约等于全领域 6–10 年的累积；单团队要做出数量级突破，必须找结构性浪费，而不是常规进步。待核验：原文对评测污染/数据泄漏的修正。
- ***Densing law of LLMs***（Nature Machine Intelligence 2025-11，A1，摘要级）：同等能力所需模型规模持续下降（能力密度上升）。启示：推理侧成本在快速下降，但「训练一次的成本」是另一个问题，勿混淆。

## 2. 优化器与训练动力学

- **Muon 已在万亿级使用**：DeepSeek-V4 用 Muon 训练大部分 2D 矩阵参数（embedding/head/norm 仍 AdamW；A0/A1）；Kimi K2 用 MuonClip（QK-Clip）稳定（A1）。两条稳定化路径（QK-Clip vs QK/V RMSNorm）。启示：真实杠杆，但拥挤；小团队可做小规模匹配对照。
- **modded-nanogpt speedrun**（A1/A2，README + Epoch AI 数据）：8×H100 上 GPT-2 Small 级 FineWeb val loss 3.28，从 45 分钟压到 2026-08 的约 39.9 秒（约 70× 时间、30× 数据效率）；手段含 Muon、现代架构（RoPE/QK-Norm/ReLU²）、U-Net 跳连、Polar Express、NorMuon、multi-token prediction、Bigram Hash Embedding、MUDD、FP8、ANVIL 等。局限：固定小规模/固定数据/系统技巧多；canonical token masking 等验证期技巧要警惕。
- **2026-10 线索（A3，仅 lead）**：博客称 #367 用 retrieval-augmented n-gram hints 把 39.9s 压到 6.7s（−83%）；属 speedrun 博客而非论文，且需核查 n-gram 表与验证集是否隔离，不作结论。
- **训练动力学仍是黑盒**（A1/A2）：DeepSeek-V4 承认压住 loss spike 的两个技巧（Anticipatory Routing、SwiGLU Clamping）有效但机理不明。启示：理论空间存在，也容易变成调参玄学。

## 3. 持续 / 在线 / 测试时学习

### 3.1 TTT 层（Sun et al. 2024，arXiv 2407.04620）

- **A0 摘要（v4）+ A1 细节**：隐藏状态 = 小模型（线性/TTT-Linear 或两层 MLP/TTT-MLP），每 token 对自监督损失做一步梯度更新。125M–1.3B 参数；更多 token 可持续降困惑度，Mamba 在 16k 后不再下降；TTT-MLP 显存 I/O 仍是挑战。
- 限制：TTT 层仍由外层预训练学习「如何在线更新」，不是无训练纯在线；P1 的 7.29 bpc 离它很远。

### 3.2 Nested Learning / HOPE（Google，NeurIPS 2025，arXiv 2512.24695）

- **A0 全文/附录核对**：模型 = 嵌套、多层/并行优化问题；提出 Delta Gradient Descent/Delta Momentum、多尺度动量 M3、自修改 Titans 与连续记忆系统（CMS，不同更新频率的 MLP 块）；合成 HOPE。语言模型从零预训练：760M/30B 与 1.3B/100B tokens，数据为 FineWeb-Edu + long-context 混合，32K 词表，AdamW，逐模型调 lr（§9.3）。Table 2（1.3B/100B）：Hope Wiki ppl 14.39、LMB ppl 10.08、常识 avg acc 58.04；Transformer++ 17.92/17.73/53.38；Samba*（attention+线性 RNN 混合）16.15/13.21/54.46。
- **公平性/口径**：按规模分组报告约 1.3B 参数与 100B tokens，但**未见逐 token FLOPs 或总训练算力匹配核算**，也**未见多种子方差**；HOPE 每 token 有多时间尺度更新开销，不能当同 FLOPs 证据。Table 6 消融（Hope 12.24 ppl/58.1 acc；w/o CMS 13.04/57.3；w/o DGD 13.41/56.5；w/o inner-projection q 12.19/57.4，略优于完整模型）也只有单点聚合值。
- **M3 与持续学习**：§7.2 明说 M3 是 proof-of-concept，有多动量计算开销、扩展到大网络有挑战；§9.7 在 140M/1.3B 上 M3 比 Muon 慢、与 AdaMuon 效率相当。旧库「M3 训练更快」「参数效率 +15%」在原文无依据，已删除。§9.2 的 Llama-3-8B/Llama-3B 实验是 CMS 改造后持续预训练 15B tokens，ICL 对照同样持续预训练 15B tokens。§10 明确灾难性遗忘「not solved in general」。
- **复现现状（A2，第三方仓库 README/DEVIATIONS.md，2026-08）**：写作时无官方代码。`smallhours19/nested-learning-hope` 自述在 30.6M/0.3B 规模复现，并记录 13 项偏离/欠定：默认矩阵记忆而非原文 Eq. 91 两层 MLP 深记忆；其 D1 实测原文深记忆 needle recall 更高（+0.36–0.38 bits/byte，约 3.6–4 个标准误）但多 14% 参数（单 seed/单规模）；CMS 各层学习率、momentum 系数、门控参数化、归一化、chunk 并行代数与发射相位等原文未写全或由实现者自选。属第三方记录，非官方确认，未覆盖论文规模。

### 3.3 In-Place Test-Time Training（ByteDance Seed + PKU，2026-04，arXiv 2604.06169）

- **A0 全文+附录**：把 Transformer MLP 的 `W_down` 当作 fast weights，chunk-wise 更新，目标为 LM 对齐的 next-token 预测（Conv1D 生成目标 + `W_target`）；文档边界重置 `W_down`；drop-in 默认每 6 层插入，Qwen3-4B 推理时对 ΔW 做 Frobenius 范数裁剪（τ=1e-5）。
- **drop-in（有持续训练成本）**：Qwen3-4B-Base 与 baseline 走同一持续训练课程（~20B tokens@32k + ~15B tokens@128k，AdamW lr 5e-6，第二阶段 YaRN；Table 6），Table 1 RULER avg：64k 78.7 vs 74.3、256k 43.9 vs 41.7（短上下文差距小）。Table 2 扩到 LLaMA-3.1-8B / Qwen3-14B-Base（各约 20B tokens@32k，无 YaRN）：64k +2.1 / +2.7。不是零成本 drop-in。
- **从零预训练**：500M/1.5B（20B/60B tokens、32k 序列、SWA 窗口 2048/4096）对照 GLA/DeltaNet/LaCT 等；4B（120B tokens、8k 上下文）Table 3：Full Attn RULER-16k 6.58→19.99；SWA RULER-8k 9.91→26.80、RULER-16k 5.07→7.57。**口径**：同 token 预算、同 SWA/Full 骨干的 token 级对照，未按训练 FLOPs 匹配（TTT 额外更新计算未在正文量化）。
- **消融（1.7B）**：TTT 层越多（状态越大）越好；chunk 512/1024 最优，1024 更高效；Conv1D 与 `W_target` 均必要。**开销**：图 4 在 H800、batch=1、8k–128k 上比较 prefill 吞吐/峰值显存，正文只称「negligible overhead」，无具体数字。
- **代码**：https://github.com/ByteDance-Seed/In-Place-TTT （Apache-2.0，2026-03 开源，基于 VeOmni；ICLR 2026 Oral；A0 仓库 README）。启示：长上下文/持续适应强，但依赖预训练底座或持续训练，主要收益不是训练总算力数量级下降。

### 3.4 MesaNet（arXiv 2506.05233，ICLR 2026）

- **A0 全文+附录**：将 in-context 回归在每步解到最优（chunkwise 并行的共轭梯度 CG）；SlimPajama 140M/440M/940M（≈1B）× 15B/50B tokens 从零预训练，PPL 低于同骨干 Transformer/Mamba2/xLSTM/DeltaNet/门控 DeltaNet，长上下文优势更明显；Table 10 为各规模/预算在 2048 序列上的 PPL。
- **口径**：G.3/G.4 同骨干参数量、同 token 预算、逐模型 peak LR 网格搜索（Table 8）；G.6 明说各模型速度大致可比、按平均估计、不区分模型成本（1B/50B 单次约 36h TPUv5，400M/15B 约 3–12h），**不是严格训练 FLOPs 匹配**。
- **代价**：推理需额外 k 步 CG，代价 O(k·n_a²)；k=0 退化为 GLA（k>0 才有别于 GLA，且是额外推理成本）；Fig 2 用 30/15 步；G.7 称 10 步足以获得主文优势；动态 stopping 可按误差容忍度分配测试时算力。启示：测试时算力换质量，赛道已工程化。

### 3.5 参数化记忆与缓存适配

- **SHINE（北大，arXiv 2602.06358；A0 全文）**：Qwen3-8B 冻结底座 + 超网络（Meta LoRA rank 128、生成 LoRA rank 8、M=148 个可学习 memory embeddings、4 层 M2P Transformer、最大上下文 1,150 tokens）；6B tokens 预训练（TransMLA 数据集，重构+补全）+ MQA/1QA 指令微调（8×A100）。Table 1 MS MARCO MQA：F1 55.6 vs In-Context 69.4、SFT 33.0、Naive 23.2；生成 LoRA 0.3s（一次性），生成 11.0s vs In-Context 14.2s。原文自述多轮对话随 QA 变长而下降（缺长上下文后训练）。依赖冻结底座 + 6B token 预训练超网络，不是从零。**代码更正**：原文声明代码在 https://github.com/MuLabPKU/SHINE （A0 原文；仓库内容未核）；旧二手/归档写的 `Yewei-Liu/SHINE` 与原文不符。
- **Microfitting（Interval，arXiv 2611.20258v1，2026-11-15；A0 全文）**：**不是 DeepSeek 论文**；作者 Nick Ryan、Peter A. Devine、Ben Sirb、Hannah Sansford、Alex Chiocchi（Interval）。底座为冻结的 DeepSeek V4 Flash（284B MoE），每个 adapter 是每层三个 shared-expert 投影上的 rank-16 LoRA；每篇文档独立适配器，参数隔离，服务时按文档匹配/加载对应 adapter（论文未提供自动路由机制）。内层：冻结 target-question generator 造 held-out 评估问题，训练问题由配方生成器 G_t 产出（不接触 held-out 问题/答案）；超网络初始化 LoRA，训练评估入缓存；外层 Φ 只采纳实测有提升的配方。EDO 相对基座 30.9%→37.5%→38.2%（3 轮×10 篇）；每文档 40 问为经验点；2×RTX PRO 6000 上 50 步从近 2h 降到 16.8 min（缓存填充 22.8s/步，热缓存 18.3s/步）。
  **作者承认的局限**：文档仅 2.2K–4K token；主序列 3 轮×10 篇、每条件 1 个训练种子、每轮 1 次 base-model run，单调提升只有 3 个样本，不能归因到单次配方修订；correctable-error 研究在配方间改变 V_{t,i}，是 adaptive targeting 而非固定 workload；部分收益来自更广任务适应；target-document/unrelated-document/shared-adapter 系统对照留待未来；未测用户问题分布漂移 U。Table 8：相关项 1–3 个时 corrected .70 / regressed .05，11–15 个时 .33 / .40；48 道整表计数题准确率近零。改善文档局部结构/检索操作，不提升长程串行推理。启示：把「持续学习」变为缓存管理 + 数据配方；依赖文档 ID，不是无边界。
- **LiT（arXiv 2611.41224v1，NTU/Fudan；A0 全文）**：随机稀疏坐标更新，不依赖低秩约束；Qwen3-4B / Qwen3-8B / Qwen3.5-9B 上匹配可训练参数（LoRA r=1，8B 约 2.7M 参数覆盖 36 层 252 个投影）；TRACE 8 任务顺序学习 OP 62.15/65.97/67.35 vs LoRA(r=1) 57.76/57.49/48.40，BWT −1.25 至 −1.87 vs LoRA 最低 −20.32；摘要称 sequential 遗忘最多减少 91.1%；独立训练后 merging 的合并退化最多减少 58.2%，merge 后平均准确率相对 LoRA +1.00/+5.01/+1.35（9B 66.45）；Qwen3-8B merging：HumanEval vanilla 64.63 / LoRA 7.32 / LiT 59.15，IFEval 43.81 / 12.38 / 32.16；预算扫描 p∈[3.33e-4, 1e-1] 内 LiT 超过 full fine-tuning；4B 可在单张 24GB RTX 4090D 上做 GRPO/DAPO RL；附录 E 对 Qwen3-8B sequential TRACE 做了 7-seed（42–48）复核。仍是预训练模型上的 PEFT/持续微调，不是从零。
- **MemoryBench（ICML 2026，PMLR v306；A0 摘要）**：面向 LLM 系统的记忆与持续学习基准（用户反馈模拟服务期学习）。说明方向已形成可比评测。

### 3.6 传统持续学习综述

- **ACM CSUR，arXiv 2406.06391（A1/A2）**：内部知识（连续预训练 3 类、连续微调 7 类）+ 外部知识（检索/工具）；四类技术：重放、正则、架构（Prompt/Prefix/LoRA/Adapter/MoE/扩展）、蒸馏；指标 AA/AIA、FGT/BWT、FWD。开放问题：灾难性遗忘、稳定性-可塑性、成本高。**没有任何方法在「无任务边界、从零预训练、总成本可核算」设定下被证明。**

## 4. 我们自己的探针（R，基线线索；协议问题见 open-problems）

- **P1（无反向传播在线 n-gram 混合）**：字符级中文语料（100k 字符，2472 字表），前 80%/后 20% 话题切分；在线评估段 7.29 bpc，冻结 8.27；均匀 11.27；约 75 FLOPs/字符；alpha=32, eta=0.05 在学习段选出。**该 7.29 是话题偏移划分的数字，不是同分布**（P0 同分布 n-gram online 为 6.7531）。整文件压缩参照 zlib 9.59 / bz2 7.69 / lzma 8.06（口径不同仅量级参照）。报告归档：[archive/exp/online P1 REPORT](../archive/experiments/online-learning-20261218/REPORT.md)。
- **离线 Transformer 锚点 v1（负结果）**：420k 参数、2 层、3 轮；训练 bpc 2.62 → 评估 bpc 14.22（比均匀还差），严重过拟合 + 分布偏移，不能当神经基线。
- **P1b（char GRU，258,600 参数）**：online 7.68 bpc（1.55e11 FLOPs 估计）vs offline 3 轮冻结 9.75（3.73e11）vs offline+online 8.48；仍不如 n-gram 7.29。**审计发现**：offline+online 从 `s=0` 重跑整个训练段（代码 bug，FLOPs 少算）；话题偏移使离线评估 OOD；单种子、单规模、无匹配总 FLOPs 曲线；预注册判据被事后改读。结论降级：只观察到「话题偏移下在线适应优于冻结」，不能证明从零在线学习可用。报告归档：[P1B_REPORT.md](../archive/experiments/online-learning-20261218/P1B_REPORT.md)。
- **P0 协议修复（2026-12-18 预注册，2026-12-19 完成；R，[REPORT.md](../experiments/20261218-protocol-repair/REPORT.md)）**：同分布段落 70/15/15 划分（train/val/test 72,529/15,176/12,465 字符；测试块目标 T=12,416）、非重叠块、显式在线流起点、3 scale（104k/237k/460k GRU）×3 种子×M=1/2/4/8/16×（Offline / Off+On / Pure online）+ n-gram（75/40 FLOPs/字符）+ topic-shift 压力划分（medium）。
  - **健全性**：三 scale Offline M=16 test 8.9837/8.4601/7.9399，均 < 均匀 11.2715，test−val（均值 vs seed0 val）−0.048/+0.013/−0.068，全过。
  - **同分布**：Pure online 仅在 M=1/2/4 三 scale 优于同预算 Offline（改善 +0.25–1.79 bpc，3/3 种子同向；M=1 三 scale 改善分别 +1.79/+1.44/+0.41），M=8 小规模 +0.1906 未达 0.2、其余无优势，M=16 反转（medium/large 差 +1.46/+2.98 bpc）。Off+On 仅在 M=2/4 稳定改善（+0.15–1.28 bpc，3/3），M=8/16 无稳定收益（M=16 转负）。低预算优势伴随在线条件实际 FLOPs 少约 7–33%（因 Offline batch 取整，对 Offline 有利；Offline 实际多 2–49%）。
  - **话题偏移**：Off+On 在 M=2/4/8/16 全部改善 +0.4112–0.9500 bpc 且 3/3 种子同向 → **旧 P1b 观察被支持为话题偏移适应效应**，不是同分布通用在线优势；同分布无同等收益。
  - **n-gram 强基线**：online 6.7531 bpc @ 6.37M FLOPs（75/字符）；全部 42 个神经条件均未达到；最好 large Offline M=16 7.9399 @ 564.55G = 88,574× n-gram online FLOPs，仍差 +1.1868 bpc；交叉所需倍数 >88,574×（未达到）。**在本探针设定下不能宣称神经在线学习优于强基线。**
  - 局限：100k 字符/字符 GRU/3 种子；实际 FLOPs 近似匹配（Offline 多 2–49%）；Pure online 只见 12,416 测试字符而 Offline 见 72,512 训练字符（数据多样性混淆）；topic-shift 复用同分布超参；首次运行因服务器重启中断，已用同源码重跑，未改判据（详见 `RUN_NOTES.md`）。

- **P0b 高预算纯在线崩溃诊断（2026-12-19 预注册并完成；R，[REPORT.md](../experiments/20261219-online-collapse/REPORT.md)）**：P0 同数据/划分/评估/FLOPs；medium (24,64,237k) / large (32,128,460k) × M=4/8/16 × seeds 0/1/2 × 4 臂（baseline / clip 1.0 / decay cosine 3e-3→3e-4 / replay 64-chunk FIFO 均匀有放回），固定 lr0=3e-3，无 val 调参；16 线程。
  - **复现门 6/6 PASS**：baseline 与 P0 Pure online 逐种子完全一致（medium 8.8855/8.9656/9.9198；large 8.7993/9.4295/10.9214）。
  - **无 recovery（预注册：M=16 Δ≥0.2、3/3 种子、M16≤M4）**：clip medium +0.0448 / large +0.0813（no-support）；decay +0.4236 / +0.7758（3/3，但 M16 仍 >M4 → positive-not-recovered）；replay medium −0.2446（0/3，no-support）/ large +0.5347（3/3，positive-not-recovered）→ **H_none（固定 lr0 单因素）**。
  - **decay 最强部分缓解**：M=16 两档 3/3 改善，M=8 也 +0.1257/+0.3943（3/3）；但 M=4 时 decay 比 baseline 差（8.9864/8.8270），固定余弦在短预算过度缩小早期步长。
  - **clip 单独不足**：M=16 有 83%–91% 步梯度范数 >1.0（最大 34.7/46.8），裁剪仅 +0.045/+0.081 bpc；与 AdamW 对全局梯度缩放近似不变（除 eps/weight decay）的推断一致。
  - **replay 非通用**：M=4/8 两档都变差；仅 large M=16 改善。绑定 cap=64、均匀有放回设计。
  - **对比**：M=16 最好 decay 仍差于同预算 P0 Offline（medium 9.4961 vs 8.4601；large 10.1456 vs 7.9399）；全场最好 8.7993（large M4 baseline）@137.13G 仍比 n-gram online 6.7531 @6.37M 差 +2.0461 bpc、21,515× FLOPs。
  - 局限：单语料/两 scale/固定 lr0/单规则超参/3 种子/无多重比较校正；首次运行被 60 分钟工具超时终止，加 checkpoint 后重跑，逻辑与判据未变（`RUN_NOTES.md`）。

- **P0c 预算归一化学习率剂量探针（2026-12-19 预注册并完成；R，[REPORT.md](../experiments/20261219-lr-dose/REPORT.md)）**：沿用 P0/P0b 同数据/划分/评估/FLOPs；medium (24,64,237k) / large (32,128,460k) × M=4/8/16 × seeds 0/1/2 × 3 臂（baseline / `dose_const`：`lr=lr0_ref·(4/M)` 常数、总剂量恒 1D / `dose_cos`：同峰值余弦 1→0.1、总剂量恒约 0.55D），固定 `lr0_ref=3e-3`、无 val 调参，`D=lr0_ref·194·4=2.328`；16 线程。
  - **双复现门全过**：baseline 6/6 与 P0b baseline 逐位一致（medium 8.8855/8.9656/9.9198；large 8.7993/9.4295/10.9214）；`dose_cos` M=4 2/2 与 P0b decay M=4 逐位一致（medium 8.9864 / large 8.8270）。
  - **预注册绝对恢复**（Δ16≥0.2、3/3 种子改善、M16≤M4，且 M16≤baseline M4）：`dose_const` medium Δ16=+1.2020（8.7177 vs 9.9198，3/3）、large +2.1542（8.7672 vs 10.9214，3/3）；`dose_cos` medium +1.0772（8.8426 vs 9.9198，3/3）、large +2.1868（8.7346 vs 10.9214，3/3）→ 4/4 `ABSOLUTE-RECOVERY`；**H_dose_const 支持、H_dose_cos 支持、H_none 不成立**。
  - **机制（推断，有直接操控支持）**：固定 `lr0` 下高预算崩溃主要是总 lr 剂量随 M 线性累积（baseline 1D/2D/4D；P0b decay 0.55D/1.1D/2.2D 仍线性增长，故只部分缓解）；按 1/M 归一化后 M=8/16 不再崩溃且 M=16 略优于 M=4 baseline。注意 AdamW weight decay 项也随 `Σlr` 缩放，本实验不能分离。
  - **日程对比（描述性）**：`dose_cos`（0.55D）vs `dose_const`（1D）差异小且随 scale 变号——medium 常数各 M 更好（0/3 种子 cos 更好）；large M=16 cos 略好（+0.0326，3/3），M=8 +0.0023（2/3）。总剂量不同，不能干净归因形状。
  - **边界**：M=16 仍差于同预算 P0 Offline（medium 8.7177 vs 8.4601；large 8.7346 vs 7.9399）；全场最好 8.7177（medium `dose_const` M16）@282.83G 仍比 n-gram online 6.7531 @6.37M 差 +1.9646 bpc、44,374× FLOPs；large 最好 8.7346 @548.53G（86,060×）。M=8 两剂量臂在两档也 3/3 种子优于 baseline。
  - 局限：单语料/两 scale/3 种子/固定 lr0/无 val 调参；仅两个剂量目标（1D 常数、0.55D 余弦），无中间剂量（如 1/√M、2D/4D）与干净形状对照、无 weight-decay-only/eps 对照；单次运行 1515.3 s 无中断。

## 5. 组合机会（假设，待检验）

- Microfitting 的参数隔离 + 效用数据配方 Φ × 无边界路由：能否自动决定新建/合并/改写记忆，而不靠文档 ID？
- Nested Learning 的多时间尺度 × 小规模 matched-budget：1–50M 参数上是否比 AdamW 样本效率高？
- Muon/正交化 × 在线更新规则（chunk 多步、裁剪、warmup）；先在同分布、匹配总 FLOPs 上验证。
- 数据配方/课程 × 从零预训练：只学「当前模型错但可纠正」的区域，是否省总 FLOPs？

## 待核验（详见 [INDEX.md](INDEX.md)）

HOPE 官方代码/独立复现（第三方 13 项偏离，未覆盖论文规模）；HOPE/MesaNet 多种子方差；In-Place TTT 图 4 精确开销数字；SHINE 仓库内容；modded-nanogpt 逐记录归因与 n-gram hints 泄漏核查；LLaDA 2.0/DiffusionGemma 训练效率；Qwen3.5/INTELLECT-2/3 原文。
