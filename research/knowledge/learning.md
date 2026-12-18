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

- **A0 摘要**：模型 = 嵌套、多层/并行优化问题；Adam/SGD-Momentum 可视为压缩梯度信息的联想记忆；提出更表达力的优化器、自修改学习模块、连续记忆系统（CMS，不同更新频率的记忆块）；合成 HOPE，声称在语言建模、知识注入、few-shot、持续学习、长上下文上有初步结果。
- **A1 数字（原文未读）**：二手称 1.3B 上 HOPE 平均准确率 58.04% vs Transformer 53.38%，ppl 14.39 vs 17.92，参数效率 +15%；M3 优化器训练更快。**不得当结论。**
- **复现现状**：第三方复现仓库自述写作时无官方代码，并记录了多处偏离（例如仅矩阵形式可精确 chunk-parallel、可用性等）；未见独立复现。公平性（同数据/同算力）与训练成本待核。

### 3.3 In-Place Test-Time Training（ByteDance Seed + PKU，2026-04，arXiv 2604.06169）

- **A0 摘要/正文片段**：把 Transformer MLP 的最终投影（W_down）当作适应性 fast weights，可用 chunk-wise 更新、与 next-token prediction 对齐的目标；可 drop-in 到已有 LLM。摘要称 4B 模型在 128k 上下文上表现更好，从零预训练 500M/1.5B/4B 一致优于 TTT 类方法；文档边界重置 fast weights 以防上下文泄漏。
- **A2 细节**：drop-in 实验在 Qwen3-4B-Base 上做了约 20B tokens@32k + 15B tokens@128k 持续训练；4B 从零对比含 GLA、DeltaNet、LaCT 等。启示：这是直接竞争者，不是「冻结底座、零成本」；主要收益在长上下文/适应，非训练总算力数量级下降。

### 3.4 MesaNet（arXiv 2506.05233，ICLR 2026）

- **A0 摘要**：把 in-context 回归目标在每个时间点解到最优（用 chunkwise 并行的共轭梯度），到十亿参数级；在 SlimPajama 上（据论文摘要/正文）140M/440M/1B 从零预训练，ppl 低于同底座 Transformer/Mamba2/xLSTM/DeltaNet/门控 DeltaNet，尤其长上下文任务。**代价：推理时额外 FLOPs**（动态 CG 步数；可用停止准则在质量接近固定 30 步时把平均步数降到约 9）。
- 启示：属于「测试时花算力换质量」，不是训练算力下降；它证明从零可训练，也证明该赛道已工程化。

### 3.5 参数化记忆与缓存适配

- **SHINE（北大，2026，arXiv 2602.06358；A2）**：超网络（复用底座 LLM 的 memory embeddings + M2P Transformer）一次前向把文本变成该 LLM 的 LoRA；预训练 6B token（重建+补全）+ 指令微调；二手称在 SQuAD 等 6 个 QA 数据集接近/部分超过 in-context 学习，远超测试时训练。依赖冻结底座 + 预训练超网络，不是从零学习；代码/仓库地址待核。
- **Microfitting（DeepSeek，2026-11，arXiv 2611.20258；A0/A1）**：底座冻结（DeepSeek V4 Flash 284B），每篇文档独立 LoRA（参数隔离 + 文档 ID 路由，天然无遗忘）；内层由生成器造约 40 个合成问答、超网络初始化 LoRA、训练评估入缓存；外层配方优化器 Φ 按评估迭代数据配方（哪些题型基座错但适配器能改对）。EDO 相对基座 30.9%→37.5%→38.2%（3 轮）；每文档 40 问是经验点；2×RTX PRO 6000 约 16.8 分钟/50 步。**局限（作者承认）**：文档仅 2.2K–4K token、3 轮×10 篇、每条件 1 种子；缺严格对照；查询分布漂移未测；只学局部结构，不提升长程推理/计数。启示：把「持续学习」变为缓存管理 + 数据配方；依赖文档 ID，不是无边界；Φ 的效用驱动数据配方可能迁移到从零课程。
- **LiT（arXiv 2611.41224；A0 摘要）**：随机稀疏坐标更新，不依赖低秩约束；在匹配可训练参数预算下，持续学习和 RL 设置都优于 LoRA；TRACE 上最多 +18.95 分，合并独立更新时遗忘相对降低最多 58.2%。仍是基于预训练模型的 PEFT/持续微调，不是从零。
- **MemoryBench（ICML 2026，PMLR v306；A0 摘要）**：面向 LLM 系统的记忆与持续学习基准（用户反馈模拟服务期学习）。说明方向已形成可比评测。

### 3.6 传统持续学习综述

- **ACM CSUR，arXiv 2406.06391（A1/A2）**：内部知识（连续预训练 3 类、连续微调 7 类）+ 外部知识（检索/工具）；四类技术：重放、正则、架构（Prompt/Prefix/LoRA/Adapter/MoE/扩展）、蒸馏；指标 AA/AIA、FGT/BWT、FWD。开放问题：灾难性遗忘、稳定性-可塑性、成本高。**没有任何方法在「无任务边界、从零预训练、总成本可核算」设定下被证明。**

## 4. 我们自己的探针（R，基线线索；协议问题见 open-problems）

- **P1（无反向传播在线 n-gram 混合）**：字符级中文语料（100k 字符，2472 字表），前 80%/后 20% 话题切分；在线评估段 7.29 bpc，冻结 8.27；均匀 11.27；约 75 FLOPs/字符；alpha=32, eta=0.05 在学习段选出。整文件压缩参照 zlib 9.59 / bz2 7.69 / lzma 8.06（口径不同仅量级参照）。报告归档：[archive/exp/online P1 REPORT](../archive/experiments/online-learning-20261218/REPORT.md)。
- **离线 Transformer 锚点 v1（负结果）**：420k 参数、2 层、3 轮；训练 bpc 2.62 → 评估 bpc 14.22（比均匀还差），严重过拟合 + 分布偏移，不能当神经基线。
- **P1b（char GRU，258,600 参数）**：online 7.68 bpc（1.55e11 FLOPs 估计）vs offline 3 轮冻结 9.75（3.73e11）vs offline+online 8.48；仍不如 n-gram 7.29。**审计发现**：offline+online 从 `s=0` 重跑整个训练段（代码 bug，FLOPs 少算）；话题偏移使离线评估 OOD；单种子、单规模、无匹配总 FLOPs 曲线；预注册判据被事后改读。结论降级：只观察到「话题偏移下在线适应优于冻结」，不能证明从零在线学习可用。报告归档：[P1B_REPORT.md](../archive/experiments/online-learning-20261218/P1B_REPORT.md)。

## 5. 组合机会（假设，待检验）

- Microfitting 的参数隔离 + 效用数据配方 Φ × 无边界路由：能否自动决定新建/合并/改写记忆，而不靠文档 ID？
- Nested Learning 的多时间尺度 × 小规模 matched-budget：1–50M 参数上是否比 AdamW 样本效率高？
- Muon/正交化 × 在线更新规则（chunk 多步、裁剪、warmup）；先在同分布、匹配总 FLOPs 上验证。
- 数据配方/课程 × 从零预训练：只学「当前模型错但可纠正」的区域，是否省总 FLOPs？

## 待核验（详见 [INDEX.md](INDEX.md)）

HOPE 全文与公平性；In-Place TTT 开销/表格；SHINE 原文；Microfitting 原文复核；MesaNet 训练 FLOPs 匹配；modded-nanogpt 逐记录归因；LLaDA 2.0/DiffusionGemma 训练效率。
