# 03 架构：Transformer 替代路线与稀疏/条件计算

## Subquadratic（SubQ）/ SSA 亚二次稀疏注意力（2026-05）

- **来源**：DeepTech 报道《号称1200万token上下文的模型来了，数据亮眼但疑点重重》（2026-05-06，https://baijiahao.baidu.com/s?id=1864482013561069642）；公司官方博客与 X 帖（未直接读）
- **状态**：二手深度报道全文
- **公司声称**：首个完全基于 SSA（Subquadratic Sparse Attention）的前沿模型；1200 万 token 上下文；1M token 时比 FlashAttention-2 快 52 倍；RULER 128K 95.0%；SWE-Bench Verified 81.8%；MRCR v2 研究版 83 / 生产版 65.9；API 成本不到 Claude Opus 5%；2,900 万美元种子轮、估值 5 亿美元、团队 13 人。
- **质疑（关键，逐条记下）**：
  1. 前 OpenAI 成员 Will Depue 指其"几乎肯定是对 Kimi 或 DeepSeek 稀疏注意力的微调"；Whedon 数小时后部分承认用了开源模型权重作起点（"基于目前资金规模和公司阶段的选择"）。
  2. 清华交叉信息研究院博士游嘉诚：线性内存不是 SSA 独有，FlashAttention 早已做到；把"线性扩展"列为三大独有优势不成立。
  3. **选择机制的循环论证**：要判断某 token 无信号必须先把它与 query 比较，代价正是 O(n²) 的来源。可能靠轻量 indexer（类似 DeepSeek Sparse Attention，其 indexer 自身仍是 O(n²)，只是常数小一个量级），或靠学出来的 gating——后者在 phonebook 这类"信息位置完全不可预测"的任务上注定失败。
  4. 12M token 没有完整 benchmark，只有 needle-in-a-haystack 92.1%（最简单的长上下文测试）；RULER/MRCR/SWE-Bench 都来自 1M-Preview 版本。
  5. 未公布模型卡、无独立复现；发布剧本与 Magic.dev 2024 年 LTM-2-mini（1 亿 token、1000× 效率、融资超 5 亿美元、到 2026 年初无第三方复现）高度同构。
- **相关技术边界（报道中提到的既有事实）**：
  - Kimi Linear 是混合结构：3/4 层线性注意力 + 1/4 层仍用平方复杂度 MLA；作者承认纯线性版本"在精确记忆检索和精确复制上仍然吃力"。
  - DeepSeek Sparse Attention 的 lightning indexer 自身仍是 O(n²)，复杂度被搬了位置。
  - Mamba / RWKV 在 FLOP 层面线性，但前沿规模下游任务跑不过标准注意力，至今没有前沿 LLM 单独使用。
- **启示**：这是"架构革命"叙事里最新的高调案例，但**核心矛盾（选择需要比较、比较是平方）没有被解决**；不要把融资新闻当技术结论。真正可做的问题：如何在不做全对比较的前提下近似"哪些位置值得精确注意"，且在精确检索任务上不崩。

## 混合架构与线性注意力

- **来源**：同上报道转述的 Kimi Linear、DeepSeek Sparse Attention、Mamba/RWKV 事实
- **状态**：二手
- **启示**：线性注意力/SSM 的真实位置是"混合"（大部分层便宜、少数层保留精确注意力）；纯线性在精确检索/复制上有硬伤。**待精读**：Kimi Linear 论文、DeepSeek-V3.2/V4 技术报告里的 sparse attention 细节。

## MoE：容量与计算解耦（已被工业验证）

- **来源**：INTELLECT-3（arXiv 2512.16144，2025-12）：106 亿总参数 / 12 亿活跃参数（约 8.8:1）；DeepSeek 系 MoE（V3 671B/37B 活跃等，待精读原文）
- **状态**：二手
- **启示**：参数容量 ≠ 每 token FLOPs 已被大规模验证（这是 H3 的现实证据）；但 MoE 省的是推理/训练 FLOPs 的常数，不是"数量级"；且路由/负载均衡/通信带来新成本。

## 深度、循环与条件计算

- **线索**：modded-nanogpt 用了 depth reduction、U-net/MUDD 跳连、共享/成对头、multi-token prediction 等——说明"层数/宽度/连接方式"在固定小规模下还有大量可榨空间。
- **待调研**：looped/共享深度 Transformer（Universal Transformer 系）、自适应深度（早退/按 token 分配计算）、扩散语言模型、energy-based LM。
- **本仓库相关**：`research/adaptive-depth-20261213/` 是小型合成任务上的自适应深度探针（阈值策略几乎不省算力，见该报告）——负结果。

## 组合机会（待验证）

- 稀疏注意力 × 显式可寻址记忆：把"精确检索"交给外部记忆/索引，把注意力留给推理——绕过"selection 循环"的一条思路。
- 混合线性注意力 × 在线学习：便宜层负责短期记忆，精确层只处理被检索到的位置。

## 第二轮补充：前沿开源模型的实际架构选择（2026-12-18）

### DeepSeek-V4（2026-04-24 技术报告；1.6T / 284B 两个版本）

- **来源**：量子位深度报道（https://baijiahao.baidu.com/s?id=1863411006344022997 ，2026-04-25）；技术报告原文未读
- **状态**：二手深度报道
- **架构**：V4-Pro 1.6T 总参数/49B 活跃，61 层，hidden 7168；V4-Flash 284B/13B 活跃，43 层，hidden 4096；MoE 1 shared + 256/384 routed experts，每 token 激活 6 个；上下文 1M。
- **混合注意力 CSA + HCA 交替**：
  - CSA（Compressed Sparse Attention）：先把每 m 个 token 的 KV 压成一块（带学习权重的 attention-like 压缩），再用轻量 lightning indexer 选 top-k 压缩块（继承自 V3.2 的 DSA），在选中块上做 core attention；1M 序列只需 attend 1024 个压缩块；head dim 512 + 分组输出投影。
  - HCA（Heavily Compressed Attention）：压缩率 m'=128，压完直接对所有压缩 KV 做 dense attention，负责长距离全局汇总。
  - 辅助：Q/KV RMSNorm、Partial RoPE（只对最后 64 维，输出端加位置 -i 的 RoPE 抵消）、滑动窗口 128 token 分支、attention sink。
- **mHC（流形约束超连接）**：残差流从 1 条变 n_hc 条并行通道，混合矩阵 B 约束到双随机矩阵（Birkhoff polytope），Sinkhorn-Knopp 20 次迭代，A/C 用 Sigmoid 有界；fused kernel + 选择性重计算后 wall-time 开销约 6.7%。
- **效率数字**：1M 场景下 V4-Pro 单 token FLOPs 只有 V3.2 的 **27%**，KV cache 只有 **10%**；训练数据 32T/33T token（V3 14.8T）；序列长度 4K→16K→64K→1M 四段课程，前 1T token dense warmup。
- **性能与差距（V4-Pro-Max）**：SimpleQA-Verified 57.9（K2.6 36.9、GLM-5.1 38.1）；Codeforces 3206（GPT-5.4 3168）；HLE 37.7（Gemini-3.1-Pro 44.4、Opus-4.6-Max 40.0）；官方称落后最前沿闭源 3–6 个月。**V4-Flash-Max 仅 13B 活跃参数就能打平 GPT-5.2 / Gemini-3.0-Pro**（效率最极致的推理模型之一）。
- **作者自述局限**：为长文效率采取"相对激进的架构设计"，保留大量已验证组件导致架构复杂，未来要"精简到最本质的部分"；Engram 条件记忆模块没进 V4（留给 V5）。
- **启示**：
  - 前沿的真实效率进步是"**删**"出来的：MLA→CSA/HCA 每代都在砍 KV cache 与注意力计算量；1M 上下文从不可持续变成可承担。
  - 这条路线是**推理侧/长上下文效率**的数量级改进（FLOPs 27%、KV 10%），不是"训练总算力降 1000×"；但它是工业界公认的下一步方向（混合压缩注意力 + 稀疏选择 + 系统优化）。
  - "选择循环"问题依然存在：lightning indexer 的复杂度被转移到哪里、top-k 块选择丢不丢信息，是待精读技术报告的要点。

### Qwen3.5（2026-02-16，阿里）

- **来源**：百度百科词条"混合注意力机制"（二手）
- **架构**：Gated DeltaNet + Gated Attention 混合注意力 + MoE；397B-A17B 与 1T+ 的 Qwen3-Max-Base 表现相当；32K 上下文解码吞吐是 Qwen3-Max 的 8.6 倍，256K 时最高 19 倍；开源 397B-A17B / 35B-A3B / 122B-A10B / 27B；原生多模态。
- **启示**：混合线性注意力（DeltaNet 类）已是国产旗舰的默认选择，不再是实验室玩具。

### Kimi Linear（2025-10-31，月之暗面）

- **来源**：百度百科词条 + 知乎解读（二手）
- **架构**：Kimi Delta Attention（KDA，精细化门控的线性注意力）+ MLA 按 3:1 混合；48B 总参数 / 3B 活跃 MoE；1.4T token 预训练；KV cache 减少 75%，百万上下文解码吞吐 6×、预填充 2.9×；在通用知识/推理/中文任务上优于 MLA 和 hybrid GDN-H 基线；技术报告、代码、checkpoint 全开源。
- **启示**：3:1 混合是"线性为主 + 少量全注意力兜底"的现实折中；值得关注其后续（2026）是否被更大规模采用。

### 扩散语言模型（非自回归路线）

- **来源**：百度百科"掩码扩散语言模型"、CSDN 报道（二手）
- **事实**：LLaDA（2025-02，8B，掩码离散扩散，证明扩散 LM 可扩展到 8B 并在上下文学习/指令遵循上媲美自回归）；LLaDA 2.0（2025-12，做到千亿体量）；DiffusionGemma（2026-06，Google 开源 26B MoE 扩散 LM，称推理加速 4×）；Mercury、Gemini Diffusion（商业，Gemini Diffusion 到 2025 年中仍在 waitlist）。
- **局限**：该领域"训练与推理层面仍处早期"（LLaDA 作者自述，2025-12）；并行解码的一致性、训练效率与自回归的差距待精读。
- **启示**：扩散 LM 改变的是**生成方式（并行解码）**，不直接解决训练算力；但"任意顺序去噪"可能带来训练信号密度/推理成本的新权衡——列入待调研。
