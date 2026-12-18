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
