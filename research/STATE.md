# 当前状态

更新：2026-12-18（治理与文档重构之后）。本文件只保留当前事实与下一步；细节在链接里。

## 阶段

- 已完成：S0 第一版全景调研与知识库；仓库治理重构（规则、知识、归档、启动集压缩）；六篇关键论文原文核验并写回（HOPE、In-Place TTT、MesaNet、Microfitting、LiT、SHINE）。
- 正在进行：**修复测量底座**（P0 协议修复实验运行中）。路线未锁定。
- 当前工作押注（暂定，随时可推翻）：先让比较可信；再在小规模上用 matched-budget 实验找能降低「达到同等 bpc 所需总 FLOPs」的学习规则、架构或数据方法；在强基线上不占优的机制立即淘汰。

## 已核实的决策相关事实

- 前沿效率大数字是**推理/长上下文/通信侧**：DeepSeek-V4 在 1M 上下文把单 token FLOPs 压到 V3.2 的 27%（Pro）/10%（Flash），KV cache 到 10%/7%；不是训练总算力下降。详见 [knowledge/architecture.md](knowledge/architecture.md)。
- Muon 类优化器已在万亿参数生产验证；稳定化方案不止一条。小规模可验证，但赛道拥挤。
- 去中心化从零训练在 10B/1T token（INTELLECT-1）可行，但离前沿远；INTELLECT-3 是集中集群后训练。纯软件团队暂不能靠聚合算力翻盘。
- 硬件/非反向传播仍无法规模化到反向传播水平；只跟踪。
- 2026 年持续/在线学习已很活跃（六篇已核原文，详见 [learning.md](knowledge/learning.md)）：In-Place TTT（A0 全文：drop-in 需 ~20B@32k+15B@128k 持续训练；从零 500M–4B 同 token 预算有长上下文增益，未按 FLOPs 匹配；代码 Apache-2.0 已开源）、MesaNet（A0 全文：140M–940M × 15B/50B 同 token 预算、非严格 FLOPs 匹配；推理额外 k 步 CG，O(k n_a²)）、HOPE/Nested Learning（A0 全文：1.3B/100B acc 58.04 vs Transformer++ 53.38；无 FLOPs 匹配、无种子方差；M3 自称 proof-of-concept 且比 Muon 慢；无官方代码，第三方记录 13 项偏离）、SHINE（A0 全文：冻结 Qwen3-8B + 6B token 超网络，max context 1,150 token，MS MARCO MQA F1 55.6 vs In-Context 69.4）、Microfitting（Interval，A0 全文：冻结 DeepSeek V4 Flash 284B + 文档级 rank-16 LoRA 缓存，3 轮×10 篇、1 seed，只改善局部结构）、LiT（A0 全文：Qwen3-4B/8B/3.5-9B PEFT，TRACE sequential 遗忘最多 −91.1%）、MemoryBench（A0 摘要）。**所有大收益都依赖预训练底座、超网络、按文档匹配、任务边界、长上下文持续训练或额外推理算力；「从零、无边界、总成本下降」的窄空白仍在，但已不冷清。**
- 我们自己的 P1/P1b 不能当路线依据：P1 n-gram 在线 7.29 bpc（约 75 FLOPs/字符）；P1b 在线 GRU 7.68 vs 离线 9.75 只说明话题偏移下在线适应胜过冻结，且 offline+online 条件存在起点 bug（从 s=0 重跑训练段）、单种子、单规模。详见 [knowledge/open-problems.md](knowledge/open-problems.md) 与归档 [P1B_REPORT.md](archive/experiments/online-learning-20261218/P1B_REPORT.md)。

## 活跃问题

1. **测量**：同分布划分下，离线 GRU/Transformer、离线+在线适应、纯在线、n-gram 的 bpc–总 FLOPs 曲线各是什么？离线锚点在同分布验证上是否健康？
2. **从零可迁移性**：六篇原文里哪些机制不依赖预训练底座/超网络/按文档匹配？In-Place TTT 与 MesaNet 有从零版本但未按训练 FLOPs 匹配；Microfitting 的 Φ 未在从零验证。
3. **机制候选**（等 P0 结果后再选，不预设）：在线更新规则（chunk 多步/裁剪/正交化/fast-weight）、多时间尺度、数据配方课程、架构与记忆。

## 下一步

1. 等 `experiments/20261218-protocol-repair/` 完成：按预注册判据分析 → 写 `REPORT.md` → 更新本文件与 `DECISIONS.md`。
2. 根据 P0 结果选下一机制探针（在线更新规则 / 数据配方 / 架构记忆），不直接扩大规模。
3. 按 [knowledge/INDEX.md](knowledge/INDEX.md) 待核验队列推进：HOPE 官方复现与种子方差、MesaNet 多种子方差、SHINE 仓库内容、modded-nanogpt 归因等。

## 已知坑

- 100k 字符事实型语料只是探针，不能外推为「通用 LLM 学习律」；第二轮需引入第二个公开语料（目标 1MB 级字符文本）。
- 不要用 P1b 的旧结论；不要跨口径比较训练 FLOPs、推理 FLOPs、KV、通信和 speedrun 墙钟。
- 启动时不要加载 `archive/`。
