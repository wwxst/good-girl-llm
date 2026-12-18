# 当前状态

更新：2026-12-18（治理与文档重构之后）。本文件只保留当前事实与下一步；细节在链接里。

## 阶段

- 已完成：S0 第一版全景调研与知识库；仓库治理重构（规则、知识、归档、启动集压缩）。
- 正在进行：**修复测量底座**（并列进行关键原文核验）。路线未锁定。
- 当前工作押注（暂定，随时可推翻）：先让比较可信；再在小规模上用 matched-budget 实验找能降低「达到同等 bpc 所需总 FLOPs」的学习规则、架构或数据方法；在强基线上不占优的机制立即淘汰。

## 已核实的决策相关事实

- 前沿效率大数字是**推理/长上下文/通信侧**：DeepSeek-V4 在 1M 上下文把单 token FLOPs 压到 V3.2 的 27%（Pro）/10%（Flash），KV cache 到 10%/7%；不是训练总算力下降。详见 [knowledge/architecture.md](knowledge/architecture.md)。
- Muon 类优化器已在万亿参数生产验证；稳定化方案不止一条。小规模可验证，但赛道拥挤。
- 去中心化从零训练在 10B/1T token（INTELLECT-1）可行，但离前沿远；INTELLECT-3 是集中集群后训练。纯软件团队暂不能靠聚合算力翻盘。
- 硬件/非反向传播仍无法规模化到反向传播水平；只跟踪。
- 2026 年持续/在线学习已很活跃：In-Place TTT（4B，从零预训练 500M–4B 有增益）、MesaNet（ICLR 2026，140M–1B，推理多花 FLOPs）、HOPE/Nested Learning（NeurIPS 2025，当时无官方代码）、SHINE（超网络生成 LoRA）、LiT（稀疏坐标 PEFT）、MemoryBench。**所有大收益都依赖预训练底座、超网络、文档 ID、任务边界或额外推理算力；「从零、无边界、总成本下降」的空白仍在，但已不冷清。**
- 我们自己的 P1/P1b 不能当路线依据：P1 n-gram 在线 7.29 bpc（约 75 FLOPs/字符）；P1b 在线 GRU 7.68 vs 离线 9.75 只说明话题偏移下在线适应胜过冻结，且 offline+online 条件存在起点 bug（从 s=0 重跑训练段）、单种子、单规模。详见 [knowledge/open-problems.md](knowledge/open-problems.md) 与归档 [P1B_REPORT.md](archive/experiments/online-learning-20261218/P1B_REPORT.md)。

## 活跃问题

1. **测量**：同分布划分下，离线 GRU/Transformer、离线+在线适应、纯在线、n-gram 的 bpc–总 FLOPs 曲线各是什么？离线锚点在同分布验证上是否健康？
2. **原文核验**：HOPE/Nested Learning 的公平性与成本；In-Place TTT 的训练/推理开销表；Microfitting 的数据配方 Φ 是否有从零可迁移性；MesaNet 的训练算力口径。
3. **机制候选**（等 1/2 结果后再选，不预设）：在线更新规则（chunk 多步/裁剪/正交化/fast-weight）、多时间尺度、数据配方课程、架构与记忆。

## 下一步

1. **实验 `experiments/20261218-protocol-repair/`（进行中）**：修复 `online_stream` 起点 bug；同分布主划分 + 话题偏移压力划分；3 个规模 × ≥3 seeds × 匹配总 FLOPs；n-gram / 离线 / 离线+在线 / 纯在线。退出标准：基线曲线可复现、离线锚点通过健全性检查。
2. 并行做关键原文核验并更新 `knowledge/`（HOPE、In-Place TTT、Microfitting、MesaNet、LiT）。
3. 根据结果在 `DECISIONS.md` 记录下一探针选择（例如在线优化规则 vs 数据配方）；不直接扩大规模。

## 已知坑

- 100k 字符事实型语料只是探针，不能外推为「通用 LLM 学习律」；第二轮需引入第二个公开语料（目标 1MB 级字符文本）。
- 不要用 P1b 的旧结论；不要跨口径比较训练 FLOPs、推理 FLOPs、KV、通信和 speedrun 墙钟。
- 启动时不要加载 `archive/`。
