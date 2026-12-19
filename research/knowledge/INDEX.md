# 技术知识库索引

更新：2026-12-19。先读本页，按需进入主题文件。本库只放可追溯的技术证据，不放路线命令；路线判断在 [../DECISIONS.md](../DECISIONS.md) 与 [../STATE.md](../STATE.md)。

## 证据等级

| 等级 | 含义 |
|---|---|
| **A0** | 已直接核对论文摘要或正文页面（条目注明摘要/全文） |
| **A1** | 多源二手一致，原文未核对 |
| **A2** | 单源二手/新闻报道，待核对 |
| **A3** | 博客、传闻、未验证线索（只作 lead，不作结论） |
| **R** | 本仓库实测/复现 |

口径必须随数字记录：训练 FLOPs / 推理 FLOPs / KV cache / 通信量 / 墙钟 / 参数量 / tokenizer / 基线。**不同口径不直接比较。**

## 主题文件

| 文件 | 内容 |
|---|---|
| [landscape.md](landscape.md) | 全景矩阵（规范化口径）：各方向实际改进了什么、是否从零适用、瓶颈 |
| [learning.md](learning.md) | 算法进步速率、优化器、持续/在线学习、TTT、参数化记忆、数据配方、我们的 P0/P1/P1b |
| [architecture.md](architecture.md) | Transformer 替代/混合线性注意力、稀疏选择、MoE、条件计算、扩散 LM |
| [compute.md](compute.md) | 光/神经形态/非反向传播、低通信与去中心化训练 |
| [open-problems.md](open-problems.md) | 失败案例、本仓库负结果、未解核心问题、反自欺清单、待核验队列 |

## 截至 2026-12-19 的硬结论（附等级）

1. **没有已核实证据表明训练大模型的算力需求已被改变一个数量级。** 已核实的大幅改进都在推理/长上下文/通信侧或固定小基准竞赛。前沿效率数字：DeepSeek-V4 在 1M 上下文单 token FLOPs 为 V3.2 的 27%（Pro）/10%（Flash），KV cache 10%/7%（A0，据技术报告数据）。详见 architecture.md。
2. **Muon 类优化器已在万亿参数级使用**（Kimi K2、DeepSeek-V4，A0/A1）；但收益是常数倍且赛道拥挤。
3. **去中心化从零训练在 10B/1T token 级可行**（INTELLECT-1：最多 14 节点跨三洲、30 个算力提供者、83–96% 计算利用率、36.2–41.4% MFU，A0 摘要），但规模离前沿远；INTELLECT-3 是 512×H200 集中集群 + 开源底座后训练（A2）。「从零 + 去中心化 + 前沿规模」无证据。
4. **硬件/非反向传播仍无法规模化到反向传播水平**（Nature 2025 综述，A0 摘要）：物理神经网络仍限于实验室小规模演示。
5. **2026 年持续/在线学习是活跃赛道，不是空白**：In-Place TTT（arXiv 2604.06169，A0 全文：Qwen3-4B-Base 需 ~20B@32k+15B@128k 持续训练才得 RULER 64k 78.7 vs 74.3；从零 500M–4B 同 token 预算有长上下文增益；代码 Apache-2.0 已开源；训练 FLOPs 未匹配、prefill 开销仅图 4 定性称可忽略）、MesaNet（arXiv 2506.05233，ICLR 2026，A0 全文：140M–940M × 15B/50B 同 token 预算，非严格 FLOPs 匹配；推理 k 步 CG 代价 O(k n_a²)，k=0 退化 GLA）、HOPE/Nested Learning（NeurIPS 2025，A0 全文：1.3B/100B 上 acc 58.04 vs Transformer++ 53.38，但算力未逐 token 匹配、无种子方差；M3 自称 proof-of-concept 且比 Muon 慢；无官方代码，第三方记录 13 项偏离）、SHINE（A0 全文：Qwen3-8B 底座 + 6B token 超网络，max context 1,150 tokens；MS MARCO MQA F1 55.6 vs In-Context 69.4、SFT 33.0）、Microfitting（Interval，A0 全文：冻结 DeepSeek V4 Flash 284B + 文档级 rank-16 LoRA 缓存，2.2K–4K token 文档、3 轮×10 篇、1 seed；作者承认需更多对照、未测 workload 漂移）、LiT（A0 全文：Qwen3-4B/8B/3.5-9B PEFT，TRACE sequential 遗忘最多 −91.1%，merge 退化最多 −58.2%）、MemoryBench（A0 摘要）。**所有大收益都依赖预训练底座、超网络、文档 ID、任务边界、长上下文持续训练或额外推理算力；「从零、无边界、总成本下降」的窄空白仍在。**
6. **本仓库 P0/P0b/P0c（R）**：P0（[REPORT](../experiments/20261218-protocol-repair/REPORT.md)）健全性通过；低预算 Pure online/Off+On 优于同预算 Offline，高预算反转；topic-shift Off+On +0.41–0.95 bpc（3/3）。P0b（[REPORT](../experiments/20261219-online-collapse/REPORT.md)）复现门 6/6；固定 lr0 下 clip/decay/replay 无规则达 recovery，H_none；decay 最强部分缓解。P0c（[REPORT](../experiments/20261219-lr-dose/REPORT.md)）双复现门 6/6+2/2；dose_const（总剂量恒 1D）/dose_cos（恒 0.55D）在 medium/large M=16 均 ABSOLUTE-RECOVERY（Δ16 +1.08–+2.19 bpc，3/3）→ 固定 lr0 崩溃主因是总 lr 剂量累积；但 M=16 仍差于同预算 Offline（8.46/7.94），**n-gram online 6.7531 @6.37M 仍强于全部神经条件（最好 8.7177 @282.83G=44,374×，差 +1.9646 bpc）**。P1/P1b 仅作历史线索。详见 [learning.md](learning.md) §4 与 [open-problems.md](open-problems.md)。

## 本轮修正（相对旧知识库）

- DeepSeek-V4 旧库只记了 27%；补全 Flash 10%、KV 10%/7%。
- 更正 INTELLECT-3 参数口径：采用 106B 总 / 12B 活跃（A2，待原文核对）。
- 六篇论文已核全文升 A0，补齐数字、口径与作者承认的局限；HOPE 旧「参数效率 +15%」「M3 更快」原文无据已删；Microfitting 归属改为 Interval（非 DeepSeek）。
- P1b 结论降级为「协议无效，仅话题漂移观察」；2026-12-19 P0/P0b/P0c 完成（见上），P1b 话题偏移观察升级为有边界 R 证据。
- 新增「从零适用性」维度：对已有预训练模型有效的后处理/超网络 ≠ 从零可迁移。
- 旧版知识库完整保留在 [archive/docs/pre-refactor-20261218/knowledge/](../archive/docs/pre-refactor-20261218/knowledge/README.md)。

## 待核验/缺口（下一轮）

- HOPE 官方代码/论文规模独立复现；HOPE、MesaNet 的多种子方差；In-Place TTT 图 4 精确开销数字；SHINE 仓库内容（原文链接 `MuLabPKU/SHINE`）；Microfitting 从零可迁移性（原文未测）。
- modded-nanogpt 逐记录 PR 归因；2026-10「retrieval-augmented n-gram hints 6.7s」仅博客（A3），需查是否泄漏验证集。
- LLaDA 2.0 / DiffusionGemma、Qwen3.5、INTELLECT-2/3 原文；2026 神经形态进展；港大 ICML 2026 300+ 任务工作；Doc-to-LoRA、HY-WU。
- 我们自己的 P0/P0b/P0c 已完成（R，见上）；P0d 确认协议（含 val 调参/独立设置）待预注册（见 `../DECISIONS.md` 与 `../STATE.md`）。

## 维护规则

每阶段收尾更新：新证据进主题文件并标等级与口径；`INDEX.md` 只留硬结论与修正；过时内容移 `../archive/`。数字无来源或只有摘要的不写成「硬结论」。
