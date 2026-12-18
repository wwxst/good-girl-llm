# 技术知识库（长期维护）

建立：2026-12-18。定位：**先搞清楚全世界已经研究到哪了**——哪些路走通了、哪些走不通、为什么走不通、还有哪些值得突破。

## 使用规则

- 每个条目必须包含：来源链接、年份/机构、问题与主张、机制、证据（规模/数字/复现性）、局限/失败点、对我们的启示、精读状态。
- **精读状态**分级：`摘要`（只看了摘要/新闻）→ `全文`（读过原文正文）→ `代码`（读过源码/跑过）→ `复现`（独立复现过）。未达标的不要写成结论。
- 新闻稿、公司博客、二手解读只能作为线索，不能当证据；互相矛盾时以论文原文和独立复现为准。
- 每个条目写"对我们的启示"，但不预设技术路线；发现跨领域组合机会时记在对应主题的"组合机会"小节。
- 每轮调研结束更新本文件的"更新日志"和"待精读清单"。

## 主题索引

| 文件 | 内容 |
|---|---|
| [00-landscape-matrix.md](00-landscape-matrix.md) | 全景对比矩阵：潜力/成本/可行性/突破空间 + 跨领域组合机会 |
| [01-algorithms-and-optimizers.md](01-algorithms-and-optimizers.md) | 算法进步速率、优化器、小规模极限加速（speedrun） |
| [02-continual-and-online-learning.md](02-continual-and-online-learning.md) | 持续学习、测试时训练、在线学习、记忆系统 |
| [03-architecture.md](03-architecture.md) | Transformer 替代架构、稀疏/线性注意力、MoE、扩散 LM、深度与条件计算 |
| [04-hardware-computing.md](04-hardware-computing.md) | 光计算、神经形态、物理神经网络、非反向传播训练 |
| [05-distributed-compute.md](05-distributed-compute.md) | 低通信/去中心化训练、算力聚合 |
| [06-failure-cases-and-open-problems.md](06-failure-cases-and-open-problems.md) | 失败案例、炒作与质疑、尚未解决的核心问题 |

## 调研印象（滚动更新，均为摘要/二手级，待精读验证）

**第一轮（2026-12-18）**

1. **算法侧**：小规模极限加速真实且幅度惊人（modded-nanogpt：8×H100 上从 45 分钟压到约 40 秒达到同一验证损失，2026-08；主要来自 Muon/ANVIL 优化器、FP8、结构改造和系统优化），但这些是固定小规模（GPT-2 Small 级）的竞赛结果，能否放大到前沿规模未知。
2. **持续/在线学习**：Nested Learning/HOPE（NeurIPS 2025）和 Microfitting（2026-11）是两条不同思路——前者改架构/优化器实现多时间尺度记忆，后者用参数隔离（每文档一个 LoRA）+ 数据配方外循环把"持续学习"变成缓存管理。都还没有在开放域、从零训练的大模型上证明。
3. **架构侧**：SubQ（2026-05）的"52×/1200 万上下文"受到强烈质疑（疑为开源稀疏注意力模型微调、selection 存在 O(n²) 循环、12M 只有 needle-in-a-haystack 成绩、无独立复现）；Kimi Linear 作者自己承认纯线性注意力在精确检索/复制上吃力；Mamba/RWKV 没有前沿 LLM 单独使用。**Transformer 的统治地位目前没有被动摇，但稀疏/混合是真实方向。**
4. **硬件侧**：Nature 2025 综述明确：物理神经网络（光/神经形态等）仍限于小规模实验室演示，**没有任何训练方法能扩展到大规模并达到反向传播的水平**。对纯软件团队：观察为主。
5. **算力聚合**：DisTrO 把通信降 3–4 个数量级，INTELLECT-1（10B，112×H100，跨三洲）证明可行；但 INTELLECT-3（106B MoE，2025-12）实际是 512×H200 集中集群上、基于 GLM-4.5-Air 的 RL 后训练——去中心化品牌的最强结果仍是集中式、非从零。前沿规模的从零去中心化训练没有被证明。

**第二轮（2026-12-18）**
6. **前沿的真实效率进步是"删"出来的**：DeepSeek-V4（1.6T/49B 活跃，CSA+HCA 混合注意力）把 1M 上下文的单 token FLOPs 压到 V3.2 的 27%、KV cache 压到 10%；Qwen3.5 用 Gated DeltaNet+Gated Attention 把 32K/256K 解码吞吐提到 8.6–19×；Kimi Linear 用 3:1 KDA:MLA 把 KV cache 减 75%。**全是推理侧/长上下文效率，不是训练算力数量级**。
7. **优化器是真实杠杆**：Muon 已在 Kimi K2（1T MoE，15.5T token）和 DeepSeek-V4（替换 AdamW）万亿级验证；Kimi 用 QK-Clip、DeepSeek 用 RMSNorm，同一优化器两条稳定化路径。
8. **持续学习综述确认空白**：ACM CSUR 综述（arXiv 2406.06391）四类方法都依赖任务边界/旧数据/额外成本；无边界、从零、总成本下降的持续学习没有成熟方案。
9. **扩散 LM 已到千亿体量**（LLaDA 2.0，2025-12）与 26B MoE 开源（DiffusionGemma，2026-06），但作者自述训练/推理仍处早期。
10. **训练动力学仍是黑盒**：DeepSeek-V4 公开承认压 loss spike 的两个技巧有效但机理不明；架构为长文效率做得激进复杂，未来要精简。

**第三轮（2026-12-18）**
11. **参数化记忆成为新赛道**：北大 SHINE（arXiv 2602.06358）用超网络一次前向把任意文本变成 LoRA，6B token 训练，SQuAD 上效果超 TTT 且几乎不花时间；Sakana AI Doc-to-LoRA、腾讯 HY-WU 跟进。它把"持续学习"变成"记忆生成"，但依赖底座模型与预训练超网络。
12. **TTT 原文确认**：TTT-Linear/TTT-MLP 在 125M–1.3B 上像 Transformer 一样靠更多 token 持续降困惑度，Mamba 在 16k 后不再下降；但 TTT 仍有外层预训练，不是纯无训练在线学习。
13. **DeMo 给出可核对的通信数字**：解耦动量 + DCT + top-k + 误差反馈，每步通信最多降 2 个数量级；300M/1B 模型上每 GPU 传输比 AdamW-DDP 少最多 85×（与 DisTrO 的 1000–10000× 口径不同，勿混用）。
14. **HOPE 的二手数字**（1.3B 上 58.04% vs 53.38%，参数效率 +15%）仍未读原文核实；Nested Learning 正文三次抓取失败。

## 更新日志

- 2026-12-18（第一轮）：建立知识库，完成六主题调研（摘要级为主，部分全文：Microfitting、SubQ 质疑文、DisTrO README、modded-nanogpt README、Nested Learning 摘要、Nature PNN 综述、INTELLECT-3 报道）。
- 2026-12-18（第二轮）：精读/补充 DeepSeek-V4、Qwen3.5、Kimi Linear、ACM CSUR 终生学习综述、扩散 LM、Muon 生产验证；新建 [00-landscape-matrix.md](00-landscape-matrix.md) 对比矩阵与组合机会。Nested Learning 正文抓取失败（网络受限），仍待精读。
- 2026-12-18（第三轮）：补充 TTT 原文摘要、SHINE（北大超网络生成 LoRA）、DeMo 论文摘要、HOPE 二手数字、港大 300+ 任务持续学习（ICML 2026）；矩阵新增"参数化记忆"一行。

## 待精读清单（下一轮）

- [ ] Nested Learning (arXiv 2512.24695) 正文：HOPE 的 CMS 更新规则、实验规模、与 Transformer 的公平性（三次抓取失败，换途径）
- [x] Microfitting (arXiv 2611.20258) 正文：配方优化器 Φ 的细节、失败模式（第一轮已读全文要点）
- [x] TTT 层原文 (arXiv 2407.04620) 摘要（v4）；后续 TTT 进展仍待查
- [x] DeMo 论文 (arXiv 2411.19870) 摘要（v2）；DisTrO 初步报告 PDF 仍待读
- [ ] INTELLECT-1 技术报告（Jaghouar et al. 2024）与 INTELLECT-2/3 (arXiv 2512.16144)：哪些是真去中心化
- [ ] modded-nanogpt 各记录的原始 PR 与消融：哪些改进是尺度不变的
- [ ] DeepSeek-V4 技术报告原文（CSA/HCA、mHC、Muon 细节与消融）
- [ ] Kimi Linear 技术报告原文；Qwen3.5 技术报告原文
- [ ] LLaDA 2.0 与 DiffusionGemma 原文：训练效率与一致性
- [x] SHINE（北大，arXiv 2602.06358）二手解读；原文/代码待读
- [ ] 神经形态计算 2026 具体进展（当前只覆盖到 Nature 综述与个别芯片）
- [ ] 2026 年持续学习/测试时训练综述（找 survey 原文）
- [ ] 港大 ICML 2026 300+ 任务持续学习架构；Sakana Doc-to-LoRA；腾讯 HY-WU
