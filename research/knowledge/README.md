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
| [01-algorithms-and-optimizers.md](01-algorithms-and-optimizers.md) | 算法进步速率、优化器、小规模极限加速（speedrun） |
| [02-continual-and-online-learning.md](02-continual-and-online-learning.md) | 持续学习、测试时训练、在线学习、记忆系统 |
| [03-architecture.md](03-architecture.md) | Transformer 替代架构、稀疏/线性注意力、MoE、深度与条件计算 |
| [04-hardware-computing.md](04-hardware-computing.md) | 光计算、神经形态、物理神经网络、非反向传播训练 |
| [05-distributed-compute.md](05-distributed-compute.md) | 低通信/去中心化训练、算力聚合 |
| [06-failure-cases-and-open-problems.md](06-failure-cases-and-open-problems.md) | 失败案例、炒作与质疑、尚未解决的核心问题 |

## 第一轮调研的初步印象（2026-12-18，均为摘要/部分全文级，待精读验证）

1. **算法侧**：小规模极限加速真实且幅度惊人（modded-nanogpt：8×H100 上从 45 分钟压到约 40 秒达到同一验证损失，2026-08；主要来自 Muon/ANVIL 优化器、FP8、结构改造和系统优化），但这些是固定小规模（GPT-2 Small 级）的竞赛结果，能否放大到前沿规模未知。
2. **持续/在线学习**：Nested Learning/HOPE（NeurIPS 2025）和 Microfitting（2026-11）是两条不同思路——前者改架构/优化器实现多时间尺度记忆，后者用参数隔离（每文档一个 LoRA）+ 数据配方外循环把"持续学习"变成缓存管理。都还没有在开放域、从零训练的大模型上证明。
3. **架构侧**：SubQ（2026-05）的"52×/1200 万上下文"受到强烈质疑（疑为开源稀疏注意力模型微调、selection 存在 O(n²) 循环、12M 只有 needle-in-a-haystack 成绩、无独立复现）；Kimi Linear 作者自己承认纯线性注意力在精确检索/复制上吃力；Mamba/RWKV 没有前沿 LLM 单独使用。**Transformer 的统治地位目前没有被动摇，但稀疏/混合是真实方向。**
4. **硬件侧**：Nature 2025 综述明确：物理神经网络（光/神经形态等）仍限于小规模实验室演示，**没有任何训练方法能扩展到大规模并达到反向传播的水平**。对纯软件团队：观察为主。
5. **算力聚合**：DisTrO 把通信降 3–4 个数量级，INTELLECT-1（10B，112×H100，跨三洲）证明可行；但 INTELLECT-3（106B MoE，2025-12）实际是 512×H200 集中集群上、基于 GLM-4.5-Air 的 RL 后训练——去中心化品牌的最强结果仍是集中式、非从零。前沿规模的从零去中心化训练没有被证明。

## 更新日志

- 2026-12-18：建立知识库，完成第一轮六主题调研（摘要级为主，部分全文：Microfitting、SubQ 质疑文、DisTrO README、modded-nanogpt README、Nested Learning 摘要、Nature PNN 综述、INTELLECT-3 报道）。

## 待精读清单（下一轮）

- [ ] Nested Learning (arXiv 2512.24695) 正文：HOPE 的 CMS 更新规则、实验规模、与 Transformer 的公平性
- [ ] Microfitting (arXiv 2611.20258) 正文：配方优化器 Φ 的细节、失败模式
- [ ] TTT 层原文 (arXiv 2407.04620) 与其后续（2025–2026 的 TTT 进展）
- [ ] DisTrO 初步报告与 DeMo 论文 (arXiv 2411.19870)：通信-收敛曲线、失效条件
- [ ] INTELLECT-1/2 技术报告与 INTELLECT-3 (arXiv 2512.16144)：哪些是真去中心化
- [ ] modded-nanogpt 各记录的原始 PR 与消融：哪些改进是尺度不变的
- [ ] 中文/国内实验室（DeepSeek、Qwen、Kimi、MiniMax 等）2025–2026 的训练效率/架构报告
- [ ] 神经形态计算 2026 具体进展（当前只覆盖到 Nature 综述与个别芯片）
- [ ] 扩散语言模型、世界模型、能量模型等"非自回归/非 Transformer"路线（本轮未覆盖）
- [ ] 2026 年持续学习/测试时训练综述（找 survey 原文）
