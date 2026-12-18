# 架构：Transformer 替代、混合线性注意力、稀疏选择、MoE、扩散

## 1. 前沿模型的真实架构选择（A0/A1/A2 混合）

### DeepSeek-V4（技术报告 arXiv 2606.19348；数字 A0，部分细节 A1）

- V4-Pro：1.6T 总参数 / 49B 活跃，61 层，hidden 7168；V4-Flash：284B / 13B 活跃，43 层，hidden 4096；上下文 1M；预训练 32T/33T token；序列课程 4K→16K→64K→1M。
- **CSA + HCA 混合注意力**：CSA 把每 m 个 token 的 KV 压成块（带学习权重），用轻量 lightning indexer 选 top-k 压缩块，在选中块上做 core attention；HCA 用 m'=128 的高压缩 KV 做 dense attention 负责全局汇总。辅助：Q/KV RMSNorm、Partial RoPE、滑动窗口 128 token、attention sink。
- **mHC（流形约束超连接）**：残差流多通道、混合矩阵约束为双随机矩阵（Sinkhorn-Knopp 20 次迭代）；A1 称 fused kernel + 选择性重计算后 wall-time 开销约 6.7%。
- **效率事实**：1M 上下文下，V4-Pro 单 token FLOPs 为 V3.2 的 **27%**，KV cache 为 **10%**；V4-Flash 分别为 **10%** 和 **7%**。（旧知识库只记了 27%，本轮补全。）
- **定位**：推理/长上下文效率的数量级改进，**不是训练总算力下降**；lightning indexer 的复杂度归属与 top-k 信息损失仍待核。作者承认架构因保留大量组件而复杂，未来要精简。

### Kimi Linear（arXiv 2510.26692；摘要 A0，细节 A2）

- 摘要：Kimi Delta Attention（KDA）在 Gated DeltaNet 上做更细粒度门控；用 Diagonal-Plus-Low-Rank（DPLR）的 chunkwise 算法提升硬件效率；3B 激活预训练模型，作者称在短上下文、长上下文和 RL scaling 的公平比较下**首次让混合线性注意力超过 full attention**。
- 细节（A2）：3:1 KDA:MLA 混合，48B 总/3B 活跃 MoE，1.4T token 预训练，KV cache 减 75%，百万上下文解码吞吐 6×、预填充 2.9×。作者承认纯线性在精确检索/复制上吃力，需 MLA 兜底。

### Qwen3.5（A2）

- Gated DeltaNet + Gated Attention 混合 + MoE；397B-A17B 等开源尺寸；32K 上下文解码吞吐约为 Qwen3-Max 的 8.6×，256K 最高 19×。混合线性注意力已是国产旗舰默认选择。

## 2. 稀疏选择与「选择循环」

- **SubQ / SSA（2026-05，A3，高度存疑）**：声称完全基于 SSA、12M token 上下文、1M 时比 FlashAttention-2 快 52×、RULER 128K 95.0%、SWE-Bench 81.8%、融资 2900 万美元。质疑：疑似基于开源稀疏注意力模型微调（CTO 承认用开源权重作起点）；「判断 token 无信号必须先与 query 比较」正是 O(n²) 来源；12M 只有 needle-in-a-haystack 92.1%；无模型卡，无独立复现。教训：先问「复杂度被搬到哪里去了」。
- **DeepSeek Sparse Attention（V3.2）**：lightning indexer 自身仍是 O(n²)（常数小），只是复杂度搬家；V4 用压缩块 + top-k 缓解。
- **纯线性/SSM 单独使用**：Mamba/RWKV 在 FLOP 上线性，但精确检索/复制弱，无前沿 LLM 单独使用（A1/A2）。

## 3. MoE：容量与计算解耦

- DeepSeek-V4 两个版本总参数/活跃参数 32×、22×（A0）；INTELLECT-3 106B 总 / 12B 活跃（A2，旧文档「10.6B/1.2B」为笔误）。
- 启示：参数容量 ≠ 每 token FLOPs 已被大规模验证，但 MoE 省的是每 token 计算的常数，不是数量级；路由/负载均衡/通信带来新成本。

## 4. 深度、循环与条件计算

- modded-nanogpt 的 depth reduction、U-Net/MUDD 跳连、multi-token prediction 说明固定小规模下结构仍有空间（A1/A2）。
- 本仓库 `adaptive-depth-20261213/`（R，归档）：小型合成任务上阈值自适应深度几乎不省计算（adaptive 与 depth2 评估次数几乎相同）→ 负结果。
- 待调研：looped/共享深度 Transformer、早退、能量模型、扩散 LM。

## 5. 扩散语言模型（A2）

- LLaDA（2025-02，8B，掩码离散扩散）证明非自回归可扩展到 8B；LLaDA 2.0（2025-12）到千亿体量；DiffusionGemma（2026-06，26B MoE）称推理加速 4×；Mercury/Gemini Diffusion 商业早期。
- 作者自述训练/推理仍处早期；并行解码一致性、训练效率与自回归差距待精读。启示：改变的是生成方式，不直接解决训练算力；但可为训练信号密度提供新权衡。

## 6. 开放问题

1. **精确检索 vs 压缩**：所有前沿方案都是「压缩/稀疏 + 少量精确注意力兜底」；没有全压缩/全线性无损证明。信息在压缩块内如何不丢？indexer 平方开销能否消除？
2. **从零的架构收益与推理收益分开**：V4/Kimi/Qwen 的大数字主要是推理侧；架构对**训练总算力**的节省尚无同口径证据。
3. **选择机制的循环论证**：不做全对比较如何近似「哪些位置值得精确注意」，同时不在精确检索任务上崩？
4. 扩散 LM 的训练效率是否优于自回归？未见定论。
