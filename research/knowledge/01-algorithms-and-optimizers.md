# 01 算法与优化器：效率进步有多快、极限在哪

## 算法进步的历史速率

- **来源**：Ho et al. 2024, *Algorithmic progress in language models*（arXiv 2403.05812）
- **状态**：摘要级（未精读正文）
- **主张**：达到固定语言建模性能所需的有效算力约每 8 个月减半（约 2–3×/年）。
- **启示**：1000× 约等于全领域 6–10 年、10000× 约等于 12–15 年的累积。单团队要做出数量级突破，必须找到当前范式中被结构性浪费的部分，而不是等常规进步。
- **待核实**：原文对数据泄漏/评测污染的修正、不同 benchmark 的差异。

## Densing law of LLMs

- **来源**：*Densing law of LLMs*, Nature Machine Intelligence, 2025-11（https://www.nature.com/articles/s42256-025-01137-0）
- **状态**：摘要级
- **主张**：达到同等能力所需的模型规模（"能力密度"）持续快速下降。
- **启示**：推理侧的单位能力成本在快速下降；但"训练一次的成本"下降速度是另一个问题，不要混淆。

## modded-nanogpt speedrun（小规模极限加速）

- **来源**：https://github.com/KellerJordan/modded-nanogpt（Keller Jordan 等社区）
- **状态**：读了 README（2026-12-18 抓取）
- **问题**：8×H100 上把 GPT-2 Small 级模型的 FineWeb 验证损失降到 3.28 以下，最快需要多久。
- **结果**：llm.c 基线 45 分钟（10B tokens）→ 2026-08-30 记录 **0.665 分钟（约 40 秒）**，用不到 330M tokens；Track 2（GPT-2 Medium，350M）从 5.8 小时降到 17.35 分钟。相对基线约 70× 时间效率、30× 数据效率。
- **主要手段**（按时间线）：Muon 优化器（2024-10，样本效率约 1.5×）→ 现代架构（RoPE、QK-Norm、ReLU²、零初始化投影）→ U-net 跳连 → FlexAttention 长上下文 → Polar Express 替代 Newton-Schulz → NorMuon → multi-token prediction → Bigram Hash Embedding → MUDD 跳连/门控 → FP8 全栈 → ANVIL 优化器。
- **局限**：固定小规模（GPT-2 Small/Medium）、固定数据（FineWeb 前 900M tokens）、Track 1 当前仅支持 8 GPU + FP8；很多改动是系统/数值技巧，**是否在更大规模上成立未知**；验证期 canonical token masking 等评测技巧会降低验证损失，需与真实能力区分。
- **启示**：
  - 优化器（Muon 系）与数值精度（FP8）是真实且可叠加的效率来源；
  - 小规模竞赛的结果是"上界探针"，不能直接当规模化结论；
  - 其中"测试时训练（parameter nudging）约 500 tokens 起效但被规则禁止"的场外尝试，与在线学习路线相关。

## 单卡/低成本从零训练

- **Cramming**（arXiv 2212.14034，2022）：单张消费级 GPU 一天内从零训练一个 masked LM，接近 GLUE 上 BERT 的水平——说明小规模从零训练早就可行，但天花板也明确。
- **nanochat**（Karpathy, 2025-10）：约 8000 行代码、约 $100 / 4 小时训练一个"迷你 ChatGPT"；2026 年报道称优化到约 $48 / 2 小时达到 GPT-2 级别。**局限**：原始智能有限，离前沿通用能力极远。
- **启示**：个人从零做"能跑、能对话"的小模型没有门槛；门槛在"与主流先进模型竞争"。我们的目标必须盯住后者，而不是停在能跑。

## 组合机会（待验证）

- 优化器 × 在线学习：Muon 类方法能否用于每 token 在线更新（低秩/正交化的小步更新）？
- 数据效率 × 课程：Microfitting 的"效用驱动数据配方"能否搬到从零预训练？

## 第二轮补充：前沿实验室的实战证据（2026-12-18）

### Muon 优化器已在万亿级验证
- **来源**：Kimi K2 技术报告（2025，二手转述：1T 参数 MoE、15.5T token、Muon+QK-Clip=MuonClip、全程零崩溃）；DeepSeek-V4 技术报告（2026-04-24，二手深度报道）
- **状态**：二手（未读两份技术报告原文）
- **事实**：DeepSeek-V4 用 Muon 替换 AdamW 训练绝大多数参数（只优化 2D 矩阵；embedding/head/norm 等仍走 AdamW），自研 hybrid Newton-Schulz 迭代（8 步激进系数 + 2 步温和系数）；Kimi 用 MuonClip（QK-Clip）防 attention logits 爆炸，DeepSeek 改用 QK/V RMSNorm 从源头压制，**同一优化器、两条解决路径**。
- **启示**：优化器层面的收益已经从"小规模竞赛"走到"万亿参数生产验证"。这是我们能低成本复用/验证的少数真实杠杆之一。

### 训练稳定性仍是黑盒
- **事实**：DeepSeek-V4 训练中出过一次严重 loss spike，靠 Anticipatory Routing 与 SwiGLU Clamping 两个技巧压住；论文承认"trick work，但底层机理仍是 open question"。
- **启示**：前沿团队对训练动力学的理解仍不完整——这里有理论空间，但也很危险（容易变成调参玄学）。

### 后训练方法替换
- **事实**：V4 用 On-Policy Distillation（OPD）替代 mixed RL：先训数学/代码/agent/指令四个 domain specialist，再用 OPD 合并进统一 student（reverse KL 对齐领域 expert）。
- **启示**：不是从零训练，但说明"多个专才 + 蒸馏合并"是当前前沿后训练的主流；与我们的"从零"约束冲突，仅作了解。

### 训练数据与上下文调度
- **事实**：V4-Flash/Pro 预训练数据 32T/33T token（V3 为 14.8T）；序列长度四段 4K→16K→64K→1M；前 1T token 用 dense attention warmup，扩到 64K 才引入稀疏。
- **启示**：前沿训练量级（10^13 token 级）仍在翻倍增长——数据账比我们估计的更紧；"长上下文效率"靠课程式调度而不是一开始就全开。
