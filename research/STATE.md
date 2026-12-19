# 当前状态

更新：2026-12-19（P0 完成后）。本文件只保留当前事实与下一步；细节在链接里。

## 阶段

- 已完成：S0 第一版全景调研与知识库；仓库治理重构；六篇关键论文原文核验写回（A0）；**P0 协议修复实验**（测量底座，R）。
- 当前阶段：测量底座已修复，进入「选择并预注册下一机制探针」。路线未锁定。
- 当前工作押注（暂定，可推翻）：先让比较可信；在小规模上用匹配总 FLOPs 的实验找能降低「达到同等 bpc 所需总 FLOPs」的学习规则/架构/数据方法；在强基线上不占优的机制立即淘汰；不扩规模。

## 已核实事实

- 前沿效率大数字在**推理/长上下文/通信侧**：DeepSeek-V4 在 1M 上下文的单 token FLOPs 为 V3.2 的 27%/10%，KV cache 10%/7%（A0），不是训练总算力下降。详见 [knowledge/architecture.md](knowledge/architecture.md)。
- Muon 类优化器已在万亿参数级使用；收益是常数倍且赛道拥挤。
- 去中心化从零训练在 10B/1T token 可行但离前沿远；INTELLECT-3 是集中集群后训练。纯软件团队暂不能靠聚合算力翻盘。
- 硬件/非反向传播无法规模化到 BP 水平；只跟踪。
- 2026 年持续/在线学习是活跃赛道：In-Place TTT、MesaNet、HOPE、SHINE、Microfitting、LiT、MemoryBench 等原文已核（A0，详见 [knowledge/learning.md](knowledge/learning.md)）。所有大收益都依赖预训练底座、超网络、按文档匹配、任务边界、长上下文持续训练或额外推理算力；「从零、无边界、总成本下降」的窄空白仍在。
- **P0 协议修复（R，[REPORT.md](experiments/20261218-protocol-repair/REPORT.md)）**：三 scale 健全性通过（Offline M=16 test 8.9837/8.4601/7.9399 < 11.2715）。同分布低预算正信号、高预算无优势/反转；topic-shift 上 Off+On 全预算改善 +0.41–0.95 bpc（3/3），支持旧观察为话题偏移适应效应。**n-gram online 6.7531 bpc @6.37M FLOPs 仍强于全部 42 个神经条件；最好 7.9399 @564.55G=88,574×，差 +1.19 bpc，交叉 >88,574× 未达到。** 详见 [REPORT.md](experiments/20261218-protocol-repair/REPORT.md) 与 [learning.md](knowledge/learning.md) §4。
- P1/P1b 旧数字仅作历史线索（P1 的 7.29 是话题偏移划分）；P1b 协议曾有 bug，不能作路线依据。详见 [knowledge/open-problems.md](knowledge/open-problems.md)。

## 活跃问题

1. **高预算纯在线崩溃**：medium/large M=16 比 M=4 更差；是优化不稳定、小流过拟合还是缺回放？未诊断。
2. **低预算优势的归因**：Pure online 只见 12,416 测试字符，Offline 见 72,512 训练字符；同 FLOPs 不等数据暴露，优势是否只是低预算/数据饥饿效应？
3. **外部效度**：100k 字符单语料、字符 GRU、3 种子；n-gram 强基线在第二语料是否仍压倒神经？topic-shift 效应是否复现？
4. **从零可迁移性**：六篇原文里哪些机制不依赖预训练底座/超网络/按文档匹配？In-Place TTT 与 MesaNet 有从零版本但未按训练 FLOPs 匹配；Microfitting 的 Φ 未在从零验证。

## 下一步

1. 下一机制探针（先写新 `PROTOCOL.md` 再跑；候选见 [DECISIONS.md](DECISIONS.md)）：
   - 高预算纯在线崩溃诊断（梯度裁剪 / lr 衰减 / 内步预算 / 早停 / 回放）；
   - 第二语料（约 1MB 公开文本）外部效度；
   - n-gram/检索混合记忆 vs 神经。
2. 所有新实验保留 n-gram 强基线、实际总 FLOPs 记账（含 batch 取整偏差）、3 种子、先健全性后判定。
3. 按 [knowledge/INDEX.md](knowledge/INDEX.md) 待核验队列继续：HOPE 官方复现/种子方差、MesaNet 方差、SHINE 仓库、modded-nanogpt 归因等。

## 已知坑

- 100k 字符探针不能外推为「通用 LLM 学习律」；第二轮需第二语料（约 1MB）。
- P0 的「匹配预算」因 batch 取整 Offline 实际多 2–49% FLOPs（对 Offline 有利，低预算在线胜出更保守）；topic-shift 复用同分布超参。
- 不用 P1b 旧结论；不混用训练/推理 FLOPs、KV、通信、墙钟。
- 启动时不要加载 `archive/`。
