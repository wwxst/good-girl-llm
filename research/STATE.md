# 当前状态

更新：2026-12-19（P0b 完成后）。细节在链接里。

## 阶段

- 已完成：S0 调研/知识库、治理重构、六篇原文核验（A0）、P0 协议修复（R）、P0b 崩溃诊断（R）。
- 当前：测量底座可用；P0b 显示固定 lr0 下 clip/decay/replay 单因素均不能恢复高预算崩溃；下一步预注册 P0c 预算归一化学习率剂量。路线未锁定。
- 押注（暂定）：小规模匹配总 FLOPs，找降低「达到同等 bpc 所需总 FLOPs」的规则/架构/数据方法；强基线上不占优即淘汰；不扩规模。

## 已核实事实

- 前沿效率大数字多在推理/长上下文/通信侧（DeepSeek-V4 1M 单 token FLOPs 27%/10%，A0）；Muon 类收益常数倍；去中心化/硬件/非 BP 不能规模化翻盘。详见 [architecture.md](knowledge/architecture.md)。
- 2026 在线/持续学习是活跃赛道（六篇 A0 已核）；收益依赖预训练底座/超网络/文档 ID/任务边界/长上下文/推理算力；「从零、无边界、总成本下降」仍无证据。详见 [learning.md](knowledge/learning.md)。
- **P0（R）**：同分布 Pure online 仅 M=1/2/4 优于同预算 Offline（+0.25–1.79 bpc，3/3），高预算反转；topic-shift Off+On 全预算 +0.41–0.95 bpc（3/3）。**P0b（R）**：复现门 6/6；预注册 recovery（Δ16≥0.2、3/3 种子、M16≤M4）无规则通过（clip/decay/replay → H_none，固定 lr0 单因素）；decay 最强部分缓解，但 M=16 仍差于同预算 Offline（9.4961/10.1456 vs 8.4601/7.9399）；全场最好 8.7993 @137.13G 仍差 n-gram 6.7531 @6.37M +2.0461 bpc / 21,515×。详见 [P0](experiments/20261218-protocol-repair/REPORT.md)、[P0b](experiments/20261219-online-collapse/REPORT.md)。
- P1/P1b 仅作历史线索（P1b 协议有 bug）。详见 [open-problems.md](knowledge/open-problems.md)。

## 活跃问题

1. 高预算崩溃：P0b 排除单因素；总 lr 剂量随 M 增长是否主因？
2. 低预算优势：在线只见 12,416 测试字符，Offline 见 72,512。
3. 外部效度：单 100k 语料/字符 GRU/3 种子；第二语料是否复现？
4. 从零可迁移性：六篇机制哪些不依赖预训练底座/超网络/按文档匹配？

## 下一步

1. 预注册并运行 **P0c：预算归一化学习率剂量**：同 P0 数据/评估/FLOPs；medium/large × M=4/8/16 × 3 seeds；arms=baseline / dose_const（lr∝1/M）/ dose_cos（余弦 + 1/M 归一化总剂量）；lr0_ref=3e-3，无 val 调参；先复现门，判据同 P0b。
2. 若 recovery → 确认协议（含 val 调参/独立设置）；若否 → 第二语料（约 1MB）或 n-gram/检索混合记忆，先预注册。
3. 新实验保留 n-gram 基线、实际总 FLOPs 记账、3 种子、先健全性后判定；不扩规模。

## 已知坑

- 100k 字符不能外推为通用 LLM 学习律；第二轮需第二语料。
- P0 匹配预算 Offline 实际多 2–49% FLOPs；P0b 固定 lr0、仅 medium/large、单语料、无 val 调参；线程数改变数值（16 线程复现 P0）。
- 不用 P1b 旧结论；不混用训练/推理 FLOPs、KV、通信、墙钟；启动不加载 archive/。
