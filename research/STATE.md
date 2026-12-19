# 当前状态

更新：2026-12-19（P0c 完成后）。细节在链接里。

## 阶段

- 已完成：S0 调研/知识库、治理重构、六篇原文核验（A0）、P0（R）、P0b（R）、P0c（R）。
- 当前：测量底座可用；固定 lr0 的高预算崩溃由总 lr 剂量累积驱动，按 1/M 归一化后 M=16 绝对恢复（4/4，3/3）。路线未锁定。
- 押注（暂定）：小规模匹配总 FLOPs，找降低「达到同等 bpc 所需总 FLOPs」的规则/架构/数据方法；强基线上不占优即淘汰；不扩规模。

## 已核实事实

- 前沿效率收益多在推理/长上下文/通信侧（A0）；2026 在线/持续学习收益依赖预训练底座/超网络/文档 ID/任务边界/长上下文/推理算力，「从零、无边界、总成本下降」无证据。详见 [INDEX](knowledge/INDEX.md)、[learning.md](knowledge/learning.md)。
- **P0（R）**：同分布 Pure online 仅 M=1/2/4 优于同预算 Offline（+0.25–1.79 bpc，3/3），高预算反转；topic-shift Off+On 全预算 +0.41–0.95 bpc（3/3）。**P0b（R）**：固定 lr0 下 clip/decay/replay 均未达 recovery（H_none），decay 最强部分缓解。**P0c（R）**：双复现门 6/6+2/2；dose_const（总剂量恒 1D）/dose_cos（恒 0.55D）在 medium/large M=16 均 ABSOLUTE-RECOVERY（Δ16 +1.08–+2.19 bpc，3/3，M16≤M4 且≤baseline M4）→ 固定 lr0 崩溃主因是总 lr 剂量累积。M=16 仍差于同预算 Offline（8.46/7.94）；n-gram 6.7531 @6.37M 仍强于全部神经条件（最好 8.7177 @282.83G，+1.9646 bpc / 44,374×）。详见 [P0](experiments/20261218-protocol-repair/REPORT.md)、[P0b](experiments/20261219-online-collapse/REPORT.md)、[P0c](experiments/20261219-lr-dose/REPORT.md)。
- P1/P1b 仅历史线索（P1b 协议有 bug）；详见 [open-problems.md](knowledge/open-problems.md)。

## 活跃问题

1. 恢复普适性：换语料、val 调参/独立设置、更多剂量与干净形状对照是否仍成立？
2. 剩余差距：M=16 在线 8.72 vs Offline 8.46/7.94，源于数据多样性、剂量目标还是优化噪声？
3. 外部效度：单 100k 语料/字符 GRU/两 scale/3 种子；第二语料是否复现？
4. 从零可迁移性：六篇机制哪些不依赖预训练底座/超网络/按文档匹配？

## 下一步

1. 预注册 **P0d 确认协议**（按 P0c 停止条件）：含 val 调参/独立设置、第二语料或剂量/形状对照；先写判据再运行。
2. 保留 n-gram 强基线、实际总 FLOPs 记账、3 种子、先健全性后判定；不扩规模。
3. 确认协议仍支持 → 考虑 ≥3 规模或组合规则；失败 → 转 n-gram/检索混合记忆并先预注册。

## 已知坑

- 100k 字符不能外推；P0 Offline 多 2–49% FLOPs；P0b/P0c 固定 lr0、单语料；线程数改变数值（16 线程复现）；AdamW 的 lr 与 weight decay 剂量耦合。
- 不用 P1b 旧结论；不混用训练/推理 FLOPs、KV、通信、墙钟；启动不加载 archive/。
