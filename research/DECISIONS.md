# 决策日志

规则：每条记录日期、问题、依据、决定、状态（active / superseded / reverted）、可否被新证据推翻。旧决策不约束未来；本文件是历史与当前决策的唯一日志。更早的原文在 `archive/docs/pre-refactor-20261218/`。

## 2026-12-05 — 「自主智能形成机制」作为长期总方向（superseded as primary frame）

- 依据：DEV-03B5b-4、主动识别、DEV-03B5b-4B 等小型合成实验结果与用户确认。
- 决定：以「世界认识/知识形成/推理与主动探索/学习与计算机制自我改进」为长期研究纲领。
- 现状：作为长期相关科学问题保留（[archive 原文](archive/docs/pre-refactor-20261218/RESEARCH_PROGRAM.md)），**不再是当前任务主框架**；当前目标由 2026-12-18 总目标取代。

## 2026-12-18 — 总目标：从零研发可与主流先进模型竞争的自主通用 LLM（active）

- 依据：用户正式下达目标与约束：不微调/蒸馏/套壳；小团队、无大集群、硬件会变；重点算法/架构/硬件/算力聚合；CPU 可跑为实验底线。
- 决定：所有研究方向、实验与流程服务于「降低达到同等能力的总成本」；以从零可迁移机制为对象。

## 2026-12-18 — S0 调研优先、暂停单路线优化（superseded）

- 依据：初版调研多为摘要/二手、路线排序不成熟；用户要求先系统调研再决定。
- 决定：建立六主题知识库，暂停单一路线实验。
- 现状：第一版知识库完成；本决定被「调研与实验动态并行」取代（2026-12-18 治理重构）。旧文档归档。

## 2026-12-18 — 主攻在线/持续学习（H2/H1）（reverted → 候选，路线重开）

- 依据：当时三轮调研认为该轴向「空白最大、CPU 可探针」，且 P1 有正面信号。
- 审计后反证：知识库多数条目摘要/二手；HOPE 原文/公平性未核；2026 年该方向已有 In-Place TTT、MesaNet、HOPE、SHINE、LiT、MemoryBench 等活跃工作；P1b 存在起点 bug（offline+online 从 s=0 重跑训练段）、话题偏移混淆、单种子/单规模、训练 FLOPs 未匹配；预注册判据被事后改读，不能宣布成功。
- 决定：**降回候选，重开路线排序**；P1/P1b 仅作为基线线索（n-gram 7.29 bpc；在线适应在话题漂移下有效）。不撤销问题本身，但不再称为主攻。

## 2026-12-18 — 治理与文档重构（active）

- 问题：旧规则相互冲突（research 禁引用 model-lab 但探针已 import；model-lab 禁用 main/强制 Review/每步停/禁做清单）；旧交接堆叠、知识库混口径、日常需读 161KB。
- 决定：五层分离（原则/状态/决策/知识库/归档），启动集压到 ≤32KB（降幅 >80%）；授权自主研究并取消强制 Review/每步停，保留真实数据、可复现、测试、版本与快照纪律，research 可复用其组件；旧文档/实验归档并打 tag `snapshot-pre-refactor-20261218` + bundle；日常规则写 `PRINCIPLES.md`/`AGENTS.md`，可修订。

## 2026-12-18 — 当前测量标准（active，可随证据修订）

- 除非有记录在案的理由，后续声称「机制优于基线」前需满足：
  1. 同分布 held-out 主评估（话题偏移划分只作非平稳压力测试，单独报告）；
  2. 强基线齐全：n-gram、离线同架构、离线+在线适应、纯在线；离线基线须先通过同分布验证健全性检查；
  3. 匹配**总** FLOPs（训练 + 适应 + 评估前向），报告 bpc–总 FLOPs 曲线而非单点；
  4. 筛选 ≥3 seeds，决定级 ≥10 seeds；跨规模结论 ≥3 个规模并看斜率；
  5. 事前写下成功/失败/停止标准；负结果与 bug 照常归档。
- 说明：这是当前阶段验证标准，不是永久法律；任何修订记入本文件。

## 2026-12-18 — 六篇关键论文原文核验并写回知识库（完成）

- 问题/依据：六篇多依赖摘要/二手；逐项核对全文/附录升 A0。HOPE Table 2（1.3B/100B acc 58.04 vs 53.38）无 FLOPs 匹配/种子方差，旧「+15%」「M3 更快」无据；In-Place TTT drop-in 需 ~35B 持续 token，从零 500M–4B 未按 FLOPs 匹配，prefill 仅图 4 称可忽略；MesaNet 非严格 FLOPs 匹配，推理多 k 步 CG；Microfitting 属 Interval（非 DeepSeek），冻结 DeepSeek V4 Flash 284B；LiT 是预训练模型 PEFT；SHINE 代码原文为 `MuLabPKU/SHINE`。
- 决定：补口径/局限并标 A0，删 HOPE 无据数字；路线仍未锁定。详见 [learning.md](knowledge/learning.md)。

## 2026-12-18 — 下一阶段（superseded）

- 先修测量底座并核验原文；见下条 2026-12-19。

## 2026-12-19 — P0 协议修复实验完成：测量底座可用（active）

- 问题：修复 P1b 协议后，同分布/匹配总 FLOPs 下各条件真实排序；旧话题偏移观察是否成立。
- 依据（R，[REPORT.md](experiments/20261218-protocol-repair/REPORT.md)、`raw.json`）：
  - 三 scale 健全性通过（Offline M=16 8.9837/8.4601/7.9399 < 均匀 11.2715；test−val ≤0.07）。同分布 Pure online 仅 M=1/2/4 三 scale 优于同预算 Offline（+0.25–1.79 bpc，3/3），M=8/16 无优势/反转（medium/large M=16 差 1.46/2.98）；Offline+Online 仅 M=2/4 稳定改善（+0.15–1.28 bpc，3/3），M=8/16 无稳定收益；topic-shift Offline+Online 在 M=2/4/8/16 全部改善 +0.41–0.95 bpc（3/3）→ 旧 P1b 观察被支持为**话题偏移适应效应**，非通用在线优势。
  - n-gram online 6.7531 bpc @6.37M FLOPs（75/字符）强于全部 42 个神经条件；最好 large Offline M=16 7.9399 @564.55G=88,574×，差 +1.19 bpc。
  - 记账/局限：Offline 因 batch 取整多 2–49% FLOPs（对 Offline 有利）；Pure online 只见 12,416 测试字符，Offline 见 72,512 训练字符；3 种子/100k 字符/字符 GRU；topic-shift 复用超参；首次运行被服务器重启中断，已同源码重跑（`RUN_NOTES.md`），未改判据。
- 决定：**测量底座修复完成**；以后按实际处理字符/实际总 FLOPs 记账并披露 batch 取整、验证搜索等偏差。**不把在线/持续学习当主路线**，P1/P1b 旧数字不得作路线依据；**n-gram（75 FLOPs/字符）列为必报强基线**；不立即扩规模。
- 下一探针候选（先预注册）：(a) 高预算崩溃诊断（裁剪/lr 衰减/内步预算/早停/回放）；(b) 第二份约 1MB 公开语料；(c) n-gram/检索混合记忆 vs 神经。
- 状态：active；可被后续多种子、第二语料、更大规模证据推翻。

## 2026-12-19 — P0b 崩溃诊断：H_none（固定 lr0 单因素），decay 最强部分缓解（active）

- 依据（R，[REPORT](experiments/20261219-online-collapse/REPORT.md)、`raw.json`）：复现门 6/6；预注册 recovery（Δ16≥0.2、3/3 种子、M16≤M4）无规则通过（clip/decay/replay），H_none 成立。decay 3/3 改善 +0.424/+0.776 但 M16>M4；M=8 也 3/3 改善但 M=4 变差；clip 单独不足；replay 低预算两档变差。M=16 最好 decay 仍差于同预算 Offline（9.4961 vs 8.4601；10.1456 vs 7.9399）；全场最好 8.7993 @137.13G 仍差 n-gram +2.0461 bpc / 21,515×。
- 决定：不锁定在线路线；下一探针预注册 P0c 预算归一化学习率剂量（dose_const/dose_cos vs baseline，medium/large，M=4/8/16，3 种子，无 val 调参）；recovery → 确认协议，否则转第二语料/混合记忆。
- 状态：active；可被 P0c、第二语料、多种子/多规模证据推翻。

## 2026-12-19 — P0c 剂量归一化：固定 lr0 崩溃由总 lr 剂量驱动，绝对恢复（active）

- 依据（R，[REPORT](experiments/20261219-lr-dose/REPORT.md)、`raw.json`）：双复现门 6/6+2/2 逐位通过（baseline 同 P0b；dose_cos M4 同 P0b decay）。预注册绝对恢复（Δ16≥0.2、3/3 种子、M16≤M4 且≤baseline M4）4/4 ABSOLUTE-RECOVERY：dose_const medium +1.2020、large +2.1542；dose_cos medium +1.0772、large +2.1868（均 3/3）→ H_dose_const、H_dose_cos 支持，H_none 不成立。cos vs const 差异小且随 scale 变号（medium const 全胜；large M16 cos +0.0326），总剂量 0.55D vs 1D 混杂不可归因形状。
- 解释（有直接操控支持）：固定 lr0 下高预算崩溃主要是总 lr 剂量随 M 累积；按 1/M 归一化后 M=8/16 不再崩溃且 M=16 略优于 M4 baseline。P0b decay 只部分缓解因总剂量 0.55D→2.2D 仍线性增长；AdamW weight decay 剂量同随 Σlr 缩放未分离。边界：M=16 仍差于同预算 Offline（8.46/7.94）；全场最好 8.7177 @282.83G 仍差 n-gram 6.7531 @6.37M +1.9646 bpc / 44,374×；单语料/两 scale/3 种子/固定 lr0/无 val 调参。
- 决定：按停止条件，下一轮写确认协议（含 val 调参/独立设置，可加第二语料/剂量对照）；仍不扩规模，不锁定在线路线。
- 状态：active；可被确认协议、第二语料、多种子/多规模证据推翻。
