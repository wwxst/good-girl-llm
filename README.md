# Good Girl LLM — 低资源发育型智能研究

这是一个研究档案，而不是已完成的通用大模型。项目长期总方向现确定为[自主智能形成机制](research/RESEARCH_PROGRAM.md)：研究智能如何通过与环境交互形成世界认识、积累和修正知识、产生推理与行动方法，并改进自身学习机制。该方向是研究纲领，不是已验证结论，也不预设最终架构。

## 新对话从这里开始

1. [研究交接 AGENTS.md](AGENTS.md)：当前状态、续研方式及实验原则。
2. [研究历程与关键对话](research/RESEARCH_LOG.md)：为什么从 DCN / ETN 转向 DEV。
3. [DEV-01 / 02 实验报告](research/dev/REPORT.md)：源码、原始数据、结论、失败与限制。
4. [最新实验与下一步 DEV-03B5b-4B](research/dev-03b5b4b-20261205/REPORT.md)：无标签任务返回、快照补丁和滑动窗口对照；后续计划见同目录 NEXT.md。

## 研究路线

- [V1 / V2](research/history/V1-V2.md)：认知关联、反馈学习、局部认知、知识压缩与上下文隔离。历史研究，冻结。
- DCN：概念关系图、规则学习、激活传播、融合、抑制、CU 原型。历史研究，主要是对话实验，不强制沿用。
- [ETN-01](research/etn-01/REPORT.md) / [ETN-02](research/etn-02/REPORT.md)：可执行方法搜索、技能复用及强搜索基线；保留成果与失败，暂不作为主线。
- [DEV-01 / DEV-02](research/dev/REPORT.md)：从随机小型循环网络出发，观察经历是否带来记忆、适应、连接变化。当前主线。
- [DEV-03A](research/dev-03/REPORT.md)：两个独立批次，研究反馈调节和环境反转适应。
- [DEV-03B1](research/dev-03b1/REPORT.md)：学新保旧与记忆探针历史实验。
- [DEV-03B2](research/dev-03b2/REPORT.md)：二行动反馈学习及其先验限制。
- [DEV-03B3](research/dev-03b3/REPORT.md)：四行动标量反馈对照。
- [DEV-03B4](research/dev-03b4/REPORT.md)：组合泛化实测；下一步 [DEV-03B5](research/dev-03b4/NEXT.md)。

## 原则

保留失败结果、源码、随机种子和原始记录；区分人工先验与学得能力；使用相同信息、合理预算和强对照；不把合成任务成功解释为 AGI、真实人脑复现或全面超过神经网络。普通 CPU 优先，代码中文注释，结论大白话、可复现、可反驳。

### 最新进展：DEV-03B1（2026-12-03）

[实验报告](research/dev-03b1/REPORT.md) · [逐种子数据](research/dev-03b1/seed_metrics.txt) · [下一步 DEV-03B2](research/dev-03b1/NEXT.md)。固定稀疏零衰减在不冲突的新能力学习中保留旧任务95.55%；自组织普通衰减为71.03%。自组织网络在延迟带读出噪声的身份探针上有优势，但不代表全面记忆能力更强。DEV-03整体仍未完成。

## 最新补充
- [DEV-03A 扩展实验](research/dev-03/REPORT_EXTENDED.md)：奖励调节、固定强衰减、简单状态与显式记忆对照、反馈噪声、返回旧规律和表示漂移诊断。与同目录原报告是不同参数和对照组的两个批次，不合并统计。
- [DEV-03B 补充方案](research/dev-03/NEXT_EXTENDED.md)：与原 NEXT.md 合并阅读，优先核验真实记忆而非置信度。

## 最新研究：DEV-03B1（2026-12-03）

[学新保旧与记忆探针报告](research/dev-03b1/REPORT.md) · [下一步 DEV-03B2](research/dev-03b1/NEXT.md)。固定稀疏零衰减旧任务保留95.55%，自组织普通衰减71.03%；自组织延迟10步带读出噪声的身份准确率71.95%，固定稀疏49.69%，简单泄漏39.38%。需区分信号强度、可解码身份和旧能力保留，不认为自组织必然优越。DEV-03B尚未全部完成。

## 最新研究：DEV-03B2（2026-12-03）

[实验报告](research/dev-03b2/REPORT.md) · [下一步DEV-03B3](research/dev-03b2/NEXT.md) · [逐种子数据](research/dev-03b2/seed_metrics_compact.csv) · [运行说明](research/dev-03b2/README.md)。20个独立测试种子、15组模型、3档反馈噪声。二动作环境中，约310参数GRU配合反馈反事实更新，在0/10%噪声下同时保留旧能力、学习新能力和修正变化映射；该方法依赖二动作先验，必须在4行动环境中重新验证。动态网络本轮没有超过GRU。


## 最新研究：DEV-03B3（2026-12-03）

[四行动实验报告](research/dev-03b3/REPORT.md) · [下一步DEV-03B4](research/dev-03b3/NEXT.md) · [逐种子核心指标](research/dev-03b3/seed_metrics_compact.csv.xz)。24参数线性策略和表格bandit在固定one-hot线索任务上超过当前动态储备网络；动态重连未显示稳定收益。当前任务未测试未见属性组合，下一步转向组合泛化。

## 最新研究：DEV-03B4（2026-12-03）

DEV-03B4已运行：验证5/独立测试20种子，8模型、2规则、3噪声，3960000训练交互、1200条完整逐检查点记录。bits无噪声零样本：linear/MLP/RNN/GRU均100%，固定储备73.8%，局部70%，增长36.3%，表格25%；mod4四个常规网络及固定/局部均0%，增长2.5%，表格25%，RNN已见92.9%。修正bits时常规网络Ch=100%但A/B退步，表格保留A/B却Ch=0%；mod4未有效迁移。当前动态结构没有优势。JS实现未做独立BPTT有限差分、旧实验未复现、未匹配计算预算。下一步DEV-03B5先测试结构先验、可辨识性与因子化/跨任务结构发现，不增加重连复杂度。

[实验报告](research/dev-03b4/REPORT.md) · [完整实验源码](research/dev-03b4/experiment.js) · [汇总数据](research/dev-03b4/summary.json) · [下一步](research/dev-03b4/NEXT.md)。

[研究方向调整：从连接变化到规律形成](research/DIRECTION.md)。

## DEV-03B5a（2026-12-03）

DEV-03B5a已实际执行第一批结构先验诊断：25种子、5规则、4留出、3噪声，1500组环境记录、1152000条共享探索经历。匹配留出无噪声的20测试种子：mixture对bits/mod4/xor均100%，random/未预设row均25%；双线性分别68.75/5/10/27.5/97.5%。mixture使用人为设定的216个bits和576个Latin候选及独立表格，选择结构不等于创造规律；不支持普遍超越神经网络。B4补充有限差分及冻结检查通过有限审计。DEV-03B5完整计划未完成；下一步B5b研究生成新结构、跨任务学习、主动探索与局部修正。

[报告](research/dev-03b5a/REPORT.md) · [源码](research/dev-03b5a/experiment.js) · [数据](research/dev-03b5a/summary.json) · [下一步](research/dev-03b5a/NEXT.md)。

## DEV-03B5b-1（2026-12-03）

DEV-03B5b-1第一批已完成：3验证/20测试种子、6规则、2留出、3噪声、8模型；828环境、每模型317952交互。分组机制由15×15通用属性划分产生225候选，非预写完整规律。matching4无噪声，分组bits/row/blocks=100/100/96.25%，固定B5a家族100/25/27.5%，MLP83.75/100/65%；分组mod4/XOR仅25%，fixed均100%。20%噪声96回合主动分组相对随机bits/row/blocks +8.75/+10/+7.5点，区间仅row不含0（未多重校正）。没有普遍优胜，不是自主发明规则。下一步B5b-2：通用关系表示、跨任务先验、局部修正和主动观察；完整计划未完成。

[报告](research/dev-03b5b/REPORT.md) · [源码](research/dev-03b5b/experiment.js) · [数据](research/dev-03b5b/summary.json) · [下一步](research/dev-03b5b/NEXT.md)。

## DEV-03B5b-2（2026-12-03）

DEV-03B5b-2已完成跨任务结构迁移与局部遗忘实验：5验证/20测试种子、4规则、2噪声、2分支、10模型，4000条记录，3,072,000次模型目标更新（共享源/目标轨迹共345600次环境交互）。20%噪声96次，shared从头63.75%、迁移91.25%；new_combination66.25→82.5%；regroup无明确收益。局部遗忘shared变化96次Ch65→95%，最终A均98.33%；硬清除在稳定任务也误重置。预训练成本未证明摊销收益，目标新规则仍共享矩形分组先验，未实现一般结构发现。下一步B5b-3组合迁移与局部遗忘并计入总学习成本，继续一般关系表示、主动观察与强基线；完整B5b未完成。

[报告](research/dev-03b5c/REPORT.md) · [源码](research/dev-03b5c/experiment.js) · [数据](research/dev-03b5c/summary.json) · [下一步](research/dev-03b5c/NEXT.md)。


## 最新研究：DEV-03B5b-3（2026-12-03）

[实验报告](research/dev-03b5d/REPORT.md) · [下一步DEV-03B5b-4](research/dev-03b5d/NEXT.md) · [实验说明](research/dev-03b5d/README.md) · [汇总指标](research/dev-03b5d/summary.json) · [逐种子汇总](research/dev-03b5d/seed_metrics.csv.gz) · [复现实验源码（gzip）](research/dev-03b5d/experiment.py.gz)。

20个独立测试种子、20%反馈噪声。保留跨任务结构后验在same/partial/unrelated合成任务中降低后续学习成本；但把源任务预训练成本摊销后，六目标任务窗口内K=0持续学习最省。随机关系没有收益。局部遗忘能帮助适应局部变化，但会损失未变化知识，尚未学会拆分关系结构。不能据此声称自主创造规律或超过神经网络。


## 最新研究：DEV-03B5b-3（2026-12-03）

[实验报告](research/dev-03b5d/REPORT.md) · [下一步DEV-03B5b-4](research/dev-03b5d/NEXT.md) · [实验说明](research/dev-03b5d/README.md) · [汇总指标](research/dev-03b5d/summary.json) · [逐种子汇总](research/dev-03b5d/seed_metrics.csv.gz) · [复现实验源码（gzip）](research/dev-03b5d/experiment.py.gz)。

20个独立测试种子、20%反馈噪声。保留跨任务结构后验在same/partial/unrelated合成任务中降低后续学习成本；但把源任务预训练成本摊销后，六目标任务窗口内K=0持续学习最省。随机关系没有收益。局部遗忘能帮助适应局部变化，但会损失未变化知识，尚未学会拆分关系结构。不能据此声称自主创造规律或超过神经网络。


## 最新研究：DEV-03B5b-4（2026-12-04）

[第一批实验报告](research/dev-03b5e/REPORT.md) / [下一步计划](research/dev-03b5e/NEXT.md) / [源码与数据说明](research/dev-03b5e/README.md)。

20个独立测试种子、20%反馈噪声下，局部关系拆分在384次后变化区域准确率78.8%、未变化区域99.2%；全局重置最终更高（91.2%/99.5%），但在96–192次预算下动态拆分整体表现更好，旧能力损伤更小。稳定控制20个种子无误触发。跨任务测试显示结构先验帮助相同/部分相同任务，却会对不相关任务造成明显负迁移。

这只证明人工枚举分组候选与人工局部门控在小型合成任务上的效果，不证明开放式自主发现、AGI或超过神经网络。下一步重点是无阶段标签A→B→局部变化→A返回、任务快照检索和主动观察。


## 2026-12-05 主动识别独立试验

见 `research/active-identification-20261205/REPORT.md`。20测试种子，480轨迹、15360测试反馈；20%噪声下身份信息增益8次返回A识别80% vs 随机60%，但32次新任务行动准确率32.81% vs 均匀扫描52.19%。身份识别不等于学习，下一步验证联合信息目标与切换策略；源快照边界已知，完整无标签连续任务计划未完成。


## 最新研究：DEV-03B5b-4B（2026-12-05）

[实验报告](research/dev-03b5b4b-20261205/REPORT.md) · [下一步](research/dev-03b5b4b-20261205/NEXT.md) · [源码](research/dev-03b5b4b-20261205/experiment.py) · [测试逐种子数据](research/dev-03b5b4b-20261205/seed_metrics.csv.gz) · [验证数据](research/dev-03b5b4b-20261205/validation_metrics.csv.gz) · [无噪声检查](research/dev-03b5b4b-20261205/noiseless_metrics.csv.gz)。

A→B→局部变化C→A返回实验使用20个独立测试种子。快照补丁比累计学习更能恢复旧任务，但没有胜过简单滑动窗口；只在A返回时有小幅恢复速度优势，并带来额外快照与补丁碎片。当前不把快照记忆升级为核心机制。主动观察与真正表达家族外任务仍待验证。
