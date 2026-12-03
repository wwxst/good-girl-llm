# Good Girl LLM — 低资源发育型智能研究

这是一个研究档案，而不是已完成的通用大模型。目标：研究智能如何通过感知、活动、交互、反馈与网络变化逐步形成；优先研究能够持续成长的底层机制，不预先编写高级知识、技能或思考引擎。不以是否属于神经网络作为成败标准。

## 新对话从这里开始

1. [研究交接 AGENTS.md](AGENTS.md)：当前状态、续研方式及实验原则。
2. [研究历程与关键对话](research/RESEARCH_LOG.md)：为什么从 DCN / ETN 转向 DEV。
3. [DEV-01 / 02 实验报告](research/dev/REPORT.md)：源码、原始数据、结论、失败与限制。
4. [DEV-03 下一步方案](research/dev/NEXT.md)：尚未实施的实验计划。

## 研究路线

- [V1 / V2](research/history/V1-V2.md)：认知关联、反馈学习、局部认知、知识压缩与上下文隔离。历史研究，冻结。
- DCN：概念关系图、规则学习、激活传播、融合、抑制、CU 原型。历史研究，主要是对话实验，不强制沿用。
- [ETN-01](research/etn-01/REPORT.md) / [ETN-02](research/etn-02/REPORT.md)：可执行方法搜索、技能复用及强搜索基线；保留成果与失败，暂不作为主线。
- [DEV-01 / DEV-02](research/dev/REPORT.md)：从随机小型循环网络出发，观察经历是否带来记忆、适应、连接变化。当前主线。
- [DEV-03A](research/dev-03/REPORT.md)：两个独立批次，研究反馈调节和环境反转适应。
- [DEV-03B1](research/dev-03b1/REPORT.md)：学新保旧与记忆探针历史实验。
- [DEV-03B2](research/dev-03b2/REPORT.md)：二行动反馈学习及其先验限制。
- [DEV-03B3](research/dev-03b3/REPORT.md)：四行动标量反馈对照；当前下一步为 [DEV-03B4](research/dev-03b3/NEXT.md)。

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
