# Good Girl LLM — 研究线

最终目标：从零研发一款能与主流先进大模型竞争的自主通用大语言模型。当前重点不是堆参数，而是找到并验证能显著降低「达到同等能力所需总成本」的学习机制、架构、数据方法与工程手段。这里只记录真实证据；计划、假设和历史结论都可被新证据推翻。

## 新对话默认启动集（约 27KB；重构前 160KB，压缩 83%）

1. [AGENTS.md](AGENTS.md)：工作方式、实验底线、文档维护、Git 约定。
2. [PRINCIPLES.md](PRINCIPLES.md)：长期原则、目标分解、证据标准。
3. [STATE.md](STATE.md)：当前阶段、已核实事实、活跃假设、下一步。
4. [DECISIONS.md](DECISIONS.md)：带日期和状态的决策日志（含已推翻的决定）。
5. [knowledge/INDEX.md](knowledge/INDEX.md)：技术知识库入口与证据等级。

按需深入：`knowledge/` 的主题文件；当前实验 `experiments/<id>/`；历史材料 `archive/`（旧纲领、旧日志、旧知识库、历史实验源码与原始数据）。**不要在启动时加载 archive。**

## 目录

| 路径 | 内容 |
|---|---|
| `PRINCIPLES.md` | 长期原则（不随单次实验改写） |
| `STATE.md` | 当前状态（每阶段重写，保持短） |
| `DECISIONS.md` | 决策日志（追加式，旧条目改状态不删除） |
| `knowledge/` | 证据知识库：`INDEX`、`landscape`、`learning`、`architecture`、`compute`、`open-problems` |
| `experiments/` | 当前进行/刚完成的实验（源码、原始数据、报告） |
| `archive/` | 历史实验与旧文档快照（`archive/README.md` 是索引） |
| `tools/` | 文档检查与完整性审计工具 |

## 当前判断（一段话）

截至 2026-12-18，没有已核实证据表明「训练大模型需要海量算力」已被改变：所有数量级收益都在推理/长上下文/通信/小规模竞赛侧。在线/持续学习在 2026 年已是活跃方向（In-Place TTT、MesaNet、HOPE/NL、SHINE、LiT、MemoryBench），六篇关键论文已核原文，所有大收益都依赖预训练底座、超网络、按文档匹配、任务边界、长上下文持续训练或额外推理算力。我们自己的 P1/P1b 探针存在协议缺陷，暂不能作为路线依据。当前先修测量底座（P0 运行中）；路线未锁定。

## 每阶段收尾（默认执行）

1. 更新 `knowledge/` 对应主题（数字带证据等级和口径）。
2. 重写 `STATE.md` 的当前状态；需要时在 `DECISIONS.md` 追加决策。
3. 旧文档/旧实验移入 `archive/` 并在 `archive/README.md` 登记；保留源码与原始数据。
4. 运行 `py -3.14 research/tools/doc_audit.py`，确认链接有效、启动集不膨胀、历史内容完整。
5. 提交并推送；推送后核对远端。
