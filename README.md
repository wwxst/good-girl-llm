# Good Girl LLM

目标：从零研发一款能与主流先进大模型竞争的自主通用大语言模型。不靠微调、蒸馏或套壳现有模型；以小团队、可迁移硬件（当前为 i5-14400F + 32GB + AMD RX 7650 GRE 8GB）为约束，检验能否把达到同等能力所需的总算力/数据/学习成本降下来。规模不是目标，可验证的效率突破才是。

## 两条工作线

- **research/**：研究问题、文献证据、实验、知识库与决策。入口 [research/README.md](research/README.md)。新对话最少读 [research/STATE.md](research/STATE.md) + [research/PRINCIPLES.md](research/PRINCIPLES.md) + [research/knowledge/INDEX.md](research/knowledge/INDEX.md)。
- **model-lab/**：从零实现的 PyTorch 模型工程库，提供可读、可测、可复现的基线与实验床。入口 [model-lab/README.md](model-lab/README.md)。

两条线可以协作：研究探针可以直接 import model-lab 的组件（例如 `model_lab` 的 Transformer、Tokenizer、Loss）；model-lab 不依赖 research 的具体脚本。历史实验、旧纲领和旧文档都在 [research/archive/](research/archive/)，只在追溯时查阅。

## 快速入口

| 想了解 | 读 |
|---|---|
| 当前阶段、活跃假设、下一步 | [research/STATE.md](research/STATE.md) |
| 长期原则、证据标准、自主边界 | [research/PRINCIPLES.md](research/PRINCIPLES.md) |
| 研究决策及被推翻的旧路线 | [research/DECISIONS.md](research/DECISIONS.md) |
| 技术知识库（按需深入） | [research/knowledge/INDEX.md](research/knowledge/INDEX.md) |
| 当前实验 | [research/experiments/](research/experiments/) |
| 历史实验源码与数据 | [research/archive/experiments/](research/archive/experiments/) |
| 工程库用法与规则 | [model-lab/README.md](model-lab/README.md) · [model-lab/AGENTS.md](model-lab/AGENTS.md) |

重构前快照：`git tag snapshot-pre-refactor-20261218`（2026-12-18，含旧文档与旧知识库只读副本 `research/archive/docs/pre-refactor-20261218/`）。
