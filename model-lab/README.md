# Model Lab

从零实现、学习并验证生成式模型组件的工程库。核心算法自己写、可读、可测、可复现，只把张量运算与自动求导交给 PyTorch；不用第三方 LLM API 或 Hugging Face Transformers 替代核心模型。与 [research/](../research/README.md) 并行协作，为研究探针提供组件与基线。

## 当前状态

当前聚焦文本模型：从零实现的字符级 Decoder-only Transformer，包括训练、验证/测试计算、Checkpoint 恢复、微调、问答数据模式和贪心生成。长线方向不锁定；具体模块现状见 [docs/architecture.md](docs/architecture.md)，阶段路线见 [docs/roadmap.md](docs/roadmap.md)。

## 环境

需要 Python 3.14（`py -3.14`）与项目 `.venv`；PyTorch 当前基线为 2.13.x（CPU 可用，有 CUDA 时自动使用）：

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe scripts\check_environment.py
.venv\Scripts\python.exe -m pytest tests -q
```

## 快速上手

**基础语料预训练**（`model-lab/examples/foundation/pretraining.txt`，100,175 字符、2,472 字符词表）：

```powershell
.venv\Scripts\python.exe -X utf8 scripts\train_chat.py --data examples\foundation\pretraining.txt --max-characters 0 --epochs 3 --context-length 64 --checkpoint checkpoints\foundation-demo.pt
```

**问答训练与提问**（示例数据仅用于流程验证）：

```powershell
.venv\Scripts\python.exe -X utf8 scripts\train_chat.py --data-format qa --data examples\qa_basics.jsonl --epochs 200 --learning-rate 0.003 --context-length 32 --batch-size 16 --checkpoint checkpoints\qa.pt
.venv\Scripts\python.exe -X utf8 scripts\ask_chat.py --checkpoint checkpoints\qa.pt --question "水的化学式是什么"
```

**继续训练**：`--resume checkpoints\model.pt --epochs 5`（沿用原数据与优化器状态，避免覆盖已有模型；不带 `--resume` 时输出文件已存在会拒绝覆盖）。

**微调**：`--finetune checkpoints\pretrained.pt --data ... --checkpoint checkpoints\finetuned.pt`（继承参数与固定词表，新优化器；新数据字符须在原词表内）。

查看全部参数：`.venv\Scripts\python.exe scripts\train_chat.py --help`。数据说明、问答格式与验收边界见 [examples/foundation/README.md](examples/foundation/README.md)、[docs/question-answer-training.md](docs/question-answer-training.md) 和 [docs/text-dataset.md](docs/text-dataset.md)。

## 目录与文档

| 路径 | 内容 |
|---|---|
| `src/model_lab/` | 从零实现的模型组件、数据/训练/生成工具 |
| `scripts/` | 环境检查、数据准备、训练/问答、提问脚本 |
| `tests/` | 单元与端到端测试 |
| `examples/` | 小型演示语料、问答数据与基础知识数据包 |
| `docs/` | 按组件教学文档与设计说明，按需查阅 |

常用文档入口：[architecture.md](docs/architecture.md)（当前架构）、[roadmap.md](docs/roadmap.md)（阶段计划）、[glossary.md](docs/glossary.md)（术语）、[question-answer-training.md](docs/question-answer-training.md)（问答/微调）、[character-tokenizer.md](docs/character-tokenizer.md)、[training-loop.md](docs/training-loop.md)、[decoder-only-model.md](docs/decoder-only-model.md)、[autoregressive-generation.md](docs/autoregressive-generation.md)。开发与验证约定见 [AGENTS.md](AGENTS.md)。

当前不包含：采样策略、KV Cache、流式输出；这些只是现状，不是永久范围限制。长期可扩展到图像/视频等方向，但路线由实际证据决定。
