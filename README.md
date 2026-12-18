# Good Girl Lab

这个仓库是一个 monorepo，包含两条相互独立的工作线：一条做**研究**（智能如何从经历中形成），一条做**工程**（从零实现并训练生成式模型）。一个入口，各自独立。

| 目录 | 是什么 | 从这里开始 |
|---|---|---|
| [`research/`](research/README.md) | **Good Girl LLM**：低资源发育型智能研究档案。研究纲领、实验报告、源码与逐种子原始数据。 | [`research/README.md`](research/README.md) · [`research/AGENTS.md`](research/AGENTS.md) |
| [`model-lab/`](model-lab/README.md) | **Model Lab**：教学型工程库，用 Python + PyTorch 从零实现并训练 Decoder-only Transformer。 | [`model-lab/README.md`](model-lab/README.md) · [`model-lab/AGENTS.md`](model-lab/AGENTS.md) |

## 目录结构

```text
.
├── README.md          ← 本文件：总入口
├── AGENTS.md          ← 协作规则路由（细则在各自子目录）
├── research/          ← 研究线（Good Girl LLM）
│   ├── README.md / AGENTS.md
│   ├── RESEARCH_PROGRAM.md / RESEARCH_LOG.md / DIRECTION.md
│   └── dev/、dev-03*/、etn-01/ …   各实验目录（报告 + 源码 + 原始数据）
└── model-lab/         ← 工程线（Model Lab）
    ├── pyproject.toml
    ├── src/model_lab/、tests/、docs/、scripts/、examples/
    └── README.md / AGENTS.md
```

## 两条线的关系

- 并列存放，不共享代码、不互相 import、没有统一的安装入口。
- 研究线按自己的节奏追加实验归档；工程线按 Commit 逐个实现模型组件。
- 工程线的 Transformer 实现与 `docs/` 可作为研究线的知识参考，但当前不存在依赖关系。

## 历史

- `research/` 原为 [wwxst/good-girl-llm](https://github.com/wwxst/good-girl-llm)，保留了原有 69 条提交历史；其 `README.md`、`AGENTS.md` 已移入 `research/`。
- `model-lab/` 原为 [wwxst/model-lab](https://github.com/wwxst/model-lab)，以压缩后的单次导入提交并入（来源 `main` @ `a876fd3`），原仓库归档只读。
