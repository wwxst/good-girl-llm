# AGENTS.md — 路由

本仓库是 monorepo，包含两条相互独立的工作线。**本文件只做路由，不重复细则**；进入某个子目录工作前，先读该子目录的 `AGENTS.md`，它在对应范围内是权威规则。

| 工作范围 | 先读 | 一句话概括 |
|---|---|---|
| `research/` | [`research/AGENTS.md`](research/AGENTS.md) | 研究档案：先读报告与数据再动代码；实验完成后默认由助手主动推送到 `main`。 |
| `model-lab/` | [`model-lab/AGENTS.md`](model-lab/AGENTS.md) | 工程库：Commit-driven、功能分支 + PR + Review PASS 才合并、最小实现、核心组件必须有测试。 |

## 边界规则

1. 两条线互不依赖：不要在 `research/` 里引用 `model-lab/` 的代码，反之亦然；也不要跨目录顺手重构。
2. 两套 Git 纪律各自生效：在 `research/` 范围内按研究线规则可直接推送 `main`；在 `model-lab/` 范围内禁止直接改 `main`，必须走功能分支与 Review。一次改动同时涉及两边时，拆成独立提交。
3. 根目录只放总览与路由：`README.md`、`AGENTS.md`。两条线的细节写进各自子目录，不在这里复制维护。
4. 根目录改动保持最小，不借机重写子目录文档。
