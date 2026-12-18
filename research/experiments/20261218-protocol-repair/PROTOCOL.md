# P0 协议修复实验：同分布、多规模、匹配总 FLOPs 的在线/离线基线（2026-12-18）

预注册时间：2026-12-18，运行前写入。本实验是 P1b 协议审计后的修复重跑，不把结果当路线定论。

## 1. 要回答的问题

在**同分布 held-out** 评估、**匹配总 FLOPs**、多种子、多规模下：

1. 离线字符 GRU 锚点在修复数据划分与训练预算计数后，能否通过健全性检查（显著优于均匀分布且验证/测试接近）？
2. 纯在线 GRU（从随机初始化只在测试流上 prequential 更新）、离线+在线 GRU、离线 GRU 在相同总 FLOPs 下的 bpc 如何排序？
3. 在线 n-gram 混合（约 75 FLOPs/字符）处在什么位置？神经模型要花多少倍 FLOPs 才能超过它？
4. 旧的「话题偏移」压力划分下，在线适应优势是否只是分布偏移现象？

## 2. 对 P1b 的审计发现（重跑依据）

- `online_stream()` 没有起点参数，`offline+online` 从 `s=0` 重跑整个 80% 训练段再进入评估段：不是「在评估段适应」，且 FLOPs 少算。
- `train_offline()` 使用 `TextSequenceDataset`（stride=1 滑动窗口），每轮实际处理约 `(N-64)×64` 个目标字符，而 FLOPs 公式按 `N` 个字符算，低估约 64 倍，同时离线被喂了远多于在线方法的梯度步。
- 前 80% / 后 20% 是连续切分，话题不同且不对称：离线在 OOD 后 20% 上冻结评估，在线却在同一后 20% 上继续更新。
- 单种子、单规模、没有匹配总 FLOPs 曲线；在线学习率只在训练段上选；预注册判据事后改读。

本实验修复以上问题，并保留原始数据、源码与种子。

## 3. 数据与划分

- 数据：`model-lab/examples/foundation/pretraining.txt`（sha256 记录在运行输出中），100,175 字符、2,472 字符词表。
- **主划分（same-distribution）**：按空行切为 507 个非空段落；固定随机种子 `20261218` 打乱段落，按段落数 70%/15%/15% 分到 train/val/test（354/76/77 段，约 71.8k/15.0k/12.3k 字符）。各 split 用 `\n\n` 重新连接。词表由全文件构建，所有条件共用。
- 评估/训练序列：每个 split 切成不重叠的 64 字符块（输入 64、目标右移 1），每块独立重置 GRU 隐状态。
- **次要压力划分（topic-shift）**：原 P1b 的连续切分（前 80% 训练、后 20% 测试），只用于检验旧现象的来源；不参与主判定。

## 4. 条件与预算匹配

GRU 结构：`Embedding(V,E) → GRU(E,H) → Linear(H,V)`；scales（小/中/大）为 `(E,H) = (16,24)/(24,64)/(32,128)`，参数量约 104k/237k/460k。所有 neural 条件使用 3 个初始化种子 `{0,1,2}`。

总 FLOPs 记账（解析估计，1 MAC = 2 FLOPs，沿用 `6N` 前向+反向、`2N` 仅前向约定）：

- 离线训练每个字符：`6N`；离线冻结测试每个字符：`2N`。
- 在线每个字符每个内步（含预测用的首步前向）：`6N`；所需测试前向不再单独计。
- n-gram：更新步 `13K+10 = 75` FLOPs/字符（K=5）；仅前向冻结评估 `6K+10 = 40` FLOPs/字符。
- 超参搜索的验证开销不计入总 FLOPs，但完整记录搜索网格与验证结果。

设 `T = 测试块字符数`（主划分 12,416）。预算倍数 `M ∈ {1,2,4,8,16}`，目标总训练/适应字符步 = `M·T`：

| 条件 | 训练/适应方式 | 总 FLOPs（忽略批次取整） |
|---|---|---|
| Offline | 在 train 块上训练 `M·T` 个字符步（可多轮/部分轮），冻结评估 test | `6N·M·T + 2N·T` |
| Offline+Online | 先 Offline 训练 `(M−1)·T` 步，再在 test 流上 prequential 适应 1 步/块（`M≥2`） | `6N·M·T` |
| Pure online | 随机初始化，只在 test 流上 prequential 更新，每块 `M` 个内步 | `6N·M·T` |
| n-gram online/frozen | 先在 train 流上更新，再在 test 流上在线/冻结评估 | 分别约 `75·(train+test)` / `75·train+40·test` |

说明：Offline 与 Offline+Online 共享同一 train 流；Offline+Online 与 Pure online 允许从测试流学习（这是在线学习的定义），Offline 不允许。所有方法同一 test 块、同一评估口径（每块预测先于该块更新，bpc = 块平均 cross-entropy / ln2）。

## 5. 超参数选择（只用验证集）

- Offline lr ∈ `{1e-3, 2e-3, 4e-3}`，按 `(scale, 预算)` 在 val 块上选最优。
- Offline+Online 适应 lr ∈ `{1e-3, 3e-3, 1e-2}`：用 seed 0 在 train 上按所选 offline lr 预训练，再在 val 流上适应并选最优；测试种子沿用。
- Pure online lr ∈ `{3e-3, 1e-2, 3e-2}`：seed 0 从随机初始化在 val 流上按对应内步数选最优。
- n-gram：`alpha ∈ {8,16,32,64}`、`eta ∈ {0.02,0.05,0.1}`，在 train 流学习后在 val 流上选最优。
- 测试块只在最终评估时使用，不参与任何选择。

## 6. 预先写下的判据（结果出来后不改读）

- **健全性检查（必须通过才解释在线结果）**：Offline 在最大预算（M=16，任一 scale）的测试 bpc 必须显著低于均匀分布（`log2(2472)=11.27`），且测试 bpc 与同模型验证 bpc 的差 ≤ 1.0 bpc（同分布无大偏移）。若失败，停止并排查数据划分/代码，不拿结果做路线判断。
- **纯在线 vs 匹配预算 Offline**：在相同 `scale` 与 `M` 下，若 Pure online 的平均测试 bpc 比 Offline 低 ≥ 0.2 bpc，且 3 个种子中至少 2 个方向一致，并且在 ≥2 个预算上成立，则记为「纯在线在同分布匹配成本下有正信号（需更大规模复核）」；否则记为无优势/负结果。
- **Offline+Online vs 匹配预算 Offline**：若平均测试 bpc 改善 ≥ 0.1 bpc、3 个种子全部方向一致，且 ≥2 个预算成立，则记为「适应有正信号」；否则记为无稳定收益。
- **相对 n-gram 强基线**：所有 neural 结论必须同时报告其总 FLOPs 与 n-gram 的对比；若 neural 在 bpc 上未超过 n-gram，不得宣称优于强基线。记录交叉所需的 FLOPs 倍数（粗略）。
- **Topic-shift 压力划分**：若 Offline+Online 在该划分上比同预算 Offline 改善 ≥ 0.2 bpc 且 3/3 种子一致，则支持旧观察是「话题偏移适应效应」；主划分上若无同样收益，则不能把它写成通用在线学习优势。
- **停止条件**：本轮只跑这些规模、种子与预算；无论结果如何不立即扩规模。根据结果只更新知识库/决策，并设计下一轮机制探针。

## 7. 输出与复现

- 目录：`research/experiments/20261218-protocol-repair/`
- 源码：`protocol_repair.py`；运行：`model-lab/.venv/Scripts/python.exe -X utf8 research/experiments/20261218-protocol-repair/protocol_repair.py`
- 产物：`raw.json`（全部逐种子原始结果、超参、FLOPs、哈希、环境）、`REPORT.md`（结果与解释）。
