# P0d：剂量归一化确认协议（val 调参 + 独立划分 + 3 规模）（2026-12-19 预注册）

预注册时间：2026-12-19，**在运行本实验任何数据之前写入**。本实验是 P0c（[../20261219-lr-dose/REPORT.md](../20261219-lr-dose/REPORT.md)，R）的确认协议，不扩规模、不锁定路线。

## 1. 问题与假设

P0c 在 P0/P0b 同分布划分（`split_seed=20261218`）、medium/large 两档、固定 `lr0_ref=3e-3`、无 val 调参下发现：把总学习率剂量按 `M_ref/M` 归一化（`dose_const` 总剂量恒 1D；`dose_cos` 总剂量恒约 0.55D）可使 M=16 纯在线达到预注册 `ABSOLUTE-RECOVERY`（4/4，3/3 种子；Δ16 +1.08–+2.19 bpc），支持「固定 lr0 下高预算崩溃主要由总 lr 剂量随 M 累积驱动」。P0c 的边界包括：固定 `lr0_ref`、未做 val 调参、单一划分、仅两 scale、网格未覆盖低于 3e-3 的 lr。

一个关键替代解释：P0c 的「恢复」可能只是因为高预算 baseline 在固定 `lr0=3e-3` 下步长过大，而低 lr（如 7.5e-4）本来就更好；用标准 val 调参为每个预算选 lr，可能也能恢复，甚至更好；或者 val 调参会选出不同于 `1/M` 的规律。本实验只回答：

> 在新的独立划分（`split_seed=20261220`）与 3 个规模（small/medium/large）上，允许用同一 val 网格为每个 `(scale, schedule, M)` 独立选择 lr（常数 / 余弦两日程）后，P0c 的绝对恢复是否仍成立？val 选出的 lr* 是否随 M 下降？val 调参后的纯在线与同划分同预算 Offline、n-gram 强基线相比如何？

**独立设置**：本实验的「独立」指（a）新的段落划分种子 `20261220`（val/test 流与 P0/P0c 不同，val 调参在全新的 val 流上独立进行）；（b）恢复 P0 使用但 P0c 未覆盖的 `small` 规模，使结论覆盖 P0 同口径的 3 个规模。**不是第二语料**；语料仍为同一 100k 中文文本，外部效度到第二语料另立探针。

预注册假设：

- **H_recovery（主假设）**：在新划分、3 规模、val 网格调参下，`const` 与 `cos` 两种日程在 M=16 对固定 lr baseline 仍达到绝对恢复（定义见 §6）。若 3 scale × 2 日程共 6 个 `(scale, schedule)` 单元全部 `ABSOLUTE-RECOVERY`，记 `CONFIRMED`；1–5 个记 `PARTIAL`；0 个记 `NOT-CONFIRMED`。
- **H_lr_scale（机制假设）**：val 独立选出的最优 lr* 随预算增大而下降，即每个 `(scale, schedule)` 都有 `lr*(M=16) < lr*(M=4)`（6/6 支持；记录是否接近 `1/M`（4×）或 `1/√M`（2×），只作描述）。
- **H_fixed_collapse（描述性复核）**：固定 `lr=3e-3` 时，新划分上 high-budget 崩溃方向是否与 P0/P0b/P0c 一致（M=16 比 M=4 差）。不用于主判定。
- **H_none（替代结果）**：`NOT-CONFIRMED`；则 P0c 的固定-lr0 恢复不能推广到 val 调参 + 新划分 + 3 规模，不能把「1/M 剂量归一化」当作稳健机制。
- **次要描述**：val 调参后的纯在线 vs 同划分同预算 Offline / n-gram；调参 FLOPs 成本披露（见 §5）。

## 2. 数据与划分

- 语料：`model-lab/examples/foundation/pretraining.txt`，100,175 字符、2,472 字符词表、507 个非空段落，sha256 `dd0f23a88e2cae217e9c2471ba9fe6db8a0e6ac66c3cd7dc1f5c4c298508a1a9`。tokenizer 与 P0/P0b/P0c 一致：`CharacterTokenizer.from_text(全文)`，`V=2472`，`uniform bpc=log2(2472)=11.2715`。
- **主划分（新）**：`split_seed=20261220`，段落级 70%/15%/15%（同 P0 的 `split_paragraphs` 逻辑：段落列表 `random.Random(seed).shuffle`，`a=int(n*0.70)`, `b=int(n*0.85)`，`\n\n` 重接）。预计算统计（仅数据性质）：
  - train：74,253 字符，1,160 个 64 字符块（目标字符 74,240）；
  - val：13,727 字符，214 个块（目标字符 `T_val=13,696`）；
  - test：12,190 字符，190 个块（目标字符 `T_test=12,160`）。
- 块与评估：非重叠 64 字符块（块内目标右移 1，每块重置 GRU 隐状态）；prequential 评估：按流顺序对当前块先以 `step=0` 更新前的前向计分（bits/字符，bpc = mean cross-entropy / ln2），再执行更新。所有在线/val 调参都使用这一协议。
- **legacy 划分**：`split_seed=20261218`（P0c 同划分：train 72,529 / val 15,176 / test 12,465 字符；train/val/test 块 1,133/237/194，`T=12,416`），仅用于 §4 的两个实现复现门。
- 不使用 topic-shift；不使用第二语料；test 流不参与任何调参。

## 3. 模型、预算与固定环境

- 模型：与 P0/P0c 相同的 `CharGRU`：`Embedding(V,E) → GRU(E,H) → Linear(H,V)`。
  - `small`：`(E,H)=(16,24)`，`N=104,376`（与 P0 相同）；
  - `medium`：`(E,H)=(24,64)`，`N=237,288`；
  - `large`：`(E,H)=(32,128)`，`N=460,200`。
- 初始化：`torch.manual_seed(seed)` 后构造模型；test 种子 `{0,1,2}`。
- 预算：`M ∈ {4, 16}`（只跑端点以控制成本；M=4 为锚点，M=16 为主端点；不跑 M=8）。每块执行 M 个 AdamW 更新步（AdamW 默认超参，与 P0/P0c 相同）。
- 线程数固定 16（P0/P0c 数值路径）；CPU；Python 3.14 / torch CPU 以 `raw.json` 记录为准。
- 学习率参考：`lr0_ref=3e-3`（P0 val 选择；仅作参考与网格定位），`M_ref=4`。本轮**允许 val 调参**（见 §4），不再固定单一 lr。

## 4. 实验臂与调参协议

所有 `(scale, M, seed)` 使用相同初始化、相同数据流、相同 prequential 协议；同一 `(scale, M)` 的不同臂按 seed 配对。

### 4.1 固定 lr baseline（`fixed`）

- **主划分新 test 流**：constant `lr=3e-3`（P0/P0b/P0c 的 baseline），3 scale × M∈{4,16} × seeds {0,1,2}，共 18 run。用于测量未做剂量归一化/未调参时的行为 `B(scale,M)` 与绝对锚点 `B(scale,4)`。
- **legacy 实现复现门（在 legacy test 流，仅 2 个 cell）**：
  - **Gate G1**：`medium, M=4, const lr=3e-3`，seeds {0,1,2}，均值须与 P0c `baseline` medium M=4 均值 `8.8855` 差绝对值 ≤ 0.005 bpc（P0c raw 精确值 8.88554；预期逐位复现）。
  - **Gate G2**：`medium, M=16, const lr=7.5e-4`，seeds {0,1,2}，均值须与 P0c `dose_const` medium M=16 均值 `8.7177` 差绝对值 ≤ 0.005 bpc（P0c raw 精确值 8.71770；预期逐位复现）。
  - 两门任一失败：停止并归档，不解释后续调参臂。

### 4.2 val 调参臂（`const` 与 `cos`）

- 网格：`G = (3e-4, 7.5e-4, 1.5e-3, 3e-3, 6e-3, 1e-2)`（6 个值；包含 P0c 三个剂量锚点 7.5e-4/1.5e-3/3e-3，向下扩展到 3e-4，向上到 1e-2；P0 legacy val 显示 `3e-2` 在全部 6 个 `(scale,M)` 单元均远差于 `3e-3`，故不纳入；`1e-2` 在 P0 `small M=4` 曾优于 `3e-3`（val 9.0361 vs 9.1081），保留在网格以免人为削弱低预算臂）。
- 日程（`S = 214·M` 为 val 流总更新步，或 `S=190·M` 为 test 流总更新步）：
  - **`const`**：所有步 `lr_s = lr_candidate`（常数）。
  - **`cos`**：`lr_s = lr_candidate · g(s)`，`g(s) = 0.1 + 0.9·0.5·(1 + cos(π·s/(S−1)))`（峰值→10% 峰值，与 P0b decay / P0c dose_cos 同一形状）。
- **val 选择**：对每个 `(scale, schedule, M)`，对每个候选 `lr_candidate ∈ G`：用 seed 0 初始化模型，在**新 val 流**（214 块，`T_val=13,696` 目标字符）上按 prequential 运行 M 内步，记录 `val_bpc`。选 `lr* = argmin val_bpc`；若完全并列取较小 lr。整个选择只使用 val 流与 seed 0；不使用 test 数据或 test 结果。
- **test 评估**：对每个 `(scale, schedule, M)`，使用选定的同一 `lr*`（不按 test seed 重新调参），以 seeds {0,1,2} 在新 test 流（190 块，`T_test=12,160`）上运行 prequential，记录逐种子 `test_bpc` 与均值 `T(scale, schedule, M)`。
- 调参规模：3 scale × 2 schedule × 2 M × 6 lr × seed0 = 72 个 val run；test 评估 3×2×2×3 = 36 个 tuned run；加 fixed 18 run、gates 6 run、Offline/n-gram 见 §4.3。

### 4.3 同划分锚点（次要对比，不改主判定）

- **Offline（新划分）**：沿用 P0 `train_offline`：train 块随机打乱、batch=32、AdamW，处理字符预算 `M·T_test`（M=4/16），lr 网格 `{1e-3, 2e-3, 4e-3}` 在 seed 0 上用新 val 流 frozen 评估选择（argmin val bpc，并列取较小 lr）；选定 lr 后在新 test 流 frozen 评估 seeds {0,1,2}。记录实际处理字符与 `total_flops = 6N·processed_train_chars + 2N·T_test`（P0 口径）。3 scale × 2 M × (3 lr val sweep + 3 test seeds)。
- **n-gram（新划分）**：沿用 P0 `OnlineNgramMixer`（orders 1..5，`alpha ∈ {8,16,32,64}`，`eta ∈ {0.02,0.05,0.1}`）：每个组合在 train 流更新后在 val 流在线评估，选 argmin val bpc（并列取最先出现者，与 P0 一致）；选定后 fresh mixer 在 train 流更新，再在 test 流分别在线/冻结评估。FLOPs 口径同 P0：online `75`/字符、frozen eval `40`/字符（K=5；train/test 字符数减 5 的边界）。
- 说明：新划分的 test 流与 P0 不同，P0 的 Offline/纯在线数值不能直接逐点对照；本实验在新划分上重跑同协议锚点。

## 5. 总 FLOPs 记账

沿用 P0/P0c 解析口径（1 MAC = 2 FLOPs；不计内存/采样/标量 Python 开销）：

- **在线单 run（test 或 val）**：`6·N·M·T_stream`，其中 `T_stream` 为该流目标字符数（test 12,160；val 13,696）。学习率调度不增加模型 FLOPs。
- **val 调参成本（必须披露）**：每个 `(scale, schedule, M)` 的调参消耗 `|G| × 6·N·M·T_val = 6 × 6·N·M·13,696` FLOPs（seed0 的 6 个候选，各跑一次完整 val 流）；全部 72 个 val run 的总和另行记录。**主对比表**按单次 test 流运行 FLOPs 匹配（与 P0/P0c 口径一致）；另报告「搜索含入」的总 FLOPs（调参成本 + test 流成本），且明确调参成本只会使在线方案相对劣势，不会制造优势。
- **fixed 臂**：单次 test 流 `6·N·M·T_test`；无调参成本。
- **Offline**：`6·N·processed_train_chars + 2·N·T_test`（实际处理字符，含 batch 取整）；val 选择成本（3 个 lr 各训练 + frozen val 评估）在调参成本中披露。
- **n-gram**：`75·(train_chars+test_chars)`（online）、`75·train_chars + 40·test_chars`（frozen），边界字符数减 5。
- 墙钟只作诊断，不作为受控指标。

## 6. 预注册判据（结果出来不改读）

### 0. 门与健全性

- **G1、G2 必须都通过**（见 §4.1，容差 ±0.005 bpc）；失败则停止、归档，不解释主结果。
- 自动检查（`analyze.py`）：数据 sha256 与划分统计与 §2 一致；18 个 test 模型 cell（54 run）与 72 个 val run 的 FLOPs 公式、剂量（`Σlr_s = lr*·S`（const）或 `lr*·Σg(s)`（cos））、均值错误为 0；val 选择只依赖 val_bpc；test 未参与选择；Offline 健全性（所有 mean test bpc < 11.2715）；n-gram 存在且口径一致。
- 若任一健全性检查失败：停止并归档，不发布主判定。

### 1. 主判据：H_recovery（每个 `(scale, schedule)` 共 6 个单元分别判定）

记 `B(s,M)` = 新划分 `fixed` 在 M 的 3 种子均值；`T(s,sch,M)` = 新划分 val 调参臂 `sch ∈ {const, cos}` 在 M 的 3 种子均值（用该 `(s,sch,M)` 的 val-selected `lr*`）；`T16_seed[k]`、`B16_seed[k]` 为 seed k 的 test bpc（k=0,1,2）。

- `Δ16(s,sch) = B(s,16) − T(s,sch,16)`（正 = 调参臂更好）。
- **相对恢复（P0c 兼容）**：`Δ16 ≥ 0.2 bpc` **且** 3/3 配对 seed `T16_seed[k] < B16_seed[k]` **且** `T(s,sch,16) ≤ T(s,sch,4)`。
- **绝对恢复**：相对恢复 **且** `T(s,sch,16) ≤ B(s,4)`。
- 单元状态标签：
  - `ABSOLUTE-RECOVERY`：绝对恢复成立；
  - `RELATIVE-ONLY`：相对恢复成立但 `T16 > B4`；
  - `POSITIVE-NOT-RECOVERED`：`Δ16 ≥ 0.2` 且 3/3 种子改善但 `T16 > T4`；
  - `NO-SUPPORT`：其他。
- **确认状态**：
  - `CONFIRMED`：6/6 个 `(scale, schedule)` 单元 `ABSOLUTE-RECOVERY`；
  - `PARTIAL`：1–5 个单元 `ABSOLUTE-RECOVERY`；
  - `NOT-CONFIRMED`：0 个单元 `ABSOLUTE-RECOVERY`。
- **H_recovery 支持 = `CONFIRMED`**；`PARTIAL`/`NOT-CONFIRMED` 如实报告，不强行宣布成功。

### 2. 机制判据：H_lr_scale

- 对每个 `(scale, schedule)` 比较 val 选出的 `lr*(M=16)` 与 `lr*(M=4)`：`lr*(M=16) < lr*(M=4)` 记「下降」。
- 6/6 个单元都下降 → **H_lr_scale 支持**；否则报告比例（如 5/6 为部分支持）。
- 只报告 lr* 比值并与 4×（1/M）和 2×（1/√M）对照，不作「恰好 1/M」的强断言（网格是离散的）。

### 3. 次要报告（不改主判定）

- 固定 lr 在新划分上的崩溃复核：`B(s,16) − B(s,4)` 逐 scale。
- 各臂在 M=4/16 的均值±总体标准差、逐种子 bpc、实际 FLOPs、lr 剂量。
- val 调参完整 sweep（每个候选 lr 的 val_bpc）与选中 lr*。
- **在线 vs 同划分同预算 Offline**：同 scale、同 M 下比较 tuned 最好 bpc（const/cos 中较低者）与 Offline 均值及实际 FLOPs；若在 M=16 不能在所有 3 个规模上优于 Offline，明确写「未优于同预算 Offline」。同时报告交叉所需 FLOPs 倍数（粗略）。
- **n-gram 强基线**：新划分 n-gram online/frozen 的 test bpc、总 FLOPs；所有神经条件与它的 bpc 差和 FLOPs 倍数；若不优于 n-gram，明确写「未优于 n-gram 强基线」。
- 调参 FLOPs 披露：每 `(s,sch,M)` 调参成本、全部调参总成本、单 test run 成本、搜索含入总成本。
- 与 P0c（legacy 划分）的对照仅作参考（划分不同，不逐点比较）。

### 4. 多重性与路线边界

- 本实验为确认/证伪性筛选，3 种子、6 个主判定单元、未做多重比较校正；任何 `CONFIRMED` 仍需第二语料与独立复现。
- 即便 `CONFIRMED`，也不得宣称超过 n-gram（除非数据上确实所有神经条件 ≤ n-gram，目前量级差距 1–2 个数量级）或锁定在线/持续学习路线；仍须报告同预算 Offline 对比。
- 结论边界：单一 100k 中文字料（新划分）、字符 GRU、3 个规模（104k/237k/460k）、M∈{4,16}、3 种子、单 seed val 选择；不外推为通用学习律。

## 7. 停止条件

- 只跑上述协议：3 scale × M∈{4,16}；fixed、const、cos；val 网格恰为 6 个 lr；Offline 网格恰为 3 个 lr；n-gram 网格同 P0；legacy 仅 G1/G2 两个 cell。**不跑 M=8、不扩 scale、不扩预算、不跑 topic-shift、不换语料、不临时加臂/加 lr/改日程**。
- G1 或 G2 失败：停止并归档，不解释调参臂。
- 运行中断：保留日志与 `checkpoint.json`（每 run 落盘，带 data/env/config/source 签名），用同一命令续跑；不改判据/臂/数据。
- 结果后的下一轮：
  - `CONFIRMED` → 下一轮做**第二语料外部效度**（约 1MB 公开文本，先预注册）或研究剩余在线–离线差距机制；不立即扩规模。
  - `PARTIAL`/`NOT-CONFIRMED` → 记录负/混合结果；下一轮改走第二语料外部效度或 n-gram/检索混合记忆，先预注册。

## 8. 产物与复现

- 目录：`research/experiments/20261219-dose-confirm/`。
- 源码：`confirm_probe.py`（实验）、`analyze.py`（只读汇总）。
- 运行（仓库根目录，Windows PowerShell）：
  `model-lab\.venv\Scripts\python.exe -X utf8 research\experiments\20261219-dose-confirm\confirm_probe.py *> research\experiments\20261219-dose-confirm\run.log`
- 分析（生成 `ANALYSIS.md`）：
  `$env:PYTHONIOENCODING='utf-8'; cmd /c "model-lab\.venv\Scripts\python.exe -X utf8 research\experiments\20261219-dose-confirm\analyze.py > research\experiments\20261219-dose-confirm\ANALYSIS.md 2>&1"`
- 产物：`PROTOCOL.md`、`confirm_probe.py`、`analyze.py`、`raw.json`（逐 run bpc、FLOPs、lr 剂量、val sweep、Offline/n-gram、门、数据哈希、环境、墙钟）、`checkpoint.json`（每 run 记录，签名与 raw 的 data/env/config/source 一致）、`ANALYSIS.md`、`REPORT.md`、`run.log`；若中断另写 `RUN_NOTES.md`。
- 预计墙钟：val 调参约 36–42 分钟 + test 约 25 分钟 + Offline/ngram/门约 5 分钟（合计约 65–75 分钟；按 P0c 吞吐估算，受负载影响）。进程会在每 run 后写 checkpoint，若被工具 60 分钟上限终止，用同一命令续跑。

## 9. 预注册声明

本文件在运行 P0d 任何实验数据之前写入。除修复实现 bug（必须记录在 `RUN_NOTES.md` 并说明不影响判据）外，不在看到结果后修改数据、臂、网格、判据或停止条件。
