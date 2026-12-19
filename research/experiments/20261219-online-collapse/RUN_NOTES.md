# P0b 运行记录（2026-12-19）

## 1. 第一次运行：被 60 分钟工具超时终止

- 预注册提交：`8abb3ce`（PROTOCOL.md + collapse_probe.py），时间 2026-12-19 10:05。
- 启动：约 10:06，命令与 PROTOCOL §7 一致，后台运行，显式 timeout=3,600,000 ms。
- 终止：约 11:06，工具在 60 分钟处发送 SIGTERM（exit 143）。不是代码异常、数据错误或服务器重启；进程已退出，未写 `raw.json`。
- 中断日志保留为 `run.interrupted-20261219-60min.log`（UTF-16LE，PowerShell `*>` 重定向）。

日志中已完成的 cell 均值（只有 cell 均值，无逐种子，因此**不能**作为 `raw.json` 数据复用）：

| scale | arm | M | mean test bpc | 3 seeds wall (s) |
|---|---|---:|---:|---:|
| medium | baseline | 4 | 8.8855 | 37.7 |
| medium | baseline | 8 | 8.9656 | 342.8 |
| medium | baseline | 16 | 9.9198 | 1008.5 |
| medium | clip | 4 | 8.8828 | 269.8 |
| medium | clip | 8 | 8.9840 | 525.8 |
| medium | clip | 16 | 9.8749 | 1053.5 |
| medium | decay | 4 | 8.9864 | 261.9 |

baseline 三格与 P0 `raw.json` 的 Pure online 均值逐位一致（8.8855 / 8.9656 / 9.9198），说明 16 线程下数值路径可确定性复现 P0。

## 2. 线程数诊断（为什么重跑仍用 16 线程）

事后微基准：`CharGRU`、batch=1×64、AdamW(lr=3e-3)、随机 token、5 步预热后测 50 步，单位 ms/step：

| scale (E,H) | 1 线程 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| medium (24,64) | 8.024 | 8.466 | 8.427 | 9.565 | 15.402 |
| large (32,128) | 11.555 | 9.543 | 9.926 | 11.865 | 65.600 |

小 GRU 在 16 线程下反而明显更慢。但线程数会改变浮点归约顺序，从而改变数值结果：用 2 线程单独重跑 medium baseline M=16 seed0 得 9.93935 bpc，而 P0 seed0 为 9.89715（+0.042），超过预注册复现门容差 0.005。

因此本轮**保持 16 线程**：P0 的 `raw.json` 记录 `threads=16`，且 16 线程下 baseline 已逐位复现 P0。换线程数会让复现门因数值路径而非科学原因失败。线程数已写入 `config.threads` 与 checkpoint 签名。

## 3. wall 时间异常

第一次运行的 wall 时间随 M 增长明显偏大：medium baseline M=16 为 1008.5 s / 3 seeds（约 336 s/seed），而微基准 16 线程约 15.4 ms/step × 194×16 步 ≈ 48 s/seed。原因未定位，可能与后台进程被系统/工具限速或其他负载有关；bpc 与 P0 一致说明数值未受影响。本实验的 wall 仅作诊断，不作为受控指标；判定只看 bpc、FLOPs 和预注册判据。

## 4. 重跑前的代码改动（不改变实验逻辑）

- 新增 `checkpoint.json`：每完成一个 `(scale, arm, M)` cell 后写入 `completed` 列表和 `results`。
- 续跑条件：checkpoint 的签名（数据 sha256、env 含线程数、config、源码 sha256）完全一致才复用；否则忽略并从头跑。
- 未改动：数据/划分、模型、arms、seeds、M、lr0=3e-3、评分顺序、FLOPs 口径、判据。
- 由于第一次运行没有逐种子 checkpoint，重跑从头开始；中断日志中的 cell 均值只作记录，不进入 `raw.json`。
- 重跑命令与 PROTOCOL §7 相同；新的 `run.log` 覆盖同名文件，中断日志已另存。

## 5. 重跑

- 启动时间：2026-12-19 11:10（后台 PID 27780，`run.log` 创建）。
- 结束时间：2026-12-19 11:54:31；`exit_code=0`；`wall_sec_total=2665.1 s`。
- `checkpoint.json` 完成 24/24 cell，签名与 `raw.json` 的 data/env/config/source 一致；`raw.json` 已写。
- 复现门 6/6 PASS；baseline 逐种子与 P0 完全一致（最大绝对差 0）。
