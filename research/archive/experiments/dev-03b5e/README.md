# DEV-03B5b-4 实验包

- `REPORT.md`：实验假设、设置、独立测试结果、负结果和研究边界。
- `NEXT.md`：第二批待实施计划，重点是无标签 A→B→A 返回与主动观察。
- `summary.json`：协议、聚合指标、配对 bootstrap 区间和文件哈希。
- `experiment.py.gz`：可复现实验源码，解压后运行。
- `seed_metrics.csv.gz`：逐种子局部拆分、稳定环境和无噪声检查点。
- `transfer_seed_metrics.csv.gz`：独立测试逐种子跨任务迁移检查点；验证集聚合结果见 `summary.json`。
- `SHA256SUMS.txt`：二进制数据文件校验值。

依赖：Python 3、NumPy、pandas。普通 CPU 即可，无 GPU 要求。

```bash
gzip -dk experiment.py.gz
python experiment.py --mode smoke --out smoke
python experiment.py --mode full --out outputs
```

`full` 会重跑验证集、独立测试、稳定环境控制、无噪声 sanity check 及跨任务关系家族实验。主要独立测试种子为 450–469；稳定控制为 540–559。

注意：候选关系结构是人工枚举的集合划分家族，局部冲突门控阈值也由研究者设计。本实验不证明开放式规则发明或 AGI。
