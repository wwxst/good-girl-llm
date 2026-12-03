# DEV-03B2 文件说明

- REPORT.md：完整研究设计、15组对照、20个独立测试种子结果、统计与局限。
- NEXT.md：下一阶段DEV-03B3，扩大到4个行动，移除二动作伪标签捷径。
- experiment.py.gz：NumPy-only主实验源码压缩包；解压后得到 experiment.py。
- run_batch.py：按种子分批运行，避免长任务一次执行。
- gradient_check.py：手写RNN/GRU BPTT的有限差分检查。
- seed_metrics_compact.csv：1125条逐种子×噪声×模型记录。概率和AUC为0–1小数；贪心准确率为0、0.5、1。

复现：
```bash
python -m pip install numpy==2.3.5
# 解压 experiment.py.gz 后：
python run_batch.py batch 140 141
```

本次完整逐检查点 results_all.json 和展开版CSV保留在研究归档包中；远端提交的是逐种子核心CSV，不把它冒充完整逐步轨迹。
