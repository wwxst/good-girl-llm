# DEV-03B3 文件说明

- REPORT.md：四行动实验协议、九组模型、最终测试、配对统计和局限。
- NEXT.md：DEV-03B4，测试未见属性组合上的泛化。
- experiment.py.gz：NumPy主实验源码压缩包，解压后得到experiment.py。
- gradient_check.py：RNN/GRU BPTT与熵梯度有限差分检查。
- validate_one.py / validate_lr.py：按模型和学习率执行验证。
- test_batch.py：按种子分批运行最终测试。
- seed_metrics_compact.csv.xz：540条最终测试逐种子×噪声×模型核心指标。
- 完整逐检查点测试/验证JSON保留在本次研究归档ZIP中；GitHub核心CSV不是完整轨迹。

环境：Python 3.13.5、NumPy，CPU即可。

```bash
python -m pip install numpy
gzip -d experiment.py.gz
python gradient_check.py
python validate_one.py reservoir_global
python validate_lr.py gru_bptt 0.0015
python test_batch.py 200 204 reservoir
```

验证种子180–184；最终测试种子200–219。最终学习率仅由验证集选择。
