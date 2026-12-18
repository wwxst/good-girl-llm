# DEV-03B5b-4B 实验包

- experiment.py：主实验代码（Python 3、NumPy、PyTorch）。
- experiment_noiseless.py：无噪声 sanity check 入口，复用主实验实现。
- REPORT.md：假设、方法、结果、统计、局限和下一步。
- seed_metrics.csv.gz：20 个独立测试种子的逐种子阶段末指标及稳定控制。
- validation_metrics.csv.gz：10 个验证种子的逐种子指标。
- noiseless_metrics.csv.gz：5 个无噪声检查种子的逐种子指标。
- return_recovery.csv：每个测试种子、每种方法的旧任务恢复交互数。
- config.json、validation_config.json、noiseless_config.json：实验参数。

复现命令：

    python experiment.py --split validation --outdir results/validation
    python experiment.py --split test --outdir results/test
    python experiment_noiseless.py

也可用主脚本执行无噪声检查：

    python experiment.py --split test --noise 0 --seed-start 3000 --seed-count 5 --outdir results/noiseless

脚本运行时会生成 phase_trajectory.csv、phase_trajectory.csv.gz 和 interaction_log.csv.gz。逐交互日志包含离线评估用的真实目标行动字段；该字段不传入模型。本轮完整逐交互日志另附在对话文件中，仓库保留逐种子阶段结果并可用源码重新生成完整日志。

模型每次只收到当前状态、自己选择的行动和 0/1 成败反馈。阶段名、真实正确行动和噪声翻转标记仅用于模拟器/离线评估，不输入模型。
