# DEV-03B5b-3 实验包

- REPORT.md：实验方法、结果、失败与研究决策。
- NEXT.md：下一阶段待验证问题。
- summary.json：聚合指标、验证参数和文件哈希。
- experiment.py.gz：独立复现实验源码，解压后运行。
- seed_metrics.csv.gz：逐测试种子的汇总指标，不是逐交互原始轨迹。

依赖：Python 3、NumPy、pandas。CPU即可，无GPU要求。

    gzip -dk experiment.py.gz
    python experiment.py --out outputs --test-start 400 --test-count 20

脚本生成bayes_results.csv、mlp_results.csv、local_change_results.csv和floor_sweep_results.csv。验证种子380–389；独立测试种子400–419。逐交互轨迹由固定种子和源码重新生成。
