"""DEV-01 补充实验：权重衰减能否保持学习能力。
和 devnet_01.py 放在同一目录；运行 python devnet_01_plasticity.py。
"""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from devnet_01 import Network

# 新种子，避免沿用第一轮实验的具体任务。
SEEDS = list(range(20, 40))
DECAYS = (0.0, 0.001, 0.005, 0.01)
POINTS = (0, 50, 100, 200, 400, 800)


def run():
    start = perf_counter()
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        mapping = rng.permutation([0, 0, 1, 1])
        cues = rng.integers(0, 4, size=2000)
        for decay in DECAYS:
            model = Network(seed, "recurrent")
            # 训练中不重置任何学习权重，只在每次更新后轻微衰减。
            for cue in cues[:1200]:
                model.step(int(cue), 2, int(mapping[cue]))
                model.action_w *= 1 - decay
            def record(phase, step, rule):
                rows.append(dict(seed=seed, decay=decay, phase=phase, step=step,
                                 **model.evaluate(rule, 2)))
            record("train", 1200, mapping)
            reversed_rule = 1 - mapping
            record("reversal", 0, reversed_rule)
            for i, cue in enumerate(cues[1200:], 1):
                model.step(int(cue), 2, int(reversed_rule[cue]))
                model.action_w *= 1 - decay
                if i in POINTS:
                    record("reversal", i, reversed_rule)
    summary = []
    for decay in DECAYS:
        for phase, points in (("train", (1200,)), ("reversal", POINTS)):
            for step in points:
                a = [r['expected_success'] for r in rows if (r['decay'], r['phase'], r['step']) == (decay, phase, step)]
                summary.append(dict(decay=decay, phase=phase, step=step,
                                    mean=float(np.mean(a)), std=float(np.std(a, ddof=1))))
    result = dict(config=dict(seeds=SEEDS, decays=DECAYS, train_steps=1200, reversal_steps=800),
                  elapsed_seconds=perf_counter()-start, rows=rows, summary=summary)
    out = Path(__file__).with_name('devnet_01_plasticity_results.json')
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    for decay in DECAYS:
        print(decay, [(r['phase'],r['step'],round(r['mean']*100,2)) for r in summary if r['decay']==decay])
    print('评估记录：', len(rows), '耗时：', round(result['elapsed_seconds'], 2))


if __name__ == '__main__':
    run()
