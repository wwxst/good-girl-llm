"""DEV-01：最小发育网络，使用 NumPy，普通 CPU 即可运行。
运行：python devnet_01.py（如缺 NumPy：python -m pip install numpy）
结果：在脚本同目录生成 devnet_01_results.json。
"""
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

# 实验配置：4 个感知通道、26 个内部单元、2 个行动通道。
SEEDS = list(range(20))
CHECKPOINTS = (0, 50, 100, 200, 400, 800, 1200)
REVERSAL_POINTS = (0, 50, 100, 200, 400, 800)
MODELS = ("recurrent", "leaky_only", "no_memory", "frozen", "explicit_memory", "random")


class Network:
    def __init__(self, seed, mode):
        self.mode = mode
        rng = np.random.default_rng(seed + 1000)
        # 内部连接随机初始化，不预存任务答案。
        self.input_w = rng.normal(0, 0.7, (26, 4))
        self.recurrent_w = rng.normal(0, 1 / np.sqrt(26), (26, 26))
        # 控制循环权重规模，避免本实验中状态过于不稳定。
        radius = max(abs(np.linalg.eigvals(self.recurrent_w)))
        self.recurrent_w *= 0.8 / radius
        self.action_w = rng.normal(0, 0.05, (2, 26))
        self.memory_w = np.zeros((2, 4))
        self.action_rng = np.random.default_rng(seed + 2000)
        self.baseline = 0.0

    def observe(self, cue, delay):
        # 每个回合从空的短期状态开始；长期权重不重置。
        # 世界先展示一个信号，再连续展示空白。
        state = np.zeros(26)
        explicit = np.zeros(4)
        for t in range(delay + 1):
            signal = np.zeros(4)
            if t == 0:
                signal[cue] = 1.0
            if self.mode == "explicit_memory":
                # 强对照：人为提供一个保留最近非空信号的记忆接口。
                if np.any(signal):
                    explicit = signal.copy()
                continue
            if self.mode == "no_memory":
                # 每一步都丢弃内部状态，不可能直接保留消失的信号。
                state = np.tanh(self.input_w @ signal)
            else:
                # 有泄漏的循环计算；leaky_only 只保留状态，不用循环连接。
                drive = self.input_w @ signal
                if self.mode != "leaky_only":
                    drive = drive + self.recurrent_w @ state
                state = 0.65 * state + 0.35 * np.tanh(drive)
        return explicit if self.mode == "explicit_memory" else state

    def probabilities(self, state):
        if self.mode == "random":
            return np.array([0.5, 0.5])
        w = self.memory_w if self.mode == "explicit_memory" else self.action_w
        logits = w @ state
        exp = np.exp(logits - np.max(logits))
        return exp / exp.sum()

    def step(self, cue, delay, correct_action):
        state = self.observe(cue, delay)
        prob = self.probabilities(state)
        action = int(self.action_rng.choice(2, p=prob))
        # 网络只收到行动是否成功的标量反馈，不接收正确动作标签。
        reward = 1.0 if action == correct_action else -1.0
        if self.mode not in ("random", "frozen"):
            # 局部输出连接更新：输入活动 × 输出选择偏差 × 全局反馈。
            # 这是带基线的策略梯度，不是新发明的神经学习规则。
            chosen = np.zeros(2)
            chosen[action] = 1.0
            delta = 0.4 * (reward - self.baseline) * np.outer(chosen - prob, state)
            if self.mode == "explicit_memory":
                self.memory_w += delta
            else:
                self.action_w += delta
            self.baseline += 0.05 * (reward - self.baseline)
        return reward

    def evaluate(self, mapping, delay):
        # 冻结学习，遍历四种信号。计算真实策略的成功概率，避免抽样噪声。
        # 另计算贪心决策正确率；概率并列时按随机打破平局计分。
        ps, greedy = [], []
        for cue in range(4):
            p = self.probabilities(self.observe(cue, delay))
            correct = mapping[cue]
            ps.append(float(p[correct]))
            greedy.append(0.5 if abs(p[0] - p[1]) < 1e-12 else float(np.argmax(p) == correct))
        return {"expected_success": float(np.mean(ps)), "greedy_accuracy": float(np.mean(greedy))}


def run():
    rows = []
    start = perf_counter()
    for seed in SEEDS:
        # 每个种子随机生成平衡的隐藏规则：四种信号中各两种对应两个动作。
        # 同一个种子的所有对照共享规则和信号序列。
        rng = np.random.default_rng(seed)
        mapping = rng.permutation([0, 0, 1, 1])
        cues = rng.integers(0, 4, size=1200 + 800)
        for mode in MODELS:
            model = Network(seed, mode)
            def record(phase, step, mapping, delay):
                rows.append(dict(seed=seed, model=mode, phase=phase, step=step, delay=delay,
                                 **model.evaluate(mapping, delay)))
            record("train", 0, mapping, 2)
            for step, cue in enumerate(cues[:1200], 1):
                model.step(int(cue), 2, int(mapping[cue]))
                if step in CHECKPOINTS:
                    record("train", step, mapping, 2)
            # 训练只见过两步空白；测试更长间隔，不更新任何权重。
            for delay in (0, 2, 5, 10):
                record("transfer", 1200, mapping, delay)
            # 环境突然反转正确动作；仍只提供成败反馈，不告知规则变化。
            reverse_mapping = 1 - mapping
            record("reversal", 0, reverse_mapping, 2)
            for step, cue in enumerate(cues[1200:], 1):
                model.step(int(cue), 2, int(reverse_mapping[cue]))
                if step in REVERSAL_POINTS:
                    record("reversal", step, reverse_mapping, 2)
    elapsed = perf_counter() - start
    summary = []
    for mode in MODELS:
        for phase, points, delays in (("train", CHECKPOINTS, (2,)), ("transfer", (1200,), (0, 2, 5, 10)), ("reversal", REVERSAL_POINTS, (2,))):
            for step in points:
                for delay in delays:
                    a = [r for r in rows if (r['model'], r['phase'], r['step'], r['delay']) == (mode, phase, step, delay)]
                    p = np.array([r['expected_success'] for r in a])
                    summary.append(dict(model=mode, phase=phase, step=step, delay=delay,
                                        mean=float(p.mean()), std=float(p.std(ddof=1)),
                                        greedy=float(np.mean([r['greedy_accuracy'] for r in a]))))
    result = dict(config=dict(seeds=SEEDS, modes=MODELS, train_steps=1200, reversal_steps=800,
                              train_delay=2, learning_rate=0.4, hidden=26, sensors=4, actions=2,
                              python=platform.python_version(), numpy=np.__version__),
                  elapsed_seconds=elapsed, summary=summary, rows=rows)
    out = Path(__file__).with_name('devnet_01_results.json')
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    for mode in MODELS:
        a = [r for r in summary if r['model'] == mode]
        def val(phase, step, delay):
            return next(r['mean'] for r in a if (r['phase'], r['step'], r['delay']) == (phase, step, delay))
        print(f'{mode:16s} 初始={val("train",0,2):.2%} 训练后={val("train",1200,2):.2%} '
              f'迁移5步={val("transfer",1200,5):.2%} 迁移10步={val("transfer",1200,10):.2%} '
              f'反转后={val("reversal",800,2):.2%}')
    print(f'共 {len(rows)} 条评估记录，耗时 {elapsed:.2f} 秒。结果：{out.name}')


if __name__ == '__main__':
    run()
