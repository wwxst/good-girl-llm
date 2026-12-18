"""DEV-03A：反馈调节与反转诊断；依赖同目录 DEV-01/02 和 NumPy。"""
import copy, json, platform, sys
from pathlib import Path
from time import perf_counter
import numpy as np
from devnet_02 import GrowingNetwork
from devnet_01 import Network

# 提前固定验证/测试种子和机制；验证不用于选参数。
SEEDS = list(range(60, 70)) + list(range(80, 100))
MODES = ('sparse_fixed', 'activity', 'freeze_rewire', 'freeze_all', 'adaptive_out', 'adaptive_joint')
POINTS = (0, 100, 200, 400, 800)

class Adaptive(GrowingNetwork):
    def __init__(self, seed, mode):
        super().__init__(seed, 'sparse_fixed' if mode == 'sparse_fixed' else 'activity_rewire')
        self.variant = mode
        self.fast = self.slow = 0.0
        self.gate = 0.0
        self.freeze_internal = self.freeze_structure = False
        self.gate_sum = 0.0

    def step(self, cue, delay, correct_action):
        # 诊断冻结由实验者设置，不能作为自主方案。
        kind = self.kind
        if self.freeze_internal:
            self.kind = 'sparse_fixed'
        self.learning = True
        # 仅调用原始反馈策略梯度，不执行旧版额外衰减/重组。
        reward = Network.step(self, cue, delay, correct_action)
        self.learning = False
        self.kind = kind
        # 快慢奖励平均值：只依赖实际获得的标量反馈。
        self.fast += .04 * (reward - self.fast)
        self.slow += .002 * (reward - self.slow)
        self.gate = float(np.clip((self.slow - self.fast - .15) / .6, 0, 1))
        adaptive = self.variant in ('adaptive_out', 'adaptive_joint')
        decay = .001 + (.009 * self.gate if adaptive else 0)
        self.action_w *= 1 - decay
        self.gate_sum += self.gate
        self.steps += 1
        # 联合方案：反馈稳定且表现良好时暂停重组；内部权重仍按原规则更新。
        if self.kind == 'activity_rewire' and not self.freeze_structure and self.steps % 100 == 0:
            if self.variant != 'adaptive_joint' or self.fast < .6 or self.gate > .2:
                self.rewire()
        return reward


def metrics(net, mapping):
    p = net.evaluate(mapping, 2)
    d = net.evaluate(mapping, 10)
    return [p['expected_success'], p['greedy_accuracy'], d['expected_success'], d['greedy_accuracy']]


def run(seeds):
    start = perf_counter()
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        mapping = rng.permutation([0, 0, 1, 1])
        cues = rng.integers(0, 4, 2800)
        for mode in MODES:
            net = Adaptive(seed, mode)
            for c in cues[:1200]:
                net.step(int(c), 2, int(mapping[c]))
            train = metrics(net, mapping)
            # 记录反转前内部表示；后面比较相对漂移。
            before = np.stack([net.observe(c, 2) for c in range(4)])
            for phase in ('stable', 'reverse'):
                n = copy.deepcopy(net)
                rule = mapping if phase == 'stable' else 1 - mapping
                # 仅反转后冻结：有变点先验的诊断消融。
                if phase == 'reverse':
                    n.freeze_structure = mode in ('freeze_rewire', 'freeze_all')
                    n.freeze_internal = mode == 'freeze_all'
                curve = [metrics(n, rule)]
                for t, c in enumerate(cues[1200:2000], 1):
                    n.step(int(c), 2, int(rule[c]))
                    if t in POINTS[1:]:
                        curve.append(metrics(n, rule))
                after = np.stack([n.observe(c, 2) for c in range(4)])
                drift = float(np.linalg.norm(after-before) / max(np.linalg.norm(before), 1e-12))
                auc = float(np.trapezoid([m[0] for m in curve], POINTS)/800)
                ret = None
                if phase == 'reverse':
                    # A→B→A：相反规则没有上下文，返回表现不是同时保留两任务的证明。
                    n.freeze_structure = n.freeze_internal = False
                    ret = [metrics(n, mapping)[0]]
                    for t,c in enumerate(cues[2000:],1):
                        n.step(int(c),2,int(mapping[c]))
                        if t in POINTS[1:]: ret.append(metrics(n,mapping)[0])
                assert n.mask.sum() == 104 and np.isfinite(n.recurrent_w).all() and np.isfinite(n.action_w).all()
                rows.append(dict(seed=seed, model=mode, phase=phase, train=train, curve=curve, auc=auc, drift=drift, return_curve=ret))
    return dict(config=dict(seeds=seeds, modes=MODES, checkpoints=POINTS, python=platform.python_version(), numpy=np.__version__, metric_order=['p2','greedy2','p10','greedy10'], train=1200, phase=800, return_steps=800), seconds=perf_counter()-start, rows=rows)


if __name__ == '__main__':
    # 验证与最终测试分开执行，结果文件不覆盖。
    split = sys.argv[1] if len(sys.argv)>1 else 'test'
    assert split in ('val','test')
    result = run(SEEDS[:10] if split=='val' else SEEDS[10:])
    Path(__file__).with_name('devnet_03a_'+split+'.json').write_text(json.dumps(result, ensure_ascii=False, separators=(',',':')),encoding='utf-8')
    for m in MODES:
        r=[x for x in result['rows'] if x['model']==m and x['phase']=='reverse']; s=[x for x in result['rows'] if x['model']==m and x['phase']=='stable']
        print(m, np.round(100*np.mean([x['train'] for x in r],axis=0),2), 'reverse',round(100*np.mean([x['curve'][-1][0] for x in r]),2), 'auc',round(100*np.mean([x['auc'] for x in r]),2), 'stable',round(100*np.mean([x['curve'][-1][0] for x in s]),2), 'return',round(100*np.mean([x['return_curve'][-1] for x in r]),2),'drift',round(np.mean([x['drift'] for x in r]),3))
    print('rows',len(result['rows']),'seconds',result['seconds'])
