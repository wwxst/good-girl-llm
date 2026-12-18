"""DEV-03A：先诊断，再检验仅根据奖励变化调节输出可塑性。
仓库中放在 research/dev-03/；需要 ../dev/ 的 DEV-01/02 和 NumPy。
"""
import copy, json, sys, platform, os
from pathlib import Path
from time import perf_counter
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'dev'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from devnet_02 import GrowingNetwork
from devnet_01 import Network

# 预先确定参数与种子，不根据最终测试结果调参。
VALID = list(range(60, 70))
TEST = list(range(80, 100))
POINTS = (0, 100, 200, 400, 800)
MODES = ('growth', 'adaptive', 'fixed_decay', 'sparse', 'leaky', 'explicit')

class Adaptive(GrowingNetwork):
    def __init__(self, seed, mode):
        super().__init__(seed, 'sparse_fixed' if mode == 'sparse' else 'activity_rewire')
        self.variant = mode
        self.fast = self.slow = 0.0
        self.extra = 0.0
        self.freeze_internal = self.freeze_rewire = False

    def step(self, cue, delay, correct, noise=False):
        # 环境仅返回奖励；噪声由环境翻转奖励，不给网络变点标签。
        self.learning = not self.freeze_internal
        state = self.observe(cue, delay)
        self.learning = False
        p = self.probabilities(state)
        action = int(self.action_rng.choice(2, p=p))
        reward = (1.0 if action == correct else -1.0) * (-1 if noise else 1)
        chosen = np.eye(2)[action]
        self.action_w += 0.4 * (reward-self.baseline) * np.outer(chosen-p, state)
        self.baseline += 0.05*(reward-self.baseline)
        # 快慢奖励均值之差：近期回报明显下降才加快权重衰减。
        self.fast += 0.05*(reward-self.fast)
        self.slow += 0.005*(reward-self.slow)
        gate = np.clip((self.slow-self.fast-0.15)/0.75,0,1)
        decay = 0.001
        if self.variant == 'adaptive': decay += 0.009*gate
        if self.variant == 'fixed_decay': decay = 0.004
        self.extra += decay-0.001
        self.action_w *= 1-decay
        self.steps += 1
        if self.kind.endswith('rewire') and not self.freeze_rewire and self.steps%100 == 0:
            self.rewire()
        return reward

class Simple(Network):
    # 强简单对照：只保留泄漏状态或显式输入记忆，使用同一反馈更新。
    def step(self,cue,delay,correct,noise=False):
        reward=super().step(cue,delay,1-correct if noise else correct)
        self.action_w *= 0.999
        self.memory_w *= 0.999
        return reward

def make(seed, mode):
    if mode in ('leaky','explicit'):
        return Simple(seed,'leaky_only' if mode=='leaky' else 'explicit_memory')
    return Adaptive(seed,mode)

def states(net,delay):
    return np.array([net.observe(i,delay) for i in range(4)])

def ev(net,mapping,delay=2):
    a=net.evaluate(mapping,delay)
    return [round(a['expected_success'],6),round(a['greedy_accuracy'],6)]

def branch(net,mapping,cues,noise):
    # 测试用映射只在环境和冻结评估中使用。
    curve=[ev(net,mapping)[0]]
    for t,cue in enumerate(cues,1):
        net.step(int(cue),2,int(mapping[cue]),bool(noise[t-1]))
        if t in POINTS[1:]: curve.append(ev(net,mapping)[0])
    return curve,ev(net,mapping,10)

def run():
    start=perf_counter(); diag=[]; rows=[]
    for seed in range(40,60) if os.getenv("PART","all") in ("all","diag") else []:
        r=np.random.default_rng(seed); mapping=r.permutation([0,0,1,1]); cues=r.integers(0,4,2000)
        net=Adaptive(seed,'growth')
        for cue in cues[:1200]: net.step(int(cue),2,int(mapping[cue]))
        ref=states(net,2)
        for name,fi,fr in [('continue',False,False),('freeze_internal',True,False),('freeze_rewire',False,True),('freeze_both',True,True)]:
            n=copy.deepcopy(net); n.freeze_internal=fi; n.freeze_rewire=fr
            curve,delay=branch(n,1-mapping,cues[1200:],np.zeros(800,bool))
            drift=float(np.linalg.norm(states(n,2)-ref)/np.linalg.norm(ref))
            diag.append([seed,name,curve,delay,round(drift,6)])
    for seed in (VALID+TEST if os.getenv("PART","all")=="all" else VALID if os.getenv("PART")=="valid" else TEST if os.getenv("PART")=="test" else []):
        r=np.random.default_rng(seed); mapping=r.permutation([0,0,1,1]); cues=r.integers(0,4,2800)
        noise_rng=np.random.default_rng(seed+9000); noisy=noise_rng.random(800)<0.1
        for mode in MODES:
            net=make(seed,mode)
            for cue in cues[:1200]: net.step(int(cue),2,int(mapping[cue]))
            pre=ev(net,mapping); delay=ev(net,mapping,10)
            # 归一化输出只用于评估，区分置信度与表示信息；不反馈给网络。
            st=states(net,10); norm=round(float(np.linalg.norm(st,axis=1).mean()),6)
            stable=copy.deepcopy(net); sc,sd=branch(stable,mapping,cues[1200:2000],noisy)
            rev=copy.deepcopy(net); rc,rd=branch(rev,1-mapping,cues[1200:2000],np.zeros(800,bool))
            back,bd=branch(rev,mapping,cues[2000:],np.zeros(800,bool))
            extra=round(getattr(rev,'extra',0.0),6)
            if isinstance(net,Adaptive):
                assert net.mask.sum()==104 and np.isfinite(net.recurrent_w).all()
            rows.append([seed,mode,pre,delay,norm,sc,sd,rc,rd,back,bd,extra])
    data=dict(config=dict(validation=VALID,test=TEST,points=POINTS,modes=MODES,diagnostic_seeds=list(range(40,60)),train=1200,noise=.1,python=platform.python_version(),numpy=np.__version__),seconds=perf_counter()-start,diagnostic_columns=['seed','model','reverse_curve','delay10','relative_state_drift'],diagnostic=diag,columns=['seed','model','pre','delay10','state_norm10','noisy_stable_curve','noisy_stable_delay10','reverse_curve','reverse_delay10','return_curve','return_delay10','extra_decay_sum'],rows=rows)
    Path(__file__).with_name('results_'+os.getenv('PART','all')+'.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    for split, seeds in [('validation',VALID),('test',TEST)]:
        print(split)
        for mode in MODES:
            a=[x for x in rows if x[0] in seeds and x[1]==mode]
            if not a: continue
            auc=np.mean([np.trapezoid(x[7],POINTS)/800 for x in a])
            print(mode,np.round([np.mean([x[2][0] for x in a]),np.mean([x[3][0] for x in a]),np.mean([x[3][1] for x in a]),np.mean([x[5][-1] for x in a]),np.mean([x[7][-1] for x in a]),auc,np.mean([x[9][-1] for x in a])],4))
    for name in ('continue','freeze_internal','freeze_rewire','freeze_both'):
        a=[x for x in diag if x[1]==name]
        if not a: continue
        print(name,np.round([np.mean([x[2][-1] for x in a]),np.mean([np.trapezoid(x[2],POINTS)/800 for x in a]),np.mean([x[4] for x in a])],4))
    print('seconds',data['seconds'])

if __name__=='__main__':run()
