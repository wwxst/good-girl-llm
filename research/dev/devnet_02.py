"""DEV-02：内部学习与结构重组；与 devnet_01.py 同目录运行，需要 NumPy。"""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from devnet_01 import Network

SEEDS = list(range(40, 60))
MODES = ('dense_fixed', 'sparse_fixed', 'plastic', 'random_rewire', 'activity_rewire')
N = 26

class GrowingNetwork(Network):
    def __init__(self, seed, mode):
        super().__init__(seed, 'recurrent')
        self.kind = mode
        self.seed = seed
        rng = np.random.default_rng(seed + 3000)
        # 各稀疏组共享初始连接，每节点4条入边，不允许自连接。
        self.mask = np.zeros((N,N), dtype=bool)
        for j in range(N):
            self.mask[j, rng.choice(np.delete(np.arange(N), j), 4, replace=False)] = True
        if mode == 'dense_fixed':
            self.mask[:] = True
        self.recurrent_w *= self.mask
        self.recurrent_w *= 0.8 / max(abs(np.linalg.eigvals(self.recurrent_w)))
        self.cap()
        self.initial_mask = self.mask.copy()
        self.initial_w = self.recurrent_w.copy()
        self.trace = np.zeros((N,N))
        self.steps = self.replacements = 0
        self.learning = False
        self.struct_rng = rng

    def cap(self):
        # 每个接收节点的绝对权重和限制为2，防止权重失控。
        w = self.recurrent_w
        w *= np.minimum(1, 2 / np.maximum(np.abs(w).sum(axis=1, keepdims=True), 1e-12))

    def observe(self, cue, delay):
        state = np.zeros(N)
        for t in range(delay+1):
            prev = state
            drive = self.recurrent_w @ prev
            if t == 0:
                drive += self.input_w[:,cue]
            state = 0.65*prev + 0.35*np.tanh(drive)
            if self.learning and not self.kind.endswith('fixed'):
                # 局部相关学习：发送活动与接收活动；Oja式抑制项限制增长。
                corr = np.outer(state,prev)
                self.recurrent_w += 0.02*(corr-state[:,None]**2*self.recurrent_w)*self.mask
                self.cap()
                if self.kind == 'activity_rewire':
                    # 潜在连接的相关活动，不读取任务标签。
                    self.trace *= 0.98
                    self.trace += 0.02*corr
        return state

    def rewire(self):
        # 每100回合替换4条弱连接，总预算始终为104条。
        nodes = np.random.default_rng(self.seed*10000+self.steps).choice(N,4,replace=False)
        for j in nodes:
            old = np.flatnonzero(self.mask[j])
            old = old[np.argmin(np.abs(self.recurrent_w[j,old]))]
            options = np.flatnonzero(~self.mask[j] & (np.arange(N)!=j))
            if self.kind == 'activity_rewire':
                new = options[np.argmax(np.abs(self.trace[j,options]))]
                sign = 1 if self.trace[j,new]>=0 else -1
            else:
                new = self.struct_rng.choice(options)
                sign = self.struct_rng.choice([-1,1])
            self.mask[j,old] = False
            self.recurrent_w[j,old] = 0
            self.mask[j,new] = True
            self.recurrent_w[j,new] = 0.1*sign
            self.replacements += 1
        self.cap()

    def step(self,cue,delay,correct_action):
        # 沿用DEV-01的反馈更新及0.1%输出权重衰减。
        self.learning = True
        reward = super().step(cue,delay,correct_action)
        self.learning = False
        self.action_w *= 0.999
        self.steps += 1
        if self.kind.endswith('rewire') and self.steps%100==0:
            self.rewire()
        return reward

    def stats(self):
        return dict(edges=int(self.mask.sum()), replaced=self.replacements,
                    new_edges=int((self.mask & ~self.initial_mask).sum()),
                    weight_change=float(np.linalg.norm(self.recurrent_w-self.initial_w)))

def run():
    start=perf_counter()
    rows,structures=[],[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        mapping=rng.permutation([0,0,1,1])
        cues=rng.integers(0,4,2000)
        for mode in MODES:
            net=GrowingNetwork(seed,mode)
            def record(phase,step,rule,delay):
                rows.append(dict(seed=seed,model=mode,phase=phase,step=step,delay=delay,**net.evaluate(rule,delay)))
            record('train',0,mapping,2)
            for t,cue in enumerate(cues[:1200],1):
                net.step(int(cue),2,int(mapping[cue]))
                if t in (100,200,400,800,1200): record('train',t,mapping,2)
            for delay in (0,2,5,10): record('transfer',1200,mapping,delay)
            structures.append(dict(seed=seed,model=mode,phase='train',**net.stats()))
            reverse=1-mapping
            record('reverse',0,reverse,2)
            for t,cue in enumerate(cues[1200:],1):
                net.step(int(cue),2,int(reverse[cue]))
                if t in (100,200,400,800): record('reverse',t,reverse,2)
            structures.append(dict(seed=seed,model=mode,phase='reverse',**net.stats()))
            # 验证连接预算、数值稳定及评估冻结。
            assert net.mask.sum()==(676 if mode=='dense_fixed' else 104)
            assert np.isfinite(net.recurrent_w).all() and np.isfinite(net.action_w).all()
            before=net.recurrent_w.copy()
            net.evaluate(reverse,10)
            assert np.array_equal(before,net.recurrent_w)
            if mode.endswith('fixed'): assert np.array_equal(net.initial_w,net.recurrent_w)
    summary=[]
    for mode in MODES:
        for phase,step,delay in [('train',1200,2),('transfer',1200,5),('transfer',1200,10),('reverse',800,2)]:
            a=np.array([r['expected_success'] for r in rows if (r['model'],r['phase'],r['step'],r['delay'])==(mode,phase,step,delay)])
            summary.append(dict(model=mode,phase=phase,step=step,delay=delay,mean=float(a.mean()),std=float(a.std(ddof=1))))
    result=dict(config=dict(seeds=SEEDS,modes=MODES,train=1200,reverse=800,internal_rate=0.02,output_decay=0.001,rewire_every=100,rewire_count=4),seconds=perf_counter()-start,rows=rows,structures=structures,summary=summary)
    Path(__file__).with_name('devnet_02_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    for mode in MODES:
        print(mode,[round(r['mean']*100,2) for r in summary if r['model']==mode])
        a=[r for r in structures if r['model']==mode and r['phase']=='reverse']
        print('结构', {k:float(np.mean([r[k] for r in a])) for k in ('edges','replaced','new_edges','weight_change')})
    print(len(rows),len(structures),result['seconds'])

if __name__=='__main__': run()
