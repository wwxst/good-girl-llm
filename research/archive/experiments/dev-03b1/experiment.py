"""DEV-03B1：学新保旧与冻结记忆探针，依赖 DEV-01/02 与 NumPy。"""
import json, sys, platform
from pathlib import Path
from time import perf_counter
import numpy as np
from devnet_01 import Network
from devnet_02 import GrowingNetwork
MODES=['sparse/base','sparse/adapt','growth/base','growth/adapt','growth/strong','sparse/zero','growth/zero','leaky/adapt','explicit/adapt']
POINTS=[0,100,200,400,600]
def create(seed,mode):
    kind,policy=mode.split('/')
    n=GrowingNetwork(seed,'activity_rewire' if kind=='growth' else 'sparse_fixed') if kind in ('growth','sparse') else Network(seed,'leaky_only' if kind=='leaky' else 'explicit_memory')
    n.fast=n.slow=0.; n.steps=0
    return n
def step(n,mode,cue,correct):
    # 环境反馈驱动输出学习，调节器不接收任务切换标签。
    if isinstance(n,GrowingNetwork): n.learning=True
    reward=Network.step(n,int(cue),2,int(correct))
    if isinstance(n,GrowingNetwork): n.learning=False
    n.fast+=.04*(reward-n.fast); n.slow+=.002*(reward-n.slow)
    gate=float(np.clip((n.slow-n.fast-.15)/.6,0,1))
    decay={'base':.001,'adapt':.001+.009*gate,'strong':.004,'zero':0}[mode.split('/')[1]]
    w=n.memory_w if n.mode=='explicit_memory' else n.action_w
    w*=1-decay; n.steps+=1
    if isinstance(n,GrowingNetwork) and n.kind=='activity_rewire' and n.steps%100==0: n.rewire()
def evaluate(n,mapping,cues,delay=2,gain=None):
    ps=[]; gs=[]
    for c in cues:
        h=n.observe(c,delay)
        if gain is not None: h=h*gain/max(np.linalg.norm(h),1e-12)
        p=n.probabilities(h); ps.append(p[mapping[c]])
        gs.append(.5 if abs(p[0]-p[1])<1e-12 else float(p.argmax()==mapping[c]))
    return [float(np.mean(ps)),float(np.mean(gs))]
def memory(n,mapping,seed):
    # 冻结探针只用于评估；噪声加在读出状态，不是循环期间的干扰。
    rng=np.random.default_rng(seed+80000)
    clean=np.stack([n.observe(c,2) for c in range(4)])
    gain=float(np.mean(np.linalg.norm(clean,axis=1)))
    train=np.repeat(clean,16,axis=0)+rng.normal(0,.02,(64,clean.shape[1]))
    def norm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    x=norm(train); y=np.repeat(np.eye(4),16,axis=0)
    w=np.linalg.solve(x.T@x+.01*np.eye(x.shape[1]),x.T@y)
    out=[]
    for d in (2,10,20):
        h=np.stack([n.observe(c,d) for c in range(4)])
        noisy=np.repeat(h,32,axis=0)+rng.normal(0,.02,(128,h.shape[1]))
        out.append([d,*evaluate(n,mapping,range(4),d),*evaluate(n,mapping,range(4),d,gain),float(np.mean(np.linalg.norm(h,axis=1))),float(np.mean((norm(h)@w).argmax(1)==np.arange(4))),float(np.mean((norm(noisy)@w).argmax(1)==np.repeat(np.arange(4),32)))])
    return out
def run(seeds):
    start=perf_counter(); rows=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        mapping=np.r_[rng.permutation([0,1]),rng.permutation([0,1])]
        a=rng.integers(0,2,600); b=rng.integers(2,4,600); mixed=rng.permutation(np.r_[a,b])
        for mode in MODES:
            n=create(seed,mode)
            for c in a: step(n,mode,c,mapping[c])
            old=[evaluate(n,mapping,[0,1])]; new=[evaluate(n,mapping,[2,3])]
            for t,c in enumerate(b,1):
                step(n,mode,c,mapping[c])
                if t in POINTS[1:]:old.append(evaluate(n,mapping,[0,1]));new.append(evaluate(n,mapping,[2,3]))
            # 混合训练对照使用完全相同的样本，只改变顺序。
            m=create(seed,mode)
            for c in mixed:step(m,mode,c,mapping[c])
            rows.append(dict(seed=seed,model=mode,old=old,new=new,mixed=evaluate(m,mapping,range(4)),memory=memory(m,mapping,seed)))
    return dict(config=dict(seeds=seeds,modes=MODES,points=POINTS,python=platform.python_version(),numpy=np.__version__,memory_columns=['delay','p','greedy','norm_p','norm_greedy','state_norm','probe_clean','probe_noise'],readout_noise=.02),seconds=perf_counter()-start,rows=rows)
if __name__=='__main__':
    split=sys.argv[1]; assert split in ('val','test')
    result=run(list(range(100,105)) if split=='val' else list(range(120,140)))
    Path(__file__).with_name('results_'+split+'.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf-8')
    print(split,len(result['rows']),result['seconds'])
    for mode in MODES:
        r=[x for x in result['rows'] if x['model']==mode]
        mean=lambda f:round(100*np.mean([f(x) for x in r]),2)
        print(mode,'old',mean(lambda x:x['old'][0][0]),mean(lambda x:x['old'][-1][0]),'new',mean(lambda x:x['new'][-1][0]),'mixed',mean(lambda x:x['mixed'][0]),'mem10',*[mean(lambda x:x['memory'][1][k]) for k in (1,2,3,6,7)],'mem20',*[mean(lambda x:x['memory'][2][k]) for k in (6,7)])
