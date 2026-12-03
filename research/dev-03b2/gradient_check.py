import sys
import numpy as np
sys.path.insert(0, ".")
from experiment import TrainableGRU, TrainableRNN

# 有限差分检查：抽样比较 log p(target) 的解析梯度和数值梯度。
def gru_analytic(model, cue, target):
    p, h, history = model.forward(cue)
    grad_logits = np.zeros(2); grad_logits[target] = 1; grad_logits -= p
    grads = [np.zeros_like(x) for x in model.params]
    gWz,gUz,gbz,gWr,gUr,gbr,gWn,gUn,gbn,gWo,gbo = grads
    gWo[:] = np.outer(grad_logits, h); gbo[:] = grad_logits
    dh = model.Wo.T @ grad_logits
    for x,hp,z,r,n in reversed(history):
        dn = dh*(1-z); dz = dh*(hp-n); dhp = dh*z
        dan = dn*(1-n*n); gWn += np.outer(dan,x); gUn += np.outer(dan,r*hp); gbn += dan
        drhp = model.Un.T @ dan; dr = drhp*hp; dhp += drhp*r
        dar = dr*r*(1-r); gWr += np.outer(dar,x); gUr += np.outer(dar,hp); gbr += dar; dhp += model.Ur.T@dar
        daz = dz*z*(1-z); gWz += np.outer(daz,x); gUz += np.outer(daz,hp); gbz += daz; dhp += model.Uz.T@daz
        dh = dhp
    return grads

def loss(model, cue, target):
    return np.log(max(model.forward(cue)[0][target], 1e-30))

def check(model, grads, cue, target, skip_mask=False):
    rng=np.random.default_rng(44); errors=[]
    for pi,param in enumerate(model.params):
        for _ in range(5):
            idx=tuple(rng.integers(0,n) for n in param.shape)
            if skip_mask and pi==1 and not model.mask[idx]: continue
            old=param[idx]; eps=1e-6
            param[idx]=old+eps; plus=loss(model,cue,target)
            param[idx]=old-eps; minus=loss(model,cue,target)
            param[idx]=old
            numeric=(plus-minus)/(2*eps); analytic=grads[pi][idx]
            errors.append(abs(numeric-analytic)/max(1e-7,abs(numeric)+abs(analytic)))
    return max(errors),float(np.mean(errors))

gru=TrainableGRU(12,direct=True)
print("GRU",check(gru,gru_analytic(gru,3,1),3,1))
rnn=TrainableRNN(12,direct=True)
p,h,hist=rnn.forward(3); gl=np.array([0.,1.])-p
gWo=np.outer(gl,h);gbo=gl.copy();dh=rnn.action_w.T@gl
gWi=np.zeros_like(rnn.input_w);gWr=np.zeros_like(rnn.recurrent_w);gbi=np.zeros(26)
for x,prev,q in reversed(hist):
    da=dh*.35*(1-q*q);gWi+=np.outer(da,x);gWr+=np.outer(da,prev)*rnn.mask;gbi+=da;dh=.65*dh+rnn.recurrent_w.T@da
print("RNN",check(rnn,[gWi,gWr,gWo,gbi,gbo],3,1,skip_mask=True))
