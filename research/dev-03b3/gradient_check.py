"""DEV-03B3 RNN/GRU BPTT与熵梯度有限差分检查。"""
import numpy as np
from experiment import TrainableRNN, TrainableGRU, entropy_grad, softmax

def check(params,grads,loss,mask=None):
    rng=np.random.default_rng(44); errs=[]
    for pi,p in enumerate(params):
        for _ in range(10):
            idx=tuple(rng.integers(0,s) for s in p.shape)
            if mask is not None and pi==1 and not mask[idx]: continue
            old=p[idx]; eps=1e-6
            p[idx]=old+eps; plus=loss()
            p[idx]=old-eps; minus=loss()
            p[idx]=old
            num=(plus-minus)/(2*eps); ana=grads[pi][idx]
            errs.append(abs(num-ana)/max(1e-7,abs(num)+abs(ana)))
    return max(errs),float(np.mean(errs))

def check_rnn():
    m=TrainableRNN(12,lr=.003); cue=3; target=2
    p,h,hist=m.forward(cue); gl=np.zeros(4); gl[target]=1; gl-=p
    gwo=np.outer(gl,h); gbo=gl.copy(); dh=m.wo.T@gl
    gwi=np.zeros_like(m.wi); gwr=np.zeros_like(m.wr); gbi=np.zeros_like(m.bi)
    for x,prev,q in reversed(hist):
        da=dh*.35*(1-q*q); gwi+=np.outer(da,x); gwr+=np.outer(da,prev)*m.mask
        gbi+=da; dh=.65*dh+m.wr.T@da
    return check(m.params,[gwi,gwr,gwo,gbi,gbo],lambda:np.log(m.forward(cue)[0][target]),m.mask)

def check_gru():
    m=TrainableGRU(12,lr=.003); cue=3; target=2
    p,h,hist=m.forward(cue); gl=np.zeros(4); gl[target]=1; gl-=p
    grads=[np.zeros_like(x) for x in m.params]
    gWz,gUz,gbz,gWr,gUr,gbr,gWn,gUn,gbn,gWo,gbo=grads
    gWo[:]=np.outer(gl,h); gbo[:]=gl; dh=m.Wo.T@gl
    for x,hp,z,r,n in reversed(hist):
        dn=dh*(1-z); dz=dh*(hp-n); dhp=dh*z
        dan=dn*(1-n*n); gWn+=np.outer(dan,x); gUn+=np.outer(dan,r*hp); gbn+=dan
        drhp=m.Un.T@dan; dr=drhp*hp; dhp+=drhp*r
        dar=dr*r*(1-r); gWr+=np.outer(dar,x); gUr+=np.outer(dar,hp); gbr+=dar; dhp+=m.Ur.T@dar
        daz=dz*z*(1-z); gWz+=np.outer(daz,x); gUz+=np.outer(daz,hp); gbz+=daz; dhp+=m.Uz.T@daz
        dh=dhp
    return check(m.params,grads,lambda:np.log(m.forward(cue)[0][target]))

def check_entropy():
    z=np.array([.2,-.3,.7,.1]); p=softmax(z); g=entropy_grad(p)
    def h(x):
        q=softmax(x); return -np.sum(q*np.log(np.maximum(q,1e-12)))
    errs=[]
    for i in range(4):
        e=np.zeros(4); e[i]=1e-6
        num=(h(z+e)-h(z-e))/(2e-6); errs.append(abs(num-g[i]))
    return max(errs)

if __name__=="__main__":
    print("RNN max/mean relative error:",check_rnn())
    print("GRU max/mean relative error:",check_gru())
    print("Entropy max absolute error:",check_entropy())
