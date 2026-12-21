"""Synthetic checks only. Do not load the private records."""
from querylearn import test,Learner,cases,NS
from scipy.linalg import cholesky
import torch,numpy as np
torch.set_num_threads(2)
test()
def small():
    rng=np.random.default_rng(353)
    s,w,h,n=46,4,21,31
    groups=np.array([[[0,1,2,3],[0,1,2,3]],[[0,1,-1,1],[0,0,-1,0]],[[0,-1,-1,-1],[0,-1,-1,-1]],[[-1]*4]*2]*12)[:s]
    i,j=np.nonzero(groups[:,0,:]>=0)
    H=rng.normal(size=(len(i),h));W=rng.normal(size=(2,h))
    R=rng.normal(size=(s,n));R[:n]=cholesky(R[:n]@R[:n].T+.1*np.eye(n),lower=True)
    b=NS(H=H,w=W,I=i,J=j,idx=np.arange(len(i)),width=w,groups=groups,R=R,mu=H.mean(0),sig=4.5,
        L=H@(W[1]-W[0]),lmean=.5,lstd=2.,rule=rng.normal(size=(len(i),8)),scale=3.,gate=rng.normal(size=(s,5)))
    f=Learner(b,'cpu')
    y=rng.integers(0,2,n);y[3::4]=0
    for k in ('B','P','square','order','ind','indP','W','M','R'):
        opt=cases()[k]
        picked,score=f.propose({},0,n,opt['mode'])
        v,trace=f.train(picked,y,**opt,steps=12)
        a=f.export(v,n)
        out,z=f.propose(v,n,s,opt['mode'])
        assert np.isfinite(z).all()and np.all((out==-1)==(groups[n:,0].max(1)<0))
        if 'm'in a:assert np.allclose(R@a['m'],(R@R[:n].T)@a['charges'])
    print('optimization and export ok')
small()
