"""Solve both-endpoint robust programs at fixed grid margins. No observed data."""
from stats_io import *
from square import A,SCORE,LIB,vertices,marginal,worst,edge_weights,G
import cvxpy as cp
from fraction_cone import sq
from local_game import solve
import time


class Robust:
    def __init__(self,frac,f):
        self.alpha=frac
        self.f=f
        self.floor=frac*.0001
        self.rate=cp.Variable(4)
        self.b=cp.Variable(f.shape)
        self.p=cp.Parameter((2,4),nonneg=True)
        self.m=cp.Parameter(4,nonneg=True)
        k=f.shape[1]
        q=self.rate
        replicate=lambda z:cp.reshape(z,(4,1),order='F')@np.ones((1,k))
        uh,x=sq(self.b,replicate(1-q))
        v,y=sq(f-A.T@self.b,replicate(A.T@q))
        row=A.T@uh+v-f*f
        self.loss=cp.Variable()
        cs=[x,y,q>=self.floor,q<=1-self.floor,self.m@q==self.alpha,self.p@row<=self.loss]
        self.prob=cp.Problem(cp.Minimize(self.loss),cs)
        assert self.prob.is_dcp(dpp=True)

    def __call__(self,x,y):
        m=.5*marginal(x,y)
        self.p.value=np.stack(vertices(x,y))
        self.m.value=m
        sol=solve(self.prob,tol=3e-10)
        q=np.clip(self.rate.value,self.floor,1-self.floor)
        a=q*m
        if abs(a.sum()-self.alpha)>1e-7:raise ArithmeticError(('cost',x,y,a.sum()))
        b=self.b.value
        v=(self.f-A.T@b)/(A.T@q)[:,None]
        gx=b[[0,0,1,1]]+q[[0,0,1,1],None]*v
        gy=b[[2,3,2,3]]+q[[2,3,2,3],None]*v
        assert np.allclose((gx+gy)*.5,self.f)
        d=.5*(gx-gy)
        d=d-d.mean(0)
        actual,vertex=worst(d,a,self.f,x,y)
        if abs(sol-max(actual))>1e-4*max(1.,sol):raise ArithmeticError(('post',x,y,sol,actual))
        return d,a/a.sum(),sol,max(actual),vertex


def run(objective,percent,path=LIB):
    t0=time.monotonic()
    path.mkdir(exist_ok=True)
    shape=(99,99)
    f=SCORE[:,:1] if objective=='reg' else SCORE
    model=Robust(percent/100,f)
    out=dict(f=f,share=np.zeros((*shape,4)),d=np.zeros((*shape,*f.shape)),value=np.zeros(shape),
             post=np.zeros(shape),arg=np.zeros((*shape,f.shape[1])))
    for i in range(99):
        for j in range(99):
            res=model((i+1)/100,(j+1)/100)
            for key,v in zip(('d','share','value','post','arg'),res):out[key][i,j]=v
        if i%10==0:print(objective,percent,i,round(time.monotonic()-t0,2))
    assert np.allclose(out['share'].sum(-1),1.)
    print('max discrepancy',np.max(abs(out['value']-out['post'])),'seconds',round(time.monotonic()-t0,2))
    np.savez_compressed(path/f'{objective}_{percent}.npz',**out)


if __name__=='__main__':
    assert sys.argv[1] in ('reg','all')
    run(sys.argv[1],int(sys.argv[2]))
