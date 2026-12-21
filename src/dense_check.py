"""Independent recursion and allocation checks of notes 71.

No real models or observed checkpoint outcomes. Each recursion enumerates
all partial bit assignments. The objective is scaled by the per-call price.
"""
import math
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize_scalar
import dense
import stats_io as io


def witness(k,e,gamma,adaptive):
    a,z,u,V=dense.saddle(k,e,gamma,adaptive)
    x=min(1-u,e)
    old0=(x-e*(1-u))/(1-e)
    count=k if adaptive else 1
    d=count+1
    binary=np.arange(2**d)
    bits=(binary[:,None]>>np.arange(d))&1
    y=bits[:,0]
    cond=np.where(y,1-u,old0)
    prob=np.where(y,e,1-e)*np.where(bits[:,1:],cond[:,None],1-cond[:,None]).prod(axis=1)
    assert prob.min()>0 and abs(prob.sum()-1)<1e-12
    t=(1-bits[:,1:])*y[:,None]
    w=(u/a)*(y-e)[:,None]+(t-u*y[:,None])/z
    price=count*e*(1-e)*(u/a)**2
    def node(mask,ans):
        j=(binary&mask)==ans
        c=prob[j].sum()
        return float(np.sum((prob[j]@w[j])**2) / (c*price)),c
    if adaptive:
        @lru_cache(maxsize=None)
        def opt(mask,ans):
            energy,p=node(mask,ans)
            result=[energy]
            for j in range(d):
                b=1<<j
                if mask&b:continue
                result.append(opt(mask+b,ans)+opt(mask+b,ans+b)-p)
            return max(result)
        best=opt(0,0)
        starts=[opt(1<<j,0)+opt(1<<j,1<<j)-1 for j in range(d)]
        nodes=opt.cache_info().currsize
        assert nodes==3**d
        start_y,start_x=starts[0],max(starts[1:])
    else:
        # No view on this pair, Y only, old alone, both. Old unit charge
        # is k here because the witness is on a least queried predecessor.
        nodes=9
        starts=[sum(node(mask,ans)[0] for ans in binary if ans&mask==ans)
                  -float(bool(mask&1))-k*float(bool(mask&2)) for mask in range(4)]
        best=max(starts)
        start_y,start_x=starts[1],starts[2]
        assert abs(starts[3])<2e-10
    bound=(2*(prob@(w*t)).mean()-e*u*(1-e*u)-gamma*price/count)
    assert abs(bound-V)<2e-11 and abs(best)<1e-9 and abs(start_y)<1e-9,(k,e,gamma,adaptive,best,start_y,bound,V)
    return dict(best_surplus=best,start_y=start_y,start_x=start_x,bound=bound,nodes=nodes)


def verify(k,e,gamma,adaptive):
    h=k*e if adaptive else k
    a,z,u,V=dense.saddle(k,e,gamma,adaptive)
    def val(m,v):
        return (1/a-1)*m*v*(1-m*v)+(
                max(0,m/(e*z)-1/a)*m*v*(1-v) if adaptive
                else (1/z-1/a)*m*((1-m)*(v-u)**2+v*(1-v)))
    # Independently maximize the implemented finite-limit upper at all m.
    v0=0.
    for m in np.linspace(0,e,12):
        f=lambda v:-val(m,v)
        q=minimize_scalar(f,method='bounded',bounds=(0.,1.),options={'xatol':1e-12})
        v0=max(v0,-q.fun,-f(0.),-f(1.))
    assert abs(v0-V)<2e-11,(v0,V)
    def worst(x):
        y=gamma-h*x
        def obj(v):return -(e*(1-e)*v*v*(1/y-1)+e*v*(1-v)*(1/x-1))
        return -min(minimize_scalar(obj,bounds=(0,1),method='bounded',options={'xatol':1e-13}).fun,obj(1.))
    p=minimize_scalar(worst,method='bounded',bounds=(0,gamma/(1+h)),options={'xatol':1e-13})
    assert abs(V-p.fun)<1e-10 and abs(p.x-z)<1e-6
    data=witness(k,e,gamma,adaptive)
    return dict(k=k,e=e,gamma=gamma,adaptive=int(adaptive),Y=a,old=z,u=u,value=V,
                upper=v0,minmax=p.fun,numeric_z=p.x,**data)


def main():
    rows=[]
    for k in (1,2,3,4,5,6):
        for e in (.001,.01,.03,.05,.1,.15,.2,.25,1/3,.4,.5):
            for gamma in (.1,.25,.6,.9,1.):
                for adaptive in [True,False]:
                    rows.append(verify(k,e,gamma,adaptive))
        print(k,len(rows),flush=True)
    for key in ['best_surplus','start_y','start_x']:
        print(key,min(r[key] for r in rows),max(r[key] for r in rows))
    for key in ['upper','bound','minmax']:
        print(key,max(abs(r[key]-r['value']) for r in rows))
    print('nodes',sum(r['nodes'] for r in rows))
    io.write('cohort/dense_pricing.csv',rows)


if __name__=='__main__':main()
