"""387. Oracle-only instancewise service bounds, given a list of candidate outcomes and eligibility.
The online algorithm does not access these labels. Slot zero is the incumbent."""
from rescuebound import distance,expected_cap
from types import SimpleNamespace as NS
import numpy as np,math
def price(y,eligible,alpha,B,M,enabled=True):
    v=[int(sum(w))for w in y];e=[int(np.dot(w,z))for w,z in zip(y,eligible)]
    assert all(len(w)==len(z)and sum(w)<=1 and alpha*len(w)<=1+1.e-10 for w,z in zip(y,eligible))
    assert set(v+e)<={0,1}and len(y)==len(v)==len(eligible)
    C=sum(v);E=sum(e);N=len(y)
    tv,gap,total=distance(C,E,alpha,B,M)
    wcap=expected_cap(C,alpha,B)
    extra={};p=[];tally=0
    for w,z,c,h in zip(y,eligible,v,e):
        if not len(w):
            p.append(np.array([]));continue
        n=C+1-c;l=E+1-h
        base=expected_cap(n,alpha,B)/n
        inc=0.
        if enabled and any(z):
            if (n,l)not in extra:extra[n,l]=distance(n,l,alpha,B,M)[1]/l
            inc=extra[n,l]
        u=base+np.asarray(z,int)*inc
        assert u.min()>=-1.e-9 and u.max()<=alpha+1.e-9
        if c:tally+=float(w@u)
        p.append(u)
    assert abs(tally-wcap-(gap if enabled else 0))<1.e-6
    offered=sum(bool(len(w)) for w in y)
    incumbent=sum(int(w[0])for w in y if len(w))
    diverge=sum(float(x[1:].sum())for x in p)
    loss=sum(float(x[1:].sum()*w[0])for x,w in zip(p,y)if len(w))
    gain=sum(float(x[1:]@w[1:])for x,w in zip(p,y))
    return NS(p=p,metrics=dict(C=C,E=E,total=N,actions=offered,incumbent=incumbent,practice=wcap,
        memory=total if enabled else total-gap,extra=gap if enabled else 0.,tv=tv,
        need=float(tally),divert=diverge,lost=loss,recovered=gain,service=incumbent-loss+gain))
def direct(y,slots):
    return [np.array([j!=d for j in range(len(w))],bool)for w,d in zip(y,slots)]
def controller(y):
    return [np.arange(len(w))!=0 for w in y]
def constant(y,value):
    return [np.full(len(w),value,bool)for w in y]
def family(y,slots,B,M,alpha):
    records=[]
    for kind,z in [('controller',controller(y)),('direct',direct(y,slots))]:
        for scale in (.5,1,2):
            size=round(M*scale)
            for nested in (False,True):
                t=price(y,z,alpha,B,size,not nested)
                records.append(dict(criterion=kind,scale=scale,nested=int(nested),B=B,M=size,**t.metrics))
    return records
