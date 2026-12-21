"""Revised small-budget rule from note 86. Version one is retained in switch.py."""
import numpy as np
import switch
from batches import Result,Request,checked,prices


def fixed(n,W):
    if n<=W:raise ValueError('need room for at least one full profile')
    cap=2 if n>=4*W else 1
    return n-cap*W,cap


def requests(n,old_cost,rng,simple=False):
    old=prices(old_cost)
    W=sum(old)
    if int(n)!=n:raise ValueError
    if n>=16*W:return (yield from switch.requests(n,old,rng,simple))
    s,cap=fixed(n,W)
    empty=np.empty(0,np.int64)
    rows=rng.permutation(n)[:s]
    y,_=yield Request(rows.copy(),empty,'screen')
    hits=rows[checked(y,(s,))]
    c=len(hits)
    j=min(c,cap)
    estimate=np.zeros(len(old),float)
    if j:
        selected=hits if j==c else rng.choice(hits,size=j,replace=False)
        _,x=yield Request(empty,selected.copy(),'verify')
        estimate=(~checked(x,(len(old),j))).sum(1)*(c/j)*(n/s)
    ans=Result(n,estimate,s,j,W,1+int(j>0),'small-screen',dict(s=s,c=c,j=j))
    assert ans.cost<=n
    return ans


def audit(n,ask_y,predecessors,rng,old_cost=None,simple=False):
    old=tuple(predecessors)
    w=(1,)*len(old) if old_cost is None else tuple(old_cost)
    if len(old)!=len(w):raise ValueError
    gen=requests(n,w,rng,simple)
    try:
        req=next(gen)
        while True:
            if len(req.current):response=(ask_y(req.current.copy()),None)
            else:response=(None,[fn(req.previous.copy()) for fn in old])
            req=gen.send(response)
    except StopIteration as stop:
        if not isinstance(stop.value,Result):raise RuntimeError
        return stop.value


def verify():
    import dense
    import stats_io as io
    from batch_moments import prefix_mse
    from round_synth import hyper
    rng=np.random.default_rng(860405)
    rows=[]
    for W in [1,2,5,10,20,50,100]:
        for n in sorted({2*W,4*W-1,4*W,4*W+1,10*W,16*W-1,7*W+1}):
            s,j=fixed(n,W)
            worst=0.;discrepancy=0.
            for m in range(1,min(n,80)+1):
                c,p=hyper(n,m,s)
                t=np.arange(m+1)
                val=p@prefix_mse(n,m,t,s,c,np.minimum(c,j),raw=True)
                a=n/(W*m*m)
                upper=4. if m==1 else 25./8
                assert np.max(val*a)<upper+1.e-10,(m,s,n,val)
                i=int(np.argmax(val))
                if val[i]*a>worst:
                    worst=val[i]*a
                    where=(m,i)
                for k in sorted(set([i,m//2])):
                    alt=float(dense.screen(n,k,m,s,j)*n*n)
                    discrepancy=max(discrepancy,abs(float(val[k])-alt)/(1+alt))
            assert discrepancy<1.e-8
            rows.append(dict(n=n,W=W,screen=s,cap=j,checked_m=min(n,80),worst=worst,m=where[0],t=where[1],
                    diff=discrepancy))
            for _ in range(20):
                y,x=rng.random((2,n))<.2
                r=audit(n,lambda i:y[i],[lambda i:x[i]],rng,[W])
                assert r.cost<=n and r.previous<=j and r.current==s
    io.write('rounds/finite_small.csv',rows)
    print(len(rows),'checks',max(r['worst'] for r in rows),'diff',max(r['diff'] for r in rows))
    for r in rows:
        if r['n']==200 and r['W']==20:print('counterexample',r)


if __name__=='__main__':verify()
