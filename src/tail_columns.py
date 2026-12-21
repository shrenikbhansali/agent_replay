"""Study 102, independent policy mixture solver for finite tail risk.

Compute a Bayes policy by backward induction. Play a mixture over finitely
many such policies. Recompute its losses by forward propagation. Every
iterate has a feasible lower bound from a prior and upper from the mixture.
"""
import numpy as np
import sys,time,json
from scipy.optimize import linprog
import tail_split as s
import tail_game as g
from pathlib import Path

def strata(game):
    a=np.array([z[0]for z in game.states[:game.I]])
    assert np.all(a[1:]>=a[:-1])
    marks=[]
    for i in np.unique(a):
        u=np.flatnonzero(a==i)
        head=game.split[u[0]]
        last=game.split[u[-1]+1]
        tr=game.P[head:last]
        assert tr.indices.min()>u[-1]
        marks.append((u,head,tr,game.split[u]-head))
    return marks

def best(game,layers,terms,scale,prior):
    value=np.zeros(game.I+game.L)
    mode=np.empty(game.I,int)
    means=[]
    for p,k,v in zip(prior,terms,scale):
        loss=game.likelihood.T@(k.values*(p/v)[:,None])
        idx=np.argmin(loss,axis=1)
        value[game.I:]+=loss[np.arange(game.L),idx]
        means.append(idx)
    for u,h,tr,c in reversed(layers):
        a=tr@value
        v=np.minimum.reduceat(a,c)
        good=np.where(a==v[game.owner[h:h+len(a)]-u[0]],np.arange(h,h+len(a)),game.J)
        mode[u]=np.minimum.reduceat(good,c)
        value[u]=v
    assert np.array_equal(game.owner[mode],np.arange(game.I))
    mass=np.zeros(game.I+game.L)
    mass[0]=1
    for u,h,tr,c in layers:
        mass+=tr[mode[u]-h].T@mass[u]
    q=mass[game.I:]
    assert abs(q.sum()-1)<1e-10 and abs(game.likelihood@q-1).max()<1e-10
    coo=game.likelihood.tocoo()
    risks=np.stack([np.bincount(coo.row,weights=q[coo.col]*coo.data*k.values[coo.row,z[coo.col]],
                   minlength=len(game.tables))/v for z,k,v in zip(means,terms,scale)])
    assert abs(value[0]-np.sum(prior*risks))<1e-10
    return value[0],risks,mode,means


def play(game,terms,scale,k,limit=1250):
    t0=time.monotonic()
    layers=strata(game)
    shape=len(terms),len(game.tables)
    pi=np.ones(shape)/np.prod(shape)
    opts={'dual_feasibility_tolerance':1.e-9,'primal_feasibility_tolerance':1.e-9,'threads':1}
    lower=0
    modes=[];means=[];risks=[]
    rng=np.random.default_rng(66700+k)
    for it in range(limit):
        if it:
            # Smooth the prior very slightly for scoring zero-probability states.
            pi=pi+1.e-9*rng.random(shape)
            pi/=pi.sum()
        val,column,mode,mean=best(game,layers,terms,scale,pi)
        if val>lower:
            lower=val
            pbest=pi.copy()
        modes.append(mode);means.append(mean);risks.append(column.ravel())
        A=np.stack(risks).T
        m,j=A.shape
        fit=linprog(np.r_[np.zeros(j),1],A_ub=np.column_stack([A,-np.ones(m)]),b_ub=np.zeros(m),
            A_eq=[np.r_[np.ones(j),0]],b_eq=[1],bounds=(0,None),method='highs-ds',options=opts)
        assert fit.success,fit.message
        weights=np.maximum(0.,fit.x[:-1])
        weights/=weights.sum()
        mixed=(A@weights).reshape(shape)
        upper=mixed.max()
        assert lower<=upper+1e-8 and abs(upper-fit.fun)<1e-6
        gap=upper-lower
        if it%25==0:print('column',k,j,lower,upper,gap,round(time.monotonic()-t0,3),flush=True)
        if gap<2.e-7 or (gap<2.e-5 and it>=250):
            assert abs(g.lower(game,pbest,terms,scale)-lower)<1e-10
            sel=weights>0
            np.savez_compressed(s.ROOT/f'witness_{k}.npz',pi=pbest,mixture=weights[sel],
                      actions=np.array(modes)[sel],decoders=np.array(means)[sel],risk=mixed)
            return dict(lo=lower,hi=upper,gap=gap,program=fit.fun,steps=j,variables=j+1,
                        active_prior=np.count_nonzero(pbest>1e-8),
                        components=' '.join(f'{z.label}={r.max()*sc:.10g}'for z,sc,r in zip(terms,scale,mixed)))
        pi=np.maximum(0,-fit.ineqlin.marginals.reshape(shape))
        pi/=pi.sum()
    raise ArithmeticError((k,lower,upper))

def run(ids):
    game=g.Game(8,4,1)
    allterms=[g.terminal(game,t)for t in g.TASKS]
    for k in ids:
        idx=s.CASES[k-6]
        base=[s.read(z)for z in idx]
        terms=[allterms[z]for z in idx]
        t0=time.monotonic()
        res=play(game,terms,[a['hi']for a in base],k)
        label=' '.join(t.label for t in terms)
        row=dict(n=8,W=1,b=4,kind='reuse',tasks=label,**res,states=game.I,edges=game.J,terminal=game.L,
                 tables=len(game.tables),seconds=time.monotonic()-t0)
        row.update(lo_ratio=max(1.,row['lo']),hi_ratio=row['hi']*max(t['hi']/t['lo']for t in base))
        print('independent',row)
        dest=s.ROOT/f'columns_{k}.json'
        with dest.open('x')as f:json.dump(row,f,indent=2,default=lambda t:t.item())
        if not s.path(k).exists():
            with s.path(k).open('x')as f:f.write(dest.read_text())
        else:
            old=s.read(k)
            assert old['hi']>=row['lo']-1e-7 and old['lo']<=row['hi']+1e-7
if __name__=='__main__':run(map(int,sys.argv[1:]))
