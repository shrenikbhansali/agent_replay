"""Adaptive action sets for the joint confidence LP (study 102).
Expand a restricted flow problem by each optimal action for the prior
at every decision state. The checked lower bound always uses all edges.
"""
from copy import copy
import json,sys,time
from itertools import count
import numpy as np
import tail_split as s
import tail_game as g
from tail_columns import best,strata


def restricted(game,keep):
    small=copy(game)
    small.owner=game.owner[keep]
    small.J=len(small.owner)
    small.P=game.P[keep]
    small.flow=game.flow[:,keep].tocsc()
    small.interior=game.interior[:,keep].tocsr()
    small.split=small.interior.indptr
    assert (np.diff(small.split)>0).all()and small.split[-1]==small.J
    return small


def expand(game,terms,scale,k):
    layers=strata(game)
    shape=len(terms),len(game.tables)
    pi=np.ones(shape)/np.prod(shape)
    selected=np.zeros(game.J,bool)
    _,_,mode,_=best(game,layers,terms,scale,pi)
    selected[mode]=True
    lo=0.;hi=float('inf')
    support={}
    def optimize(*args,**kw):
        kw['options'].update(time_limit=240,threads=1)
        kw['method']='highs-ipm'
        res=s.SOLVE(*args,**kw)
        if res.success:
            x=np.maximum(0,-res.ineqlin.marginals.reshape(shape))
            support['pi']=x/x.sum()
            support['x']=res.x.copy()
        return res
    g.linprog=optimize
    t0=time.monotonic()
    for it in range(50):
        small=restricted(game,selected)
        current=g.solve(small,terms,scale)
        pi=support['pi']
        val,_,mode,_=best(game,layers,terms,scale,pi)
        ref=g.lower(game,pi,terms,scale)
        assert abs(ref-val)<1e-10
        if ref>lo:lo=ref; prior=pi.copy()
        if current['hi']<hi:
            hi=current['hi']
            solution=current
            supportx=support['x'].copy()
            mask=selected.copy()
        gap=hi-lo
        assert gap>=-1e-7
        before=int(selected.sum())
        selected[mode]=True
        print('subset',k,it,before,selected.sum(),lo,hi,gap,round(time.monotonic()-t0,3),flush=True)
        if gap<5e-7 or (gap<4e-5 and it>=14):
            np.savez_compressed(s.ROOT/f'edge_witness_{k}.npz',pi=prior,active=mask,x=supportx)
            solution.update(lo=lo,gap=gap,active_prior=int((prior>1e-10).sum()))
            return solution
        assert selected.sum()>before
    raise ArithmeticError((k,lo,hi))


def run(ids):
    game=g.Game(8,4,1)
    ts=[g.terminal(game,x)for x in g.TASKS]
    for k in ids:
        base=[s.read(i)for i in s.CASES[k-6]]
        terms=[ts[i]for i in s.CASES[k-6]]
        t0=time.monotonic()
        result=expand(game,terms,[v['hi']for v in base],k)
        row=dict(n=8,W=1,b=4,kind='reuse',tasks=' '.join(z.label for z in terms),**result,states=game.I,
                 edges=game.J,terminal=game.L,tables=len(game.tables),seconds=time.monotonic()-t0)
        row.update(lo_ratio=max(1.,row['lo']),hi_ratio=row['hi']*max(t['hi']/t['lo']for t in base))
        print('global',row)
        dest=s.ROOT/f'edges_{k}.json'
        with dest.open('x')as f:json.dump(row,f,indent=2,default=lambda t:t.item())
        if not s.path(k).exists():
            with s.path(k).open('x')as f:f.write(dest.read_text())
        else:
            old=s.read(k)
            assert old['hi']>=row['lo']-1e-7 and old['lo']<=row['hi']+1e-7
if __name__=='__main__':run(map(int,sys.argv[1:]))
