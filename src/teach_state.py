"""305. Independent choices for the practice rule and the rule used to issue external components."""
from types import SimpleNamespace
from copy import copy
import numpy as np
import port_live as old
from port_live import MODES,ROOT
def ingredients():
    return old.ingredients()+[ROOT/'src'/n for n in ('teach_state.py','teach_loop.py','teach_numpy.py')]+[ROOT/'notes/305_decompose_pre.md']
def label(q):
    return f'live305_{q.size}_{q.area}_{q.policy}_{q.deploy}_{q.cost}_{q.acquire}_{q.seed}_{q.tag}'
def spec(q,serve):
    p=copy(q)
    if serve or q.policy in ('uniform','hard','off'):
        p.policy=q.deploy
    p.teacher=False
    return p
def exposure(q,serve=False):return old.exposure(spec(q,serve))
def refresh(q,meta,cache,served=False):
    assert q.policy!='hard' or q.acquire=='full'
    return old.refresh(spec(q,served),meta,cache)

def choose(q,meta,result,idx):
    """Use 299's actual sampler and check it against an explicit inverse CDF on the saved variates."""
    assert q.explore==0
    plan=old.choose(q,meta,result,idx)
    rng=np.random.default_rng(q.seed+1009*idx)
    weights={};dists={}
    for k in MODES:
        a=plan['selectors'][k]['used']
        if a=='off':continue
        x=meta.channels[k].f
        if a=='profile':
            lesson=result.models[k];r=result.raw[k]
            w=lesson.live+lesson.shadow
            if q.loss=='anchor':
                t=r['t'];g=lesson.spec.floor*(1.-t*t)/result.cal[old.cal_key(k)][1]
                w=w*(g[x.pos]+g[x.neg])
            w=w/w.sum()
        elif a=='hard':
            v=result.raw[k]['raw']
            w=x.p.worst(v[x.neg]-v[x.pos]);w=w/w.sum();w=w/w.sum()
        elif a=='uniform':
            w=x.p.within();w=w/w.sum()
        else:raise KeyError(a)
        assert np.all(w>=0.) and abs(w.sum()-1.)<1.e-8
        dists[k]=w.cumsum()
        dists[k]/=dists[k][-1]
    draws=[]
    for b in plan['batches']:
        u=rng.random(q.pairs)
        assert np.searchsorted(dists[b['mode']],u,side='right').tolist()==b['index']
        draws.append(u.tolist())
    plan['cdf']={k:m.tolist()for k,m in dists.items()}
    plan['draws']=draws
    return plan
def validate_draws(q,idx,plan,expected):
    assert plan['draws']==expected['draws']
    assert len(plan['draws'])==len(plan['batches'])
    assert set(plan['cdf'])==set(expected['cdf'])
    high=0.
    for k,arr in plan['cdf'].items():
        z=np.asarray(arr)
        assert np.all(z>=0.)and np.all(np.diff(z)>=0.)and z[-1]==1.
        high=max(high,max(abs(z-expected['cdf'][k])))
    for u,b in zip(plan['draws'],plan['batches']):
        assert np.searchsorted(plan['cdf'][b['mode']],u,side='right').tolist()==b['index']
    print('CDF max discrepancy',label(q),idx,high,flush=True)
    assert high<.001

