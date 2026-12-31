"""Descriptive field restrictions. Never treat overlapping pairs as independent trials."""
from itertools import combinations
from pathlib import Path
import os, sys
import numpy as np
from rank2.decision import PRIMARY, K, load, auc, save
from rank2.replay import Bank, bank
from rank2.utility import utility

RULES=['pair','direct','early','mixpair','halvepair','halveearly']

def fields(pilot):
    order=np.argsort(-pilot,kind='stable')
    size=len(pilot)
    out={'full':list(range(size)), 'omit_pilot_leader':sorted(order[1:].tolist()),
         'top3_pilot':sorted(order[:3].tolist())}
    for j in range(size):out[f'omit_{j}']=[a for a in range(size) if j!=a]
    for i,j in combinations(range(size),2):out[f'{i}_vs_{j}']=[i,j]
    return out

def analyze(task):
    k=K[task]
    p,x,t=(load(task,r).cached() for r in ('pilot','selection','deployment'))
    assert p.models==x.models==t.models
    target=utility(t.y,t.s,k).mean(0)
    direct=utility(x.y,x.s,k).mean(0)
    pair=np.nanmean(auc(x.y,x.s),axis=0)
    pilot=utility(p.y,p.s,k).mean(0)
    groups=fields(pilot)
    base=9400000+PRIMARY.index(task)*10000
    n=2048
    runs=8
    freq={tuple(g):[] for g in groups.values()}
    for h in range(runs):
        b=bank(x,k,base+h*10,96)
        for g in freq:
            sl=[np.ascontiguousarray(z[:,:,:,g]) for z in (b.values,b.costs)]
            draws=Bank(*sl).runs(192,base+h*10+1,n,RULES)[0,:,:,0]
            f=np.asarray([np.bincount(col,minlength=len(g)) for col in draws.T])/n
            assert f.shape==(len(RULES),len(g)) and np.all(f.sum(1)==1)
            if len(g)==2:
                np.testing.assert_array_equal(draws[:,0],draws[:,4])
                np.testing.assert_array_equal(draws[:,2],draws[:,5])
            freq[g].append(f)
        print(task,h,flush=True)
    rep=dict(task=task,k=k,models=x.models,seed=base,n=n,reps=runs,perms=96,rules=RULES,
        pair=pair.tolist(),direct=direct.tolist(),target=target.tolist(),pilot=pilot.tolist(),fields={})
    for name,g in groups.items():
        f=np.stack(freq[tuple(g)])
        u=f@target[g]
        a=u[:,5]-u[:,4]
        b=u[:,1]-u[:,0]
        q=int(g[pilot[g].argmax()])
        def leaders(arr):
            return [j for j in g if arr[j]>=max(arr[g])-1e-12]
        def meanse(v):return [v.mean(),v.std(ddof=1)/np.sqrt(runs)]
        rep['fields'][name]=dict(models=g,pilot_reference=q,pair_leader=leaders(pair),
          direct_leader=leaders(direct),target_leader=leaders(target),
          f=f.mean(0).tolist(),utility=u.mean(0).tolist(),
          within_half=(f.mean(0)@(target[g]>=target[g].max()-.005)).tolist(),
          halveearly_minus_halvepair=meanse(a),direct_minus_pair=meanse(b))
    return rep

if __name__=='__main__':
    for task in sys.argv[1:]:
        assert task in PRIMARY
        save(Path(os.environ['RANK_PRIVATE'])/f'{task}_fields.json',analyze(task))
