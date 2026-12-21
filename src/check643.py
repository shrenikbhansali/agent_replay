"""Second derivation of the small-catalogue split stress test from position maps."""
import sqlite3,os,json,random,itertools,collections,math,bisect
from pathlib import Path
import numpy as np
import identity643 as audit
def layout():
    rows=json.loads(audit.P.read_bytes())
    desc=json.loads(audit.A.read_bytes())
    assert len(rows)==len({p['asin']for p in rows})==1000
    assert all(p['asin']!='nan'and len(p['asin'])<=10 for p in rows)
    bank=[]
    for p in rows:
        if desc[p['asin']].get('instruction')is None:continue
        options=(p['customization_options']or{})
        dimensions={x.lower():range(len(options[x])) for x in options if options[x]is not None}
        ids=list(itertools.product(*(dimensions[k]for k in sorted(dimensions))))
        bank.append(len(ids))
    assert len(bank)==415 and sum(bank)==6910
    return bank
def mapping(n,seed):
    vals=list(range(n));bits=random.Random(seed).getrandbits
    for length in range(n,1,-1):
        j=length
        while j>=length:j=bits(length.bit_length())
        vals[j],vals[length-1]=vals[length-1],vals[j]
    return np.asarray(vals)
def verify(sizes,seed,width,method,records):
    n=sum(sizes);owner=np.repeat(np.arange(len(sizes)),sizes)
    cut=500
    if method=='product':
        perm=mapping(len(sizes),seed)
        ids=np.argsort(np.argsort(perm)[owner],kind='stable')
        while owner[ids[cut]]==owner[ids[cut-1]]:cut+=1
        train=np.tile(ids,(16,1));valid=np.tile(ids,(width,1))
    elif method=='shared':
        ids=mapping(n,seed)
        train=np.tile(ids,(16,1));valid=np.tile(ids,(width,1))
    else:
        train=np.stack([mapping(n,k)for k in range(seed,seed+16)])
        valid=np.stack([mapping(n,k)for k in range(seed+1000,seed+1000+width)])
    allowed=np.zeros(n,dtype=bool);allowed[train[:,cut:]]=True
    evalset=np.zeros_like(allowed);evalset[valid[:,:cut]]=True
    val=np.random.RandomState(seed+1000).permutation(cut)[:width]
    query=valid[np.arange(width),val]
    rng=np.random.RandomState(seed)
    all_samples=np.stack([rng.permutation(n-cut)[:16]+cut for _ in range(200)])
    assert not np.isin(all_samples,val).any()
    all_ids=train[np.arange(16)[None,:],all_samples]
    metrics=dict(seed=seed,width=width,controller=method,cut=cut,entries=n,slots=width,unique=len(np.unique(query)),
          products=len(np.unique(owner[query])),train_possible=allowed.sum(),validation_possible=evalset.sum(),both=(allowed&evalset).sum(),
          reachable=allowed[query].sum(),product_reachable=np.isin(owner[query],owner[allowed]).sum())
    assert [r['resets']for r in records]==[0,1,5,10,20,40,80,140,200]
    for row in records:
        count=row['resets'];observed=np.unique(all_ids[:count])
        assertion=dict(**metrics,resets=count,common=np.isin(query,observed).sum(),product=np.isin(owner[query],owner[observed]).sum(),
                 unique_common=len(np.intersect1d(query,observed)),different=len(observed),n_products=len(np.unique(owner[observed])))
        assert row==assertion,(row,assertion)
def run():
    path=audit.OUT/'summary.json'
    meta=json.loads(path.read_bytes())
    assert meta['pins']==audit.pins()
    source=audit.OUT/'totals.json'
    assert meta['cases']==audit.sha(source)
    counts=layout();rows=json.loads(source.read_bytes())
    assert len(rows)==30*2*3*9
    for seed,v,variant in itertools.product(range(30),(64,128),('workers','shared','product')):
        curr=[x for x in rows if (x['seed'],x['width'],x['controller'])==(seed,v,variant)]
        verify(counts,seed,v,variant,curr)
    stats=[]
    for v,variant in itertools.product((64,128),('workers','shared','product')):
        for n in (1,10,40,140,200):
            ss=[x for x in rows if x['controller']==variant and x['width']==v and x['resets']==n]
            fields=['common','product','unique','reachable','both','cut']
            stats.append(dict(width=v,rule=variant,resets=n,seed0={k:ss[0][k] for k in fields},
              across={k:[min(z[k]for z in ss),sum(z[k]for z in ss)/len(ss),max(z[k]for z in ss)]for k in fields}))
        print('checked',v,variant,stats[-2]['seed0'],flush=True)
    print('verified',audit.put(audit.OUT/'checked.json',dict(report=audit.sha(path),validator=os.environ['SLURM_JOB_ID'],
               script=audit.sha(Path(__file__)),rows=len(rows),statistics=stats)))
if __name__=='__main__':
    os.umask(0o077);run()
