"""Paired development comparison for WebShop 306–310. Enforce the 309 target-family split."""
from pathlib import Path
from shop_world import OUT,ROOT,HOME,sha,read,write
from shop_action import publication,traces
from shop_pool import lists
from shop_eval import cases_path,save
from collections import defaultdict
import csv,numpy as np,sys,os,time
def cases(learner):
    report=read(OUT/(learner+'_audit.json'))
    assert report['cases']==sha(cases_path(learner))and report['seal']==sha(publication(learner))
    assert report['code']==sha(ROOT/'src'/'shop_eval.py')
    seal=read(publication(learner))
    assert seal['trace']==sha(traces(learner))and seal['split']=='dev'
    with cases_path(learner).open()as f:data=list(csv.DictReader(f))
    assert len(data)==678
    return {x['uid']:x for x in data}
def boot(rows,groups):
    names=list(rows)
    X=np.column_stack([rows[k]for k in names])
    keys,idx=np.unique(groups,return_inverse=True);n=len(keys)
    lens=np.bincount(idx);tot=np.zeros((n,len(rows)))
    np.add.at(tot,idx,X)
    rng=np.random.default_rng(309)
    u=rng.multinomial(n,np.full(n,1./n),size=10000)
    avg=(u@tot)/(u@lens)[:,None]
    low,high=np.quantile(avg,[.025,.975],axis=0)
    return [dict(contrast=key,requests=len(groups),families=n,mean=float(X[:,j].mean()),
        low=low[j],high=high[j],equal=float((tot[:,j]/lens).mean()),better=int((X[:,j]>0).sum()),worse=int((X[:,j]<0).sum()))
           for j,key in enumerate(names)]
def name(m,k,p,d,n=1200,seed=310,tag='d'):
    return f'fork310_{m}{k}_{n}_{p}_{d}_{seed}_{tag}'
def query(pattern):
    paths=list((ROOT/'runs').glob(pattern+'_*'))
    paths=[d for d in paths if(d/'replay.json').exists()]
    assert len(paths)==1,(paths,pattern)
    d=paths[0]
    meta=read(d/'done.json')
    assert read(d/'confirmed.json')['run']==sha(d/'done.json')
    assert read(d/'replay.json')['reference']==sha(d/'confirmed.json')
    assert meta['split']==sha(lists())
    return meta,read(d/'args.json')
def getcost(meta,s):
    tab=[z['stats']for z in meta['states']]
    return dict(name=meta['name'],pool=s,train_queries=sum(z['n']for z in tab),checks=sum(z['calls']for z in tab),
       actions=sum(z['actions']for z in tab),first=sum(z['success']for z in tab),best=sum(z['best']for z in tab),
       updates=meta['train_end']['steps'],train_tokens=meta['train_end']['train'],eval_tokens=meta['train_end']['eval'],
       wall_train=meta['wall']-meta['devtime'],wall_dev=meta['devtime'],eval_main=sum(z['charged']for z in read(publication(meta['name']+'_full'))['info']['costs']))
def run(tag,specs):
    tic=time.monotonic()
    data=read(HOME/'families309.json')
    assert data['streams']==sha(lists())
    baseline=cases('base306_keywords_lex')
    uids=list(baseline)
    assert set(uids)==set(data['pool'])
    labels={u:tuple(baseline[u][k]for k in ('group','item','has_options'))for u in uids}
    groups=[baseline[u]['group']for u in uids]
    a=np.array([data['pool'][u]=='A'for u in uids],bool)
    assert a.sum()==354
    greedy=defaultdict(dict);record=[];cost=[]
    def row(d,metric):
        assert labels=={u:tuple(d[u][k]for k in ('group','item','has_options'))for u in uids}
        return np.array([float(d[u][metric])for u in uids])
    for spec in specs:
        m,p,d,*rest=spec.split(',')
        n=int(rest[0])if rest else 1200;seed=int(rest[1])if len(rest)>1 else 310
        suffix=rest[2]if len(rest)>2 else 'd'
        key='_'.join(spec.split(','))
        tables={}
        for k in ('A','B'):
            label=name(m,k,p,d,n,seed,suffix)
            meta,args=query(label)
            assert args['pool']==k
            cost.append(getcost(meta,k))
            tables[k]={v:cases(label+'_'+v)for v in args['variants']}
        assert set(tables['A'])==set(tables['B'])
        print('verified',key,len(tables['A']),flush=True)
        for metric in ['success','reward']:
            ref=row(baseline,metric)
            out={'keyword':ref}
            for arm in tables['A']:
                r,t=[row(tables[k][arm],metric)for k in 'AB']
                own=np.where(a,r,t)
                other=np.where(a,t,r)
                greedy[metric,key,arm]=dict(own=own,other=other)
                # Pair by request before bootstrapping, even for the difference between pools.
                for role,val in [('A',r),('B',t),('own',own),('other',other)]:
                    out[arm+'_'+role]=val
                    if role in ('own','other'):out[arm+'_'+role+'_vs_keyword']=val-ref
                out[arm+'_familiarity']=own-other
                for dest in ['own','other']:
                    if arm!='full':out['add_to_'+arm+'_'+dest]=out['full_'+dest]-out[arm+'_'+dest]
            for z in boot(out,groups):
                record.append(dict(agent=key,metric=metric,represented=sum(data['seen'][str(n)].values()),**z))
                if z['contrast']in ('full_own','full_other','full_other_vs_keyword','rules_other','portable_other'):
                    print('contrast',key,metric,z['contrast'],*[round(z[e]*100,2)for e in ('mean','low','high')],flush=True)
    from itertools import combinations
    for x,y in combinations(['_'.join(spec.split(','))for spec in specs],2):
        for metric in ('success','reward'):
            out={}
            for arm in ('full','model','rules','bare','portable','mixed'):
                a0=greedy.get((metric,x,arm));a1=greedy.get((metric,y,arm))
                if a0 and a1:
                    for k in ['own','other']:out[arm+'_'+k]=a0[k]-a1[k]
                    out[arm+'_familiarity']=(a0['own']-a0['other'])-(a1['own']-a1['other'])
            for z in boot(out,groups):record.append(dict(agent=x+' minus '+y,metric=metric,represented='',**z))
    save(OUT/('report310_'+tag+'_tests.csv'),record)
    save(OUT/('report310_'+tag+'_cost.csv'),cost)
    print('finished',len(record),len(cost),round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
