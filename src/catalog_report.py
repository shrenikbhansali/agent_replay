"""Generalization to questions on previously unseen databases and the induced search schedules."""
import numpy as np
import sys,json
from collections import defaultdict
from catalog_models import calibrated,baseline,foldmap,DST
from schema_pair import scores,actual,softmax,tie,dumpcsv
from bundle_plan import read,load,old_prep
from sql_plan import propose,randomstream
from lesson_cycle import polar,pos
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-45,45)))
def cost(order,need,hit):
    ranks=pos(order)
    end=ranks[hit]
    ok=end>=np.max(ranks[need])
    return int(ok),int(end)+1
def one(db,row,idx,q,p,actual_set,hit,perm):
    n=len(q)
    need=np.isin(np.arange(n),actual_set)
    k=int(need.sum())
    assert k>=1
    soft=softmax(q)
    rank=perm[np.argsort(-q[perm],kind='stable')]
    y=need[rank]
    pp=pos(rank)
    at=np.arange(1,n+1)
    ap=np.mean((np.cumsum(y)/at)[y])
    recall=y[:k].mean();exact=y[:k].all()
    last=np.max(pp[need])+1
    sorted0=propose(p,soft,randomstream(242,'start',row['i']),perm)
    assert np.array_equal(sorted0['pending'],rank)
    u,_=polar(p[perm],soft[perm])
    circle=pos(perm[u])
    dist=((circle[hit]-circle)%n)[need]
    plus=1.-np.max(dist)/n
    minus=1.-np.max((-dist)%n)/n
    inside=need[hit]
    total=dict(first=int(y[0]),recall=recall,exact=int(exact),ap=ap,last=last,fraction=last/n,
         nll=-np.mean(np.log(np.maximum(soft[need],1.e-14))),cyclic=plus,reversed=minus,
         uniform=1./(1+k-int(inside)),gap=plus-minus,cyclecost=(n+1)/2.)
    for a in ('greedy','pending','trade','one'):
        val,paid=cost(sorted0[a],need,hit)
        total[a]=val;total[a+'_cost']=paid;total[a+'_net']=val-.25*paid
    return total
def report(tag,models):
    examples=load(old_prep('olmo7')/'manifest.json')
    oldp=scores('olmo7')
    truth=read('answers');catalog=read('catalog');field=read('fields')
    base=baseline()
    allz={k:v for k,v in base.items()}
    study=[];trained=[]
    for model in models:
        x,jobs,stats=calibrated(model,tag)
        for k,v in x.items():
            if k!='base':allz[model+'_'+k]=v
        study+=jobs;trained+=stats
    prefix='generalize_'+tag+'_'+'_'.join(models)
    dumpcsv(DST/(prefix+'_jobs.csv'),study)
    dumpcsv(DST/(prefix+'_used.csv'),trained)
    eval_rows=[]
    for r in examples:
        db=r['db'];goal=r['g'];i=r['i']
        targets=truth[str(i)]['relations']
        if not targets:continue
        hit=r['log']['uniform'][-1]
        assert actual(field[db],catalog[db])[goal,hit]
        p=softmax(oldp[db][goal])
        perm=tie(db,len(p))
        eval_rows.append((r,p,perm,hit,targets))
    output=[];subsets=[];means=[];values=defaultdict(dict)
    for name,z in allz.items():
        mat=[];prospect=defaultdict(list)
        for r,p,perm,hit,targets in eval_rows:
            db=r['db'];i=r['i']
            pred=one(db,r,i,z[db][r['u']],p,targets,hit,perm)
            if name=='olmo7':
                assert all(pred[k+'_cost']==len(r['log'][k])for k in ['greedy','pending','trade','one'])
            vec=list(pred.values())
            for group in ('all','multi'if len(targets)>=2 else 'single'):
                prospect[group,db].append(vec)
        keys=list(pred)
        for group in ('all','single','multi'):
            dbs=sorted(db for g,db in prospect if g==group)
            counts=[len(prospect[group,u])for u in dbs]
            bydb=np.stack([np.mean(prospect[group,db],0)for db in dbs])
            for d,c,v in zip(dbs,counts,bydb):subsets.append(dict(model=name,group=group,db=d,n=c,**dict(zip(keys,v))))
            row=dict(model=name,group=group,n=sum(counts),dbs=len(dbs),**dict(zip(keys,bydb.mean(0))))
            means.append(row)
            values[group][name]=bydb
            if group=='all'and not name.endswith('_32'):print(name,*(round(row[k],4)for k in ['first','ap','exact','last','cyclic','gap','pending','pending_cost','trade','trade_cost']),flush=True)
    dumpcsv(DST/(prefix+'_means.csv'),means)
    dumpcsv(DST/(prefix+'_schemas.csv'),subsets)
    rng=np.random.default_rng(263)
    pairs=[]
    for group,vs in values.items():
        names=sorted(vs);n=len(vs[names[0]])
        weights=rng.multinomial(n,[1/n]*n,size=8000)/n
        for j,name in enumerate(names):
            if name.endswith('_32'):continue
            for other in names:
                if name==other or other.endswith('_32'):continue
                if other not in ('olmo1','olmo7','bm25')and not any(name==a+'_'+k+'_96' for k in ('cycle','forward','forward0','trade') for a in models):continue
                x=vs[name]-vs[other]
                lo,hi=np.quantile(weights@x,[.025,.975],axis=0)
                pairs.extend(dict(group=group,target=name,reference=other,n=n,metric=k,mean=v,lo=l,hi=h)for k,v,l,h in zip(keys,x.mean(0),lo,hi))
    dumpcsv(DST/(prefix+'_contrasts.csv'),pairs)
    print('verified',tag,len(eval_rows),len(study),len(means))
if __name__=='__main__':report(sys.argv[1],sys.argv[2:])
