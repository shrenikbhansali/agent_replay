"""Evaluate exact paired effects on whole-plan success in the two-call workload."""
import csv,sys
from collections import defaultdict
import numpy as np
from api_outcome import get,spec
from api_plan import planfile,GUIDES
from api_data import OUT,read,fn,dump
from api_law import ARMS,compact,transform
CASES=[(v,'plain')for v in ('base','page','pair','mix','bare')]+[(v,'recall')for v in ('base','pair')]
def save(p,rows):
    assert rows
    with p.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def evidence(split):
    data=read(fn(split,'tasks'));y=read(fn(split,'y'))
    plan=read(planfile(split))['plan']
    docs=set(read(fn('train','pages')))
    train=read(fn('train','tasks'));arg=read(fn('train','y'))
    seen=set(dump(dict(name=v['name'],arguments=arg[u]))for u,v in train.items())
    fresh={};groups={}
    for u,x in data.items():
        t=y[u]['answer']
        groups[u]='|'.join(sorted(v['name']for v in t))
        fresh[u]=dict(held=sum(v['name']not in docs for v in t),reused=sum(dump(v)in seen for v in t))
    return data,y,plan,docs,fresh,groups
def accounts(ev,guide,exclude):
    data,y,plan,docs,fresh,groups=ev
    for uid,x in data.items():
        hit=x['tools'].index(y[uid]['first'])
        truth={x['tools'].index(v['name'])for v in y[uid]['answer']}
        order=plan[uid]['orders'][guide]
        first,second=order
        i,j=[v for v in second if not exclude or v!=hit][:2]
        assert i in plan[uid]['picks']and j in plan[uid]['picks']
        m=int(x['tools'][i]in docs)+2*int(x['tools'][j]in docs)
        powers=compact(order,hit,i,j)
        assert np.allclose(powers.sum(1),1)
        costs=[4.5]*3+[1+(front+[k for k in first if k not in front]).index(hit)for front in ([],second[:2],second[:1])]+[8]
        yield dict(uid=uid,selected=int(truth=={i,j}),group=groups[uid],**fresh[uid]),i,j,powers,m,costs
def probe(summ,view,accts):
    rows=[]
    for x,i,j,p,m,cost in accts:
        uid=x['uid'];v=summ['v'][uid]
        g=np.array([[v[view+'_'+k][str(t)]for k in ('bare','page')]for t in (i,j)],float)
        # Potential outcome for each page state from committed calls. 00, 10, 01, 11.
        a=g[0,[0,1,0,1]];b=g[1,[0,0,1,1]]
        value=a[:,0]*b[:,0]
        assert x['selected'] or value.max()==0
        gen=a[:,2]+b[:,2];inp=a[:,1]+b[:,1]
        nextg=transform(p,0,'one')
        z=p@value;one=nextg@value
        both=transform(p,m,'none')@value
        further=transform(p,m,'one')@value
        known=transform(np.eye(4),m,'none')@value
        gap=z[0]-z[1];gap1=one[0]-one[1]
        d=p[0,3]-p[1,3]
        assert abs(gap-d*(a[1,0]-a[0,0])*(b[2,0]-b[0,0]))<1e-8
        assert abs(gap1-d*(value[1]-value[3]))<1e-8
        row=dict(**x,nodoc=value[0],alldoc=value[3],known=known[0],
                 delta=gap,gain=gap1,interaction=gap1-gap,d=d,plus_in=p[0]@inp,minus_in=p[1]@inp,
                 plus_out=p[0]@gen,minus_out=p[1]@gen,
                 plus_one=one[0],minus_one=one[1],uniform_one=one[2],
                 plus_known=both[0],minus_known=both[1],plus_next=further[0],minus_next=further[1],
                 plus_fee=1-p[0,3],minus_fee=1-p[1,3],
                 first_fee=cost[3],next_fee=cost[4],split_fee=cost[5])
        assert abs(row['plus_in']-row['minus_in'])<1e-7 and abs(row['plus_out']-row['minus_out'])<1e-7
        row.update(zip(ARMS,z))
        rows.append(row)
    return rows
def paired(xs,groups,nboot=4000):
    vals=np.array(xs)
    keys,inverse=np.unique(groups,return_inverse=True)
    count=np.bincount(inverse)
    raw=np.zeros((len(keys),vals.shape[1]))
    np.add.at(raw,inverse,vals)
    rng=np.random.default_rng(266)
    freq=rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=nboot)
    boot=(freq@raw)/(freq@count)[:,None]
    return np.quantile(boot,[.025,.975],axis=0)
def report(rows,stratify=True):
    summaries=[]
    flags={'all':[True]*len(rows)}
    if stratify:
        flags.update(seen=[x['held']==0 for x in rows],held=[x['held']>=1 for x in rows],
                   novel=[x['reused']==0 for x in rows],newseen=[x['reused']==0 and x['held']==0 for x in rows])
    for target,mask in flags.items():
        pool=[r for r,b in zip(rows,mask)if b]
        means={k:np.mean([r[k]for r in pool])for k in rows[0]if k not in ('uid','group')}
        avg=dict(subset=target,n=len(pool),groups=len(set(r['group']for r in pool)),**means)
        cols=('delta','gain','interaction')
        if target=='all':
            ci=paired([[r[k]for k in cols]for r in pool],[r['group']for r in pool])
        else:ci=[['']*len(cols)]*2
        for k,l,h in zip(cols,*ci):
            avg[k+'_lo']=l;avg[k+'_hi']=h
        summaries.append(avg)
    return summaries
def run(split,version,models):
    ev=evidence(split)
    cases=CASES[:3]if version=='early'else CASES
    agg=[];jobs=[];obs=[]
    for guide in GUIDES:
        for exclude in (False,True):
            accts=list(accounts(ev,guide,exclude))
            for model in models:
                for method,view in cases:
                    desc=dict(model=model,method=method,view=view,guide=guide,exclude=int(exclude))
                    t=get(spec(model,method,view,split))
                    rows=probe(t,view,accts)
                    primary=guide=='olmo7'and not exclude
                    ys=report(rows,primary)
                    agg.extend(dict(**desc,**r)for r in ys)
                    if primary:
                        stat=t['stats']
                        jobs.append(dict(**desc,d=t['d'],prompts=stat['prompts'],inp=stat['input'],gen=stat['output'],
                                  seconds=stat['wall'],truncated=stat['truncated'],**{k:stat['training'].get(k,'')for k in
                                  ('tokens','padded','targets','unique','adapter')}))
                        obs.extend(dict(**desc,**r)for r in rows)
                        print(model,method,view,*[round(ys[0][k],4)for k in ('nodoc','alldoc','known','together','apart','delta','gain')],flush=True)
    prefix=f'scores266_{split}_{version}_'+'_'.join(models)
    for name,table in [('aggregate',agg),('jobs',jobs),('per_request',obs)]:save(OUT/f'{prefix}_{name}.csv',table)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],sys.argv[3:])
