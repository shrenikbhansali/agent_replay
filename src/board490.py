"""Randomized reassignment of complete local demonstrations at fixed realized exposure."""
from board486 import ROOT,read,write,sha,digest,tok,tokenize,batches,SEEDS,records,DATA,Path,os,sys,Counter
from contextbank import public,normalize,hashed
from refresh import text
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
import numpy as np,math,itertools
OUT=ROOT/'results/program/490';DOC=OUT/'roster.json'
def files():
    return [Path(__file__),DATA,ROOT/'notes/490_pre.md']+[ROOT/'src'/(p+'.py')for p in
        ('board486','board466','schoollm','refresh','school','contextbank','drafts')]
def sources():return {p.name:sha(p)for p in files()}
def load():
    d=read(DOC)
    assert d['input']==sources()
    return d
def qnorm(q):return ' '.join(q.strip().casefold().strip(';').split())
def training():
    data=records('D');ids=[u for u,p,a in data];w=public()['work']
    assert len(ids)==len(set(ids))==2271
    assert len(set(w[u]['db']for u in ids))>=50
    q={u:w[u]['q']for u in ids};y={u:a for u,p,a in data}
    by=defaultdict(list)
    for u in ids:by[w[u]['db']].append(u)
    hist={};nq={u:normalize(t)for u,t in q.items()};ny={u:qnorm(t)for u,t in y.items()}
    features={u:text(q[u])for u in ids}
    def sim(u,v):
        a,b=features[u],features[v]
        return len(a&b)/math.sqrt(max(1,len(a)*len(b)))
    def ok(u,v):return v!=u and nq[u]!=nq[v]and ny[u]!=ny[v]
    for u in ids:
        pool=[v for v in by[w[u]['db']]if ok(u,v)]
        hist[u]=sorted(pool,key=lambda v:(-sim(u,v),hashed('490N|'+u+'|'+v)))[:3]if len(pool)>=2 else []
    orders={k:batches(k,len(ids),steps=144,batch=16)for k in SEEDS}
    counts={k:Counter(ids[j]for z in orders[k]for j in z)for k in SEEDS}
    groups=defaultdict(list)
    for u in ids:groups[w[u]['db'],len(hist[u]),tuple(counts[k][u]for k in SEEDS)].append(u)
    dest={}
    for gg,I in groups.items():
        mat=np.zeros((len(I),len(I)))
        for i,u in enumerate(I):
            for j,v in enumerate(I):
                if not all(ok(u,b)for b in hist[v]):mat[i,j]=1e8
                else:
                    mat[i,j]=int(hashed('490W|'+u+'|'+v)[:12],16)/2**48
                    if hist[u]==hist[v]:mat[i,j]+=len(I)+1
        assert (np.diag(mat)<1e8).all()
        l,r=linear_sum_assignment(mat)
        assert len(l)==len(I)and(mat[l,r]<1e8).all()
        dest.update({I[i]:I[j]for i,j in zip(l,r)})
    assert Counter(dest.values())==Counter(ids)
    idx={u:dict(L=hist[u],W=hist[dest[u]])for u in ids}
    panels={k:[]for k in 'LW'};pairs=[];log={}
    areas=Counter()
    def block(vs):
        if not vs:return ''
        return ('These are solved examples from this database.\n'+'\n'.join('Question: '+q[b]+'\nSQL: '+y[b]for b in vs)
                +'\n\nCurrent task:\n')
    for u,p,a in data:
        for k in 'LW':
            vs=idx[u][k]
            assert len(vs)in (0,2,3)and len(set(vs))==len(vs)and all(ok(u,b)and w[b]['db']==w[u]['db']for b in vs)
            panels[k].append((u,block(vs)+p,a))
        areas[len(hist[u])]+=1
    for k in [0,*SEEDS]:
        actions=ids if k==0 else [ids[i]for z in orders[k]for i in z]
        def exposure(kind):return Counter(block(idx[u][kind])for u in actions)
        assert exposure('L')==exposure('W')
        xx=[u for u in actions if hist[u]]
        log[str(k)]=dict(n=len(actions),used=len(xx),moved=sum(idx[u]['L']!=idx[u]['W']for u in actions),
         diff_members=sum(set(idx[u]['L'])!=set(idx[u]['W'])for u in actions),
         exposure=digest(sorted(exposure('L').items())),order=digest(orders[k])if k else None)
        for z in 'LW':
            log[str(k)][z]=dict(best=float(np.mean([max(sim(u,t)for t in idx[u][z])for u in xx])),
                mean=float(np.mean([sim(u,t)for u in xx for t in idx[u][z]])))
    assert log['0']['diff_members']>0 and log['0']['L']['mean']>=log['0']['W']['mean']
    return panels,dict(sizes={str(k):v for k,v in areas.items()},databases=len(by),counts=log,index=idx),orders
def total(ds,ix):return Counter(t for j in ix for t in ds[j][1])
def report(tr,panels,orders):
    p={k:tokenize(tr,rows)for k,rows in panels.items()}
    l,w=p['L'],p['W']
    assert all((u,y)==(v,z)for (u,x,y),(v,t,z)in zip(l,w))
    desc={}
    for k in [0,*SEEDS]:
        ix=list(range(len(l)))if k==0 else [j for step in orders[k]for j in step]
        a,b=total(l,ix),total(w,ix)
        assert a==b,(k,sum((a-b).values()),sum((b-a).values()))
        assert a!=b+Counter({min(a):1})
        desc[str(k)]=dict(inp=sum(a.values()),out=sum(len(l[i][2])for i in ix),freq=digest(sorted(a.items())),
         max_change=max(abs(len(l[i][1])-len(w[i][1]))for i in ix),
         different=sum(len(l[i][1])!=len(w[i][1])for i in ix))
    return p,dict(log=desc,ids=digest(p))
def main():
    assert not DOC.exists()
    p,doc,b=training();print('train',doc['sizes'],doc['databases'],doc['counts']['0'],flush=True)
    models={}
    for m in ('olmo7','zd'):
        _,models[m]=report(tok(m),p,b);print(m,models[m]['log']['0'],flush=True)
    print(write(DOC,dict(input=sources(),models=models,**doc)))
if __name__=='__main__':
    os.umask(0o077);main()
