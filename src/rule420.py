"""Choose one executable graph using old commitments only. Pure inference until the private grade."""
from check420 import ROOT,HERE,read,write,sha,NS,load,checked,target
from work420 import tools,normalize
from retune import fit,deploy,possibilities
from functools import lru_cache
import sys,numpy as np,collections,re
GROUPS=('DMX','DMG','DAB','MCE','DCE','MAB','DMA','DMC')
def dest(s,k):return HERE/f'rule_{s}_{k}.json'
def sources(s,k):
    return {p.name:sha(p)for p in [target(s,k)]+[ROOT/'src'/(f+'.py')for f in
        ('rule420','check420','retune','versiontests')]}
@lru_cache(maxsize=10000)
def tokens(s):return frozenset(normalize(s).split())-{'the','a','to','or','with','for','and','by','in','of','is','that','i','from','this'}
@lru_cache(maxsize=50000)
def edges(sig):
    return frozenset(tuple(z.split(' -> '))for z in sig.splitlines())if sig else frozenset()
@lru_cache(maxsize=50000)
def nodes(sig):return frozenset(k for pair in edges(sig)for k in pair)
def feats(r,items):
    q=tokens(r['q']);n=r['n'];area=r['area'];menu=r['menu']
    req=dict(A=int(area=='h'),size=n/4,short=int(n<=2),long=int(n>4),length=len(q)/30)
    flags=[1.,*req.values()]
    graphs=[t[0]for t in items];v=sum(g is not None for g in graphs)
    z=[]
    for j,(g,inp,out,end)in enumerate(items):
        if g is None:
            z.append(None);continue
        others=[b for k,b in enumerate(graphs)if k!=j]
        E=edges(g);N=nodes(g);ts=tools(area)
        exact=sum(g==b for b in others);same=sum(N==nodes(b)for b in others)
        common=[sum(len(P(g)&P(b))/len(P(g))for b in others)for P in (edges,nodes)]
        lexical=[]
        for text in (lambda k:k,lambda k:ts[k]['desc']):
            L={k:len(q&tokens(text(k)))/max(1.,len(tokens(text(k)))**.5)for k in menu}
            hits=[L[k]for k in sorted(N)];rest=[L[k]for k in menu if k not in N]
            lexical.extend([np.mean(hits),np.mean(rest),min(hits),max(rest),sum(z>0 for z in hits)/n])
        d0=collections.Counter(k for k,l in E);d1=collections.Counter(l for k,l in E)
        graph=[(n-len(d0))/n,(n-len(d1))/n,max(d0.values())/n,max(d1.values())/n,
            sum(menu.index(k)<menu.index(l)for k,l in E)/(n-1)]
        support=[exact,same,*common,v/3,out/50]+lexical+graph
        # Shared coefficients plus independent slot preferences and domain effects.
        vals=flags+support+[r*req['A']for r in support]+[float(j==i)*t for i in range(3)for t in flags+support[:4]]
        z.append(vals)
    return z
def prepare(p,body,v,g):
    ids=p['probe']+p['dev'];n=len(p['probe']);actions=[v+'.'+t for t in g]
    ex=[];feat=[];ii=[];jj=[]
    for i,u in enumerate(ids):
        choices=[body[l][u]for l in actions]
        names=[t[0]for t in choices]+[p['feedback'][u][0]if i<n else None]
        rank={}
        ex.append([rank.setdefault(t,len(rank))if t is not None else -1 for t in names])
        for j,h in enumerate(feats(p['work'][u],choices)):
            if h is not None:ii.append(i);jj.append(j);feat.append(h)
    x=np.zeros((len(ids),3,len(feat[0])))
    x[ii,jj]=np.asarray(feat)*.5
    a=np.repeat(np.array(ex)[:,None,:],2,1)
    t=possibilities(a[:n],[p['feedback'][u][1]for u in p['probe']])
    y=a[:,:,:-1];val=y[:,0]>=0
    eq=(y[:,:,:,None]==y[:,:,None,:])&val[:,None,:,None]
    assert np.array_equal(eq[:n],t.eq)and np.array_equal(val[:n],t.valid)
    return NS(x=x,z=x,g=y,valid=val,eq=eq,n=n,t=t,v=v,tag=actions)
def choose(p,body):
    result={}
    for v in 'DM':
        for g in GROUPS:
            b=prepare(p,body,v,g)
            fits={key:fit(b,key)for key in ('set','known')}
            fits.update(vote=dict(rule='vote012'),first=dict(rule='first012'))
            selected={key:deploy(b,key,h).tolist()for key,h in fits.items()}
            assert all(np.array_equal(b.valid[np.arange(len(x)),x],b.valid.any(1))for x in selected.values())
            result[v+'_'+g]=dict(fits=fits,choices=selected,keys=b.tag)
    return result
def run(s,k):
    k=int(k);p=load();z=checked(s,k)
    r=choose(p,z['body'])
    print('frozen',s,k,write(dest(s,k),dict(sources=sources(s,k),panels=r)))
if __name__=='__main__':run(*sys.argv[1:])
