"""Study 238. Independent evaluation of a pending request on a previously unseen schema."""
from schema_public import read,public,OUT,htxt
from skill_search import dumpcsv,load,sha,ROOT
from lesson_cycle import softmax,polar,pos,probability
from functools import lru_cache
from collections import Counter
import numpy as np,re,sys
from difflib import SequenceMatcher

def scores(m,kind='fields'):
    f,=(ROOT/'runs').glob(f'schema238_{m}_{kind}_*/complete.json')
    c=load(f)
    dst=f.parent
    assert c['model']==m and c['kind']==kind and c['source']==sha(public(kind))
    assert c['results']==sha(dst/'values.npz')and c['count']['steps']==0
    z=dict(np.load(dst/'values.npz'))
    assert c['n']==sum(v.size for v in z.values())
    return {k:v.mean(0).astype(float)for k,v in z.items()}
def tokenize(x):
    words=re.findall('[a-z0-9]+',x.lower())
    return {u[:-3]+'y'if u.endswith('ies')else u.removesuffix('s')for u in words}
def lexical(x,y):
    a,b=tokenize(x),tokenize(y)
    f=2*len(a&b)/max(1,len(a)+len(b))
    ratio=SequenceMatcher(None,x.lower(),y.lower(),autojunk=False).ratio()
    return 5.*f+2.*ratio+2.*(x==y)
def lexgrid(tasks,actions):return np.array([[lexical(x,y)for y in actions]for x in tasks])
def actual(rec,schema):
    assert rec['actions']==schema['names']
    y=np.array([[x in k for k in schema['fields']]for x in rec['tasks']],bool)
    assert y.any(1).all()
    return y
def reorder(x,r):return x[:,r]
def tie(db,n,seed=238):
    rng=np.random.default_rng(int(htxt(db+str(seed))[:12],16))
    return rng.permutation(n)
def location(rank,i):
    return np.take_along_axis(rank,i[:,None],axis=-1)[:,0]

def unique_eval(z,y,db):
    """Evaluate all *ordered* pairs. Training never gets y. Marginals are over uniform starts."""
    single=y.sum(1)==1
    y=y[single];zz=z[single]
    k,n=y.shape
    if n<3 or k<2:return
    perm=tie(db,n)
    zz=zz[:,perm];y=y[:,perm]
    loc=np.argmax(y,axis=1)
    left,right=np.where(~np.eye(k,dtype=bool))
    a,b=loc[left],loc[right]
    p=softmax(zz)
    pi,area=polar(p[left],p[right])
    # If the model assigns zero value to both orientations, toss a fair coin.
    u=.5+.5*(a==b)
    plus=np.where(area>1e-12,probability(pi,a,b),u)
    minus=np.where(area>1e-12,probability(pi[:,::-1],a,b),u)
    assert abs(plus+minus-2*u).max()<1e-12
    oracle=np.where(a==b,1.,(n-1)/n)
    greedy=pos(np.argsort(-zz,axis=1,kind='stable'))
    current=greedy[left]
    waiting=greedy[right]
    ag=location(current,a); bg=location(current,b)
    aw=location(waiting,a); bw=location(waiting,b)
    raw=location(greedy,loc)
    # Future transfer to a remembered location saves a separate lookup. Include first fallback probes.
    # For singleton tasks a single item prior, q, induces a fixed order of new probes after removing misses.
    # One additional call always suffices if all higher-ranked items are already in the exposed prefix.
    rank=pos(pi)
    i=location(rank,a)
    j=location(rank,b)
    dxb=(i-j)%n
    higher=waiting<bw[:,None]
    def nextcall(shift):
        dj=shift*(i[:,None]-rank)%n
        more=np.where(higher,dj,0).max(1)
        # Already covered, or all remaining higher-scored items have been ruled out.
        return 1.-np.minimum(more,(shift*dxb)%n)/n
    ep=nextcall(1);em=nextcall(-1)
    more=np.where(higher,current,-1).max(1)
    eg=(bg<=ag)|(more<=ag)
    coin=(ep+em)*.5
    ep=np.where(area>1e-12,ep,coin);em=np.where(area>1e-12,em,coin)
    for group,cond in [('all',np.ones(len(left),bool)),('different',a!=b),('same',a==b)]:
        if not cond.any():continue
        def o(x):return float(np.mean(x[cond]))
        yield dict(db=db,n=n,goals=k,rows=len(left),group=group,pairs=int(cond.sum()),first=float((raw==0).mean()),
              current_cost=(n+1)*.5,greedy_cost=o(ag+1),futurefirst_cost=o(aw+1),
              uniform=o(u),greedy=o(bg<=ag),futurefirst=o(bw<=aw),
              plus=o(plus),minus=o(minus),gain=o(plus-u),gap=o(plus-minus),bound=o(oracle),
              greedy_one=o(eg),mix_one=o(coin),plus_one=o(ep),minus_one=o(em),gain_one=o(ep-coin),
              predicted_gap=o(area),zero=o(area<=1e-12))

def summary(rows,keys=None,groupkeys=('arm','group'),cell='db',seed=238):
    rng=np.random.default_rng(seed)
    ids=list(dict.fromkeys(tuple(row[k]for k in groupkeys)for row in rows))
    if keys is None:keys=[k for k in rows[0]if k not in (*groupkeys,cell,'pairs','goals','rows')]
    for g in ids:
        vals=[r for r in rows if tuple(r[k]for k in groupkeys)==g]
        assert len({r[cell]for r in vals})==len(vals)
        x=np.array([[r[k]for k in keys]for r in vals],float)
        w=rng.multinomial(len(x),[1./len(x)]*len(x),size=5000)
        ci=np.quantile(w@x/len(x),[.025,.975],axis=0)
        base=dict(zip(groupkeys,g))
        base.update(units=len(x),pairs=sum(r['pairs']for r in vals))
        for j,k in enumerate(keys):yield dict(**base,metric=k,mean=x[:,j].mean(),lo=ci[0,j],hi=ci[1,j])
def run(models):
    requests,schemas=read('fields'),read('catalog')
    rows=[]
    for m in models:
        z=scores(m)if m!='lex'else {}
        for db,x in requests.items():
            if len(x['actions'])<3:continue
            v=lexgrid(x['tasks'],x['actions'])if m=='lex'else z[db]
            y=actual(x,schemas[db])
            assert y.shape==v.shape
            rows.extend(dict(arm=m,**r)for r in unique_eval(v,y,db))
    out=list(summary(rows))
    for r in out:
        if r['group']=='all' and r['metric']in ('first','uniform','greedy','plus','minus','gain','gain_one','bound','greedy_cost','current_cost'):
            print(r['arm'],r['metric'],r['units'],r['pairs'],*(round(r[k],5) for k in ('mean','lo','hi')))
    tag='_'.join(models)
    dumpcsv(OUT/f'single238_{tag}_schemas.csv',rows)
    dumpcsv(OUT/f'single238_{tag}_stats.csv',out)
if __name__=='__main__':run(sys.argv[1:] or ['lex','olmo1','olmo7','olmo13'])
