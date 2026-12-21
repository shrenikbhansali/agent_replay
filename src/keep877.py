"""Reconstruct a success-only log after two independent display choices."""
import sys,os,sqlite3,collections,itertools,json,csv,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'results/program'
DOC=ROOT/'notes/877_pre.md'
K=10000
ORDERS={'835':'123','843':'123','A':'123','O':'123','T':'123','868':'12345'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,src):
    f=p/'cases.csv';c=p/'checked.json'
    assert sha(f)==json.loads(c.read_bytes())['files']['cases']
    src[str(c.relative_to(ROOT))]=sha(c)
    with f.open()as u:yield from csv.DictReader(u)
def entries(d,m,orders,src):
    # order, arm, skill, arrival status, observed unit, cluster, bootstrap stratum, association, success cells
    if d in ('835','843'):
        assert orders=='123'
        p=BASE/d/('olmo'+m)/orders
        ht={}
        for x in read(p,src):
            if x['pair']=='-1':continue
            i=(x['policy'],x['api'],x['key'],(x['start'],x['pair']),int(x['sign']))
            v=ht.setdefault(i,{})
            assert x['view']not in v
            v[x['view']]=int(x['joint'])
        assert len(ht)==7*576
        for (a,b,c,g,r),v in ht.items():
            assert r in (1,-1)if a!='B'else r==0
            yield a[-1],a[0],b,'earlier',c,g,g[0],r,[v[u]for u in 'DFRL']
    elif d in ('A','O','T'):
        for o in orders:
            ht={}
            for x in read(BASE/'858'/(d+m)/o,src):
                if x['release']!='6':continue
                a,b=x['arm']
                i=(a,x['family'],x['case'],x['room'],int(x['incoming']))
                v=ht.setdefault(i,{})
                assert b+'D' not in v
                for t in 'DR':
                    assert b+t not in v
                    v[b+t]=int(x[t+'_win'])
            assert len(ht)==5*504
            for (a,b,c,g,q),v in ht.items():
                sign=(2*q-1)*(1 if a in 'XP'else -1 if a in 'YQ'else 0)
                yield o,a,b,'incoming'if q else'earlier',c,g,'all',sign,[v[u]for u in ('FD','LD','FR','LR')]
    elif d=='868':
        import measure868 as survey
        p=BASE/d/('olmo'+m)/orders/'checked.json'
        data,meta,proof,_,_=survey.read('olmo'+m,orders)
        assert proof==json.loads(p.read_bytes())['checks']
        src[str(p.relative_to(ROOT))]=sha(p)
        for k,arr in data.items():
            x=meta[k]
            if x['release']!=8:continue
            assert arr.shape==(20,len(survey.METRICS))
            for j,a in enumerate('BXYPQ'):
                q=x['incoming'];r=(2*q-1)*(1 if a in 'XP'else -1 if a in 'YQ'else 0)
                yield x['order'],a,x['service'],'incoming'if q else'earlier',x['decision'],x['dialogue'],x['service'],r,arr[j*4+np.array([0,2,1,3]),0].tolist()
    else:raise KeyError(d)
def quantities(z,s):
    a,b,c,e=np.asarray(z,float).T
    assert np.all(np.array([a,b,c,e])>=0)
    n=a+b+c+e
    u=np.maximum(n,1.)
    signed=s*(a+e-b-c)/2
    product=2*s*(a*e-b*c)/u
    minimum=np.where(s==1,abs(a-e),abs(b-c))
    observed=signed+.5*n
    assert np.all(minimum<=observed+1e-9)
    return np.stack([n,signed,product,minimum-n/2,abs(product)],axis=1)
def selftest():
    for y in itertools.product(range(4),repeat=4):
        n=sum(y)
        if not n:continue
        for s in (-1,1):
            a,b,c,e=y
            q=quantities([y],np.array([s]))[0]/n
            want=(a+e)/n if s==1 else (b+c)/n
            assert np.isclose(q[1],want-.5)
            # Compute the independent product measure by an explicit double draw.
            u=[(j%2,j//2)for j,k in enumerate(y)for _ in range(k)]
            p=sum(((x[0]==z[1])==(s==1))for x,z in itertools.product(u,repeat=2))/(n*n)
            assert np.isclose(q[2],want-p)
            feasible=[]
            for w in range(n+1):
                # w is the proposed doubly assisted count, row and column totals fixed
                l=b+e-w;r=c+e-w;j=n-(w+l+r)
                if min(j,l,r)>=0:feasible.append(((w+j)if s==1 else(l+r))/n-.5)
            assert np.isclose(q[3],min(feasible))
    print('verified 510 joint distributions',flush=True)
def bootstrap(records):
    strata={}
    for o,a,b,h,c,g,u,r,y in records:
        assert strata.setdefault(g,u)==u
    groups=sorted(strata);pos={g:i for i,g in enumerate(groups)}
    rng=np.random.default_rng(4877)
    W=np.ones((K+1,len(groups)))
    for f in sorted(set(strata.values())):
        ids=[pos[k]for k in groups if strata[k]==f]
        W[1:,ids]=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=K)
    return pos,W
def stats(rows,part,history,boot):
    pos,w=boot
    z=np.asarray([r[-1]for r in rows],dtype=float)
    s=np.asarray([r[-2]for r in rows],dtype=int)
    assert set(np.unique(z))<={0.,1.}
    assert set(s)==({0}if history=='B'else {-1,1})
    if history=='B':s[:]=1
    p=quantities(z,s);n=p[:,0];total=n.sum()
    group=np.array([pos[r[5]]for r in rows])
    v=w@np.stack([np.bincount(group,weights=j,minlength=w.shape[1])for j in p.T],-1)
    assert np.allclose(v[0],p.sum(0))
    weights=v[:,0]
    assert np.mean(weights>0)>.98
    resample=v[weights>0]/weights[weights>0,None]
    assert np.allclose(resample[0],p.sum(0)/total)
    # Collapse requests only for the coarser conditional estimand.
    by=collections.defaultdict(list)
    for i,(o,a,b,*_)in enumerate(rows):by[o,a,b].append(i)
    assert all(len(set(s[idx]))==1 for idx in by.values())
    cells=np.array([z[idx].sum(0)for idx in by.values()])
    sign=np.array([s[idx[0]]for idx in by.values()])
    coarse=quantities(cells,sign).sum(0)/total
    assert np.allclose(coarse[:2],resample[0,:2])
    info=dict(part=part,history=history,requests=len({r[4]for r in rows}),rows=len(rows),accepted=int(total),keep=total/(4*len(rows)),
              coverage=(n>0).mean(),clusters=len(set(group)),samples=len(resample)-1)
    info.update({'n'+str(j):int((n==j).sum())for j in range(5)})
    signed=history!='B'
    for j,label in enumerate(['raw','independent','floor','absolute'],1):
        value=resample[:,j]
        lo,hi=np.quantile(value[1:],[.025,.975])
        for suffix,x in zip(['','_lo','_hi','_group'],[value[0],lo,hi,coarse[j]]):info[label+suffix]=x if signed or j==4 else ''
    info['irreducible']=max(0,resample[0,3])/resample[0,1]if signed and resample[0,1]>0 else ''
    return info
def run(name):
    d,m,oset=name.split('-');assert oset in ('1',ORDERS[d])and m in ('7','1')
    src={};records=list(entries(d,m,oset,src));boot=bootstrap(records)
    api=d in ('835','843')
    n=576 if api else 520 if d=='868'else 504
    assert len(records)==n*(7 if api else len(oset)*5)
    assert len(boot[0])==(18 if api else 256 if d=='868'else 55)
    assert len({x[4]for x in records})==n
    assert len({(x[0],x[1],x[4])for x in records})==len(records)
    data=[]
    for p in (['earlier']if api else['earlier','incoming','all']):
        for h in (['XY','B']if api else['XY','PQ','B']):
            rows=[r for r in records if r[1]in h and(p=='all'or p==r[3])]
            data.append(stats(rows,p,h,boot))
    dest=BASE/'877'/name
    dest.mkdir(parents=True,exist_ok=False)
    path=dest/'effects.csv'
    with path.open('x')as out:
        writer=csv.DictWriter(out,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    cert=dict(job=os.environ['SLURM_JOB_ID'],files=src,plan=sha(DOC),code=sha(Path(__file__)),effects=sha(path))
    lock=dest/'checked.json'
    with lock.open('x')as f:json.dump(cert,f,sort_keys=True)
    print('verified',name,sha(lock),flush=True)
if __name__=='__main__':
    os.umask(0o077);selftest()
    for k in sys.argv[1:]:run(k)
