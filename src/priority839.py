"""Freeze E5 ranks and budgeted display decisions. Reads no question outcomes."""
import sqlite3,sys,os,collections,time,itertools
import hold811 as bank
from hold811 import ROOT,Path,hx,sha,put,load,orig,np,normal,encode
OUT=ROOT/'results/program/839'
PLAN=ROOT/'notes/839_pre.md'
TIMES=('before','after')
PHASES=('random','early','late')
ORDERS=('uniform','similar','distant','margin','ambiguous','young','either','ranked','old')
def pins():
    g=bank.pins()
    for p in (PLAN,Path(__file__),Path(bank.__file__)):
        g['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return g
def order(item):
    y,z=item['recent'];u,v=item['score'];d=u-v
    assert y in (0,1) and z in (0,1) and 0<=d<=2.
    return (0,u,-u,d,-d,y,max(y,z),(y,u),1-y)
def counts(keys):
    groups=collections.defaultdict(list)
    for i,k in enumerate(keys):groups[k].append(i)
    start=0;first=np.full(len(keys),-1,dtype=int);mass=first.copy()
    for k in sorted(groups,reverse=True):
        ids=groups[k]
        first[ids]=start;mass[ids]=len(ids);start+=len(ids)
    assert start==len(keys) and (mass>0).all()and(first>=0).all()
    return first,mass
def probabilities(keys,quotas):
    n=len(keys)
    start,mass=counts(keys)
    quotas=np.array(quotas,dtype=int)
    p=np.clip((quotas[:,None]-start)/mass,0,1)
    assert np.allclose(p.sum(1),quotas)
    if (np.diff(quotas)>=0).all():assert (np.diff(p,axis=0)>=-1e-12).all()
    return p
def test():
    for keys in [[0,0,0,0],[1,0,1,0,1],[2,3,1,3,4],[(1,1),(2,0),(1,1),(1,2)]]:
        n=len(keys);ref=np.zeros((n+1,n))
        for perm in itertools.permutations(range(n)):
            # Python's stable sort randomizes ties after the permutation of indices.
            order1=sorted(perm,key=keys.__getitem__,reverse=True)
            for j,i in enumerate(order1):ref[j+1:,i]+=1
        ref/=ref[-1]
        assert np.allclose(ref,probabilities(keys,range(n+1)))
    print('ties passed',flush=True)
def collect():
    # Same encodings as the sealed ranking. No cross-query statistics.
    frozen,receipt=encode.read()
    qvec,docs,fees=bank.vectors()
    data={}
    for j in range(1,4):
        mem={x['key']:x for x in orig.memory(j)}
        requests={x['key']:x['q']for x in orig.queries(j-1)if x['key']not in mem}
        assert len(requests)==(400,592,800)[j-1]
        idx=sorted(mem);assert all(x['at']<=j for x in mem.values())
        matrix=np.stack([docs[k]for k in idx]);rows={}
        for k,q in sorted(requests.items()):
            raw=matrix@qvec[k];sim=dict(zip(idx,raw,strict=True))
            best=sorted(idx,key=lambda z:(-sim[z],z))[:2]
            assert best==frozen[j][k]['E'] and k not in mem
            assert all(normal(q)!=normal(mem[x]['q'])for x in best)
            rows[k]=dict(keys=best,score=[float(sim[x])for x in best],recent=[int(mem[x]['at']==j)for x in best])
        data[str(j+1)]=rows
    return data,fees,receipt
def matrix(rows):
    keys=sorted(rows);n=len(keys)
    assert n%16==0
    arrays={name:probabilities(labels,np.arange(17)*(n//16))
            for name,labels in zip(ORDERS,zip(*(order(rows[k])for k in keys),strict=True),strict=True)}
    near=np.array([rows[k]['recent'][0]for k in keys],dtype=float)
    for a in arrays.values():
        assert a.shape==(17,n)and not a[0].any()and a[-1].all()
    assert np.allclose(arrays['uniform'],np.arange(17)[:,None]/16)
    assert np.allclose(arrays['old'],1-arrays['young'][::-1])
    for x in ('young','ranked'):
        a=arrays[x]
        for v in a:
            assert max(v[near==0])==0 or min(v[near==1])==1
    return keys,arrays,near
def budgets(num,phase):
    assert 0<=num<=16 and phase in PHASES
    if phase=='random':return (num,num)
    p=min(2*num,16),max(0,2*num-16)
    return p if phase=='early'else p[::-1]
def plans(rows):
    keys,arrays,near=matrix(rows);n=len(keys)
    names=[];values=[]
    for num,phase,name in itertools.product(range(17),PHASES,ORDERS):
        take=arrays[name][list(budgets(num,phase))]
        assert take.shape==(2,n) and abs(take.sum()-2*n*num/16)<1e-8
        search=take if name=='uniform' else np.where((take.mean(axis=1)>0)[:,None],1.,0.)+np.zeros_like(take)
        names.append((num,phase,name));values.append(np.stack([take,search],axis=2))
    for name in ('online','matched'):
        a=near if name=='online'else np.full_like(near,near.mean())
        take=np.stack((a,np.zeros_like(a)))
        search=take if name=='matched'else np.stack([np.ones_like(a),np.zeros_like(a)])
        names.append((-1,'early',name));values.append(np.stack([take,search],axis=2))
    arr=np.asarray(values)
    assert (arr[:,:,:,0]<=arr[:,:,:,1]).all()
    return keys,names,arr
def check(data):
    stamp={}
    assert sorted(data)==['2','3','4']
    for j,rows in sorted(data.items()):
        keys,names,x=plans(rows);n=len(keys)
        assert n==(400,592,800)[int(j)-2]
        stamp[j]=dict(rows=n,tag=hx([keys,names]),forms=len(names),hash=__import__('hashlib').sha256(x.tobytes()).hexdigest(),
                      young=sum(r['recent'][0]for r in rows.values()))
    return stamp
def read():
    p=OUT/'sealed.json';s=load(p)
    assert s['pins']==pins() and s['ranks']==sha(encode.OUT/'sealed.json')
    assert s['data']==sha(OUT/'rows.json')
    a=load(OUT/'rows.json')
    assert s['matrix']==check(a)
    return a,sha(p)
if __name__=='__main__':
    os.umask(0o077)
    sig=pins();test();rows,fees,receipt=collect();z=check(rows)
    assert sig==pins()
    OUT.mkdir(exist_ok=False,parents=True)
    print(z,flush=True)
    print(put(OUT/'sealed.json',dict(job=os.environ['SLURM_JOB_ID'],pins=sig,matrix=z,fees=fees,
                      ranks=receipt,data=put(OUT/'rows.json',rows))))
    print('verified',read()[1])

