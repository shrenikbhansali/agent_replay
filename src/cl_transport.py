"""Extract changes in a previous model's behavior, then replace the fallback with a new demonstration."""
from cl_delta import N,B,ROOT,sha,fp,roll,stream,DSETS,SEEDS
from cl_address import inspect_prompt,substitute,softmax
from collections import defaultdict,Counter
import numpy as np

ARMS=('transfer','cyclic','soft','filter','fixed','oracle')
REPLAY=2
AUG=6
R='ABC'
def schedule(ds,seed):
    # Feature generation consumes only the usual observed training texts, indices for pairing and actions.
    history=stream(ds,seed,'other',REPLAY)
    return history,donors(history,roll('transport',ds,seed))

def donors(history,rng):
    pool=defaultdict(list)
    new=[]
    for i,row in enumerate(history):
        if i%(B+REPLAY)>=B:continue
        pre,keys,vals,suf=inspect_prompt(row[0])
        service=pre.split('\nService: ',1)[1].split('\n',1)[0]
        role=suf.rsplit('\nCase: ',1)[1].split('. Route:',1)[0]
        if keys:
            pool[service].append((i,keys))
            continue
        if role!='live':continue
        if not pool[service]:
            new.append(dict(index=i,donor=-1,text=row[0],payload=[0]*4,order=list(range(4)),alphabet=list(range(3))))
            continue
        pos,selected=rng.choice(pool[service])
        assert pos<i and len(set(selected))==4
        val=[rng.randrange(3)for _ in range(4)]
        other=substitute((pre,selected,vals,suf),val)
        new.append(dict(index=i,donor=pos,text=other,payload=val,order=rng.sample(range(4),4),alphabet=rng.sample(range(3),3)))
    assert len(new)*B==len(history)*AUG//(B+REPLAY)*B
    for i,d in enumerate(new):assert d['index']//(B+REPLAY)==i//AUG
    return new

def design(n=4,c=3):
    # Row zero is a common reference, remaining rows isolate c−1 entries at a time.
    assert c>1
    m=np.zeros((1+(n+c-2)//(c-1),n),dtype=int)
    for j in range(n):m[1+j//(c-1),j]=1+j%(c-1)
    return m
def project(z):
    # Euclidean projection onto {x≥0, sum x≤1}.
    positive=np.maximum(z,0.)
    u=np.sort(z,axis=-1)[...,::-1]
    theta=((np.cumsum(u,axis=-1)-1)/np.arange(1,u.shape[-1]+1)).max(-1,keepdims=True)
    return np.maximum(positive-np.maximum(0.,theta),0.)
def allocate(data):
    order=np.array([x['order']for x in data])
    abc=np.array([x['alphabet']for x in data])
    positions=np.argsort(order,axis=1)
    # Assign the jth logical symbol to the actual slot order[j].
    logical=design()[None,:,:]
    slots=np.take_along_axis(logical,positions[:,None,:],2)
    return np.take_along_axis(abc[:,None,:],slots,2)
def invert(p,order,abc):
    # Undo symbol and position randomization before and after the differences.
    assert p.shape==(len(order),3,3)
    z=np.take_along_axis(p,abc[:,None,:],2)
    q=(z[:,1:,1:]-z[:,:1,1:]).reshape(-1,4)
    return np.take_along_axis(q,np.argsort(order,axis=-1),axis=1)
def readouts(data,history):
    m=allocate(data)
    a=np.array([d['payload']for d in data])
    cyc=(a[:,None,:]+np.arange(3)[None,:,None])%3
    out=dict(block=[],cyclic=[],blank=[])
    for j,d in enumerate(data):
        b=history[d['index']][0]
        out['blank'].append(b)
        parsed=inspect_prompt(d['text'])
        for name,z in [('block',m),('cyclic',cyc)]:
            out[name].extend([substitute(parsed,u)for u in z[j]]if d['donor']>=0 else [b]*3)
    assert out['cyclic'][::3]==[u['text']for u in data]
    return out

def unrotate(p):
    syms=(np.arange(3)[None,None,:]+np.arange(3)[None,:,None])%3
    return np.take_along_axis(p,syms,axis=2).mean(axis=1)
def apply(q,values):return (np.eye(3)[values]*q[...,None]).sum(-2)
def mix(u,fallback):
    return u+(1-u.sum(-1,keepdims=True))*fallback

def targets(data,history,p):
    y=np.array([history[x['index']][1]for x in data])
    default=np.eye(3)[y]
    valid=np.array([x['donor']>=0 for x in data])
    val,order,abc=[np.array([x[k]for x in data])for k in ('payload','order','alphabet')]
    raw=invert(p['block'],order,abc)
    q=project(raw)
    u=apply(q,val)
    v=unrotate(p['cyclic'])
    cy=v-v.min(-1,keepdims=True)
    t=p['cyclic'][:,0]
    yes=t.argmax(1)!=p['blank'].argmax(1)
    result=dict(transfer=mix(u,default),cyclic=mix(cy,default),soft=t.copy(),
                filter=np.where(yes[:,None],t,default),fixed=default.copy())
    for k,r in result.items():
        r[~valid]=default[~valid]
        assert np.isfinite(r).all()and np.abs(r.sum(-1)-1).max()<1e-7 and r.min()>-1e-9
    before=apply(q,allocate(data)[:,0])
    # Simplex projection of the nonnegative residual at fixed mass. This diagnostic uses only 3 calls.
    mass=(1-q.sum(-1,keepdims=True)).clip(0.,1.)
    b=p['block'][:,0]-before
    base=mass*project(b/mass.clip(1e-9))
    # Rounding can leave tiny deficits. Give all symbols the same offset.
    base+=(mass-base.sum(-1,keepdims=True))/3
    teacher=u+base
    assert abs(teacher.sum(-1)-1).max()<1e-7
    aux=dict(q=q,raw=raw,val=val,intercept=base,extrapolated=teacher,cy=cy,
             actual=t,valid=valid,changed=yes)
    return result,aux

def test_math():
    from itertools import product
    rng=np.random.default_rng(214)
    # Exact linear identification for every alphabet and slot count under the dimension bound.
    for a in range(2,9):
        for n in range(1,32):
            D=design(n,a)
            assert len(D)==1+(n+a-2)//(a-1)
            A=np.eye(a)[D].transpose(0,2,1)
            contrast=(A[1:]-A[0]).reshape(-1,n)
            assert np.linalg.matrix_rank(contrast)==n
            assert np.all(np.sort(contrast.reshape(-1,n),axis=0)[-1]==1)
    n=2048;data=[]
    y=rng.integers(3,size=n)
    v=rng.integers(3,size=(n,4))
    bank=[]
    for j in range(n):
        data.append(dict(index=j,donor=0,order=rng.permutation(4),alphabet=rng.permutation(3),payload=v[j]))
        bank.append(('',int(y[j])))
    m=allocate(data)
    prob=rng.dirichlet(np.ones(7),size=n)
    q,b=prob[:,:4],prob[:,4:]
    z=(v[:,None,:]+np.arange(3)[None,:,None])%3
    p=dict(block=b[:,None]+apply(q[:,None],m),cyclic=b[:,None]+apply(q[:,None],z),blank=rng.dirichlet(np.ones(3),size=n))
    t,a=targets(data,bank,p)
    assert np.abs(t['transfer']-mix(apply(q,v),np.eye(3)[y])).max()<1e-12
    assert np.abs(a['q']-q).max()<1e-12
    assert np.abs(a['extrapolated']-p['cyclic'][:,0]).max()<1e-12
    u=apply(q,v)
    assert np.abs(a['cy']-(u-u.min(-1,keepdims=True))).max()<1e-12
    assert np.abs(t['transfer']-t['cyclic']).max()>.05
    # Check KKT directly for arbitrary off-model responses.
    raw=rng.standard_normal((10000,4));h=project(raw)
    assert h.min()>=0 and h.sum(1).max()<=1+1e-12
    lam=(raw-h).max(-1,keepdims=True).clip(0)
    assert np.max(np.abs(lam*(1-h.sum(-1,keepdims=True))))<1e-10
    assert np.abs(h-(raw-lam).clip(0)).max()<1e-10
    print('exact inversion, ambiguity and projection verified')
def check(ds,s):
    log,data=schedule(ds,s)
    for x in data:
        orig=inspect_prompt(log[x['index']][0])
        after=inspect_prompt(x['text'])
        assert not orig[1]and orig[::3]==after[::3]
        if x['donor']<0:continue
        donor=inspect_prompt(log[x['donor']][0])
        assert orig[0]==donor[0] and after[1]==donor[1]and after[2]==x['payload']
    masked=[(x[0],(x[1]+1)%3,'','','')for x in log]
    assert donors(masked,roll('transport',ds,s))==data
    blocks=readouts(data,log)
    assert set(map(len,blocks.values()))=={len(data),3*len(data)}
    print(ds,s,fp(data),sum(x['donor']<0 for x in data))
if __name__=='__main__':
    test_math()
    for ds in DSETS:
        for s in SEEDS:check(ds,s)
    print('all checks complete')
