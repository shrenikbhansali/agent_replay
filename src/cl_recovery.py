"""Readouts for a trained decoder with no access to other checkpoints at inference."""
from cl_delta import *
from cl_address import inspect_prompt,substitute,DESIGN,find,softmax,load
from itertools import product
import math
Q=256
H=1024
TASKS=('warm','empty','other')
FULL=(*TASKS,'none','mixed',*('sched'+str(t)for t in range(5)))
PRIMARY='inv3'
def source(ds,m,s,task):
    if task in TASKS or task=='none':
        h='other'if task=='none'else task
        return find(ds,m,s,h,0 if task in ('none','warm')else B)
    pat=f'pair_{ds}_{m}_{s}_mixed' if task=='mixed' else f'calendar_{ds}_{m}_{s}_other_{int(task[-1])}'
    path,=ROOT.glob('runs/'+pat+'_*/complete.json')
    return path.parent

def negative(ds,s,c):
    d=data(ds,s,c,'test')
    roll(ds,s,c,'test').shuffle(d)
    v=d[H:H+Q];assert len(v)==Q
    rng=roll('cal',ds,s,c)
    test=[(x[0],prompt(x,'live',worlds(x,rng)['other']))for x in v]
    e=training(ds,s,'other' if c=='new' else 'warm')
    pool=[(y[2],y[0])for y in e if y[-2:]==('live','other')]
    rng.shuffle(pool)
    assert len(pool)>=Q
    return test+pool[:Q]
def unlist(t):
    a,_,_,b=inspect_prompt(t)
    return substitute((a,[],[],b),[])
def inputs(ds,s,c):
    rows=probes(ds,s,c)
    uids=[u[2]for u in rows[::5]]
    cal=negative(ds,s,c)
    disjoint=[j for j,_ in cal[:Q]]
    assert len(set(disjoint))==Q and not set(uids).intersection(disjoint)and len(set(uids))==H
    active=[v[0]for v in rows if v[-1]in ('listed','change','other')]
    assert len(active)==3*H
    for text,base in zip(active[::3],rows[::5]):assert unlist(text)==base[0]
    live=active+[v for j,v in cal]
    # Name lists can be read once for fixed keys. Index by the value-masked input.
    canonical={}
    which=[];values=[]
    for t in live:
        x=inspect_prompt(t)
        assert len(x[2])==4 and substitute(x,x[2])==t
        key=substitute(x,[0]*4)
        which.append(canonical.setdefault(key,len(canonical)))
        values.append(x[2])
    which=np.array(which)
    assert np.array_equal(which[:3*H:3],which[1:3*H:3])
    return dict(ids=uids+list(j for j,_ in cal),active=live,masked=list(canonical),mapping=which,values=np.array(values,dtype=np.int8),
                calibration=[v for _,t in cal for v in (unlist(t),t)])
def inventory(info):
    return dict(ids=fp(info['ids']),active=fp(info['active']),masked=fp(info['masked']),
                mapping=fp(info['mapping'].tolist()),values=fp(info['values'].tolist()),calibration=fp(info['calibration']))

def center(z):return z-z.mean(-1,keepdims=True)
def basis(k):
    mat=DESIGN[k]
    return (np.eye(3)[mat]-1/3).transpose(0,2,1).reshape(-1,4)
def estimate(k,z):
    z=center(z.astype(np.float64))
    mat=basis(k)
    assert z.shape[1:]==(len(DESIGN[k]),3)
    assert np.allclose(mat.reshape(-1,3,4).sum(0),0.)
    return z.reshape(len(z),-1)@np.linalg.pinv(mat).T
def difference(z):
    # A rotation sends output j to j+1. Invert I - rotation on the zero-sum subspace.
    d=center(z[:,0]-z[:,1])
    return (2*d+np.roll(d,1,axis=1))/3
def combine(z):
    return np.mean([np.roll(center(z[:,j]),-j,axis=1)for j in range(3)],axis=0)
def threshold(score,alpha=.1):
    assert 0<=alpha<=1 and len(score)>0 and np.isfinite(score).all()
    j=math.ceil((len(score)+1)*(1-alpha))
    return np.sort(score)[j-1]if 0<j<=len(score)else -np.inf if j==0 else np.inf
def gap(score):
    z=np.sort(score,axis=-1)
    return z[:,-1]-z[:,-2]

def verify():
    rng=np.random.default_rng(144)
    n=5000
    w=rng.normal(size=(n,4))
    b=10*rng.normal(size=(n,1,3))
    for kind in ('code3','code9'):
        a=basis(kind);gram=a.T@a
        val=np.linalg.eigvalsh(gram)
        assert np.allclose(val,[1,1,3,3]if kind=='code3'else [6]*4)
        z=b+(w@a.T).reshape(n,-1,3)+rng.normal(size=(n,len(a)//3,1))*10
        recovered=estimate(kind,z)
        worst=np.max(np.abs(recovered-w))
        assert worst<1e-10
        print('exact logit recovery',kind,val,worst,flush=True)
    a=center(rng.normal(size=(n,3)))
    z=np.stack([np.roll(a,j,axis=1)for j in range(3)],axis=1)+b+rng.normal(size=(n,3,1))
    assert np.allclose(difference(z),a) and np.allclose(combine(z),a)
    for rate in [.0,.05,.1,.2,1.]:
        for cases in [np.arange(Q+1),rng.integers(-1,9,Q+1)]:
            k=sum(cases[i]>threshold(np.delete(cases,i),rate)for i in range(Q+1))
            assert k<=rate*(Q+1)
            print('rate',rate,'count',k)
    for ds,s,c in product(DSETS,SEEDS,COHORTS):
        info=inputs(ds,s,c)
        assert len(info['calibration'])==Q*4
        assert all(inspect_prompt(t)[1]for t in info['masked'])
        for j,t in enumerate(info['active']):
            key=info['masked'][info['mapping'][j]]
            assert substitute(inspect_prompt(key),info['values'][j])==t
        print(ds,s,c,len(info['masked']),inventory(info)['calibration'],flush=True)
    print('all designs verified')
if __name__=='__main__':verify()
