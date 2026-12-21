"""One order per revision using only the two successful archives and public solver traces."""
from replay448 import *
from scipy.optimize import minimize
from scipy.special import expit
def source2(s,k):return OUT/f'stage2_{s}_{k}.json'
def ordered(s,k):return OUT/f'ranked{s}_{k}.json'
def hash2(s,k):
    return dict(second=sha(source2(s,k)),models={c:sha(location(opts(s,c,k)))for c in ARMS},
        code={p:sha(ROOT/'src'/f'{p}.py')for p in ('rank448','replay448','querybasis','streams','board448')})
def read2(s,k,b):
    r=read(source2(s,k))
    assert set(r)=={'source','wins'}and r['source']['start']==b.proof
    assert r['source']['students']==hash2(s,k)['models']
    assert set(r['wins'])==set(CELLS)
    for v,U in r['wins'].items():
        assert not set(U)&set(b.A) and len(set(U))==len(U)and set(U)<=set(b.U)
    return r['wins']
def logit(X,y):
    def val(w):
        z=X@w
        return np.sum(np.logaddexp(0.,z)-z*y)+.5*(w@w),X.T@(expit(z)-y)+w
    opt=minimize(val,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True,options=dict(maxiter=480,ftol=1.e-14,gtol=1.e-7))
    assert np.isfinite(opt.x).all()and np.abs(opt.jac).max()<.005
    return opt.x
def tie(u):return hashed('448|tie|'+u)
def fixed(margin):return sorted(margin,key=lambda u:(-margin[u],tie(u)))
def learn(b,r,c,h,first,other,B):
    types,ans=choose(b,r,c,h)
    A=set(b.A);W=set(B);M=[i for i,u in enumerate(b.ids)if types[u]=='disagree']
    assert not W&A and all(ans[u]is not None for u in W)
    if not M:return dict(n=0,a=0,b=0,w=[],tests={},margin={},order=[])
    ids=[b.ids[i]for i in M]
    i0=[b.t['choice'][u]for u in ids];i1=[r['policies'][c]['choose'][h][i]for i in M]
    assert min(i0)>=0 and min(i1)>=0
    x0=first.z[M,i0];x1=other.z[M,i1]
    X=np.column_stack([np.ones(len(ids)),x0,x1,x1-x0])
    Q=np.array([u in A or u in W for u in ids],bool)
    yy=np.array([u in W for u in ids],int)
    w=logit(X[Q],yy[Q])
    g={u:round(float(sc),9)for u,sc in zip(ids,X@w)}
    tr=set(b.U);test=set(b.T)
    a={u:g[u]for u in ids if u in tr and u not in A and u not in W}
    d={u:g[u]for u in ids if u in test}
    assert len(a)+len(d)+int(Q.sum())==len(ids)
    return dict(n=len(ids),a=int(sum(Q)-sum(yy)),b=int(sum(yy)),w=w.tolist(),tests=d,margin=a,order=fixed(a))
def allranks(s,k):
    b=load(s,k);z=read2(s,k,b)
    first=features(b.e,b.ids,b.t['panel']);out={}
    for v in ARMS:
        a=opts(s,v,k);r=verified(a,b)
        for c in 'MH':
            other,h0=panel(b,r['body'],c)
            assert h0['choose']==r['policies'][c]['choose']
            for h in 'SV':
                key=v+c+h
                t=learn(b,r,c,h,first,other,z[key])
                out[key]=t
                print('registered',s,k,key,t['a'],t['b'],len(t['margin']),len(t['tests']),flush=True)
        del r
    return dict(inputs=hash2(s,k),agents=out)
def run(s,k):
    k=int(k);assert not ordered(s,k).exists()
    print('closed',s,k,write(ordered(s,k),allranks(s,k)),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
