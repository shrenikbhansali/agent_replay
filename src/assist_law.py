"""Design uncertainty of 118. No new calls. Samples produced by
conditional exchangeability after the independent census is complete.
Bounded-size CPU blocks. Save paired Monte Carlo standard errors.
"""
import sys,time,math,ctypes
import numpy as np
from news import N,ROOT,RULES,COMMIT,RESULT,load,digest,ident
import stats_io as io
from news_law import table
from assist_features import get_features,OUT
import stopped_audit as st
from cohort_law import states

D=7
BLOCK=4096
CUT=1.e-10
MODES=['raw','key','ols','wls','wls_noextra','projection','projection_noextra','greg_ols','oracle']
ARMS=[2,3]

def quota(m):
    s,c,a,_=states(N,m,N,2)
    q=(N*c)/s
    l=N-m;k=s-c
    Q=float(a@(q-m)**2)
    H=float(a@(N*N*c*(m-c)/(s*s*max(1,m-1))))
    L=float(a@(N*N*k*(l-k)/(s*s*max(1,l-1))))
    assert np.isclose(a@q,m,atol=1e-8)
    return (q,c,k,a),np.array([Q,H,L])

def countpilot(m,rng,B):
    p=np.zeros(B,dtype=int);H=p.copy()
    running=np.ones(B,bool)
    for t in st.LOOKS:
        old=p[running];g=H[running]
        H[running]+=rng.hypergeometric(m-g,N-m-old+g,t-old)
        p[running]=t;running=H<64
        if not running.any():break
    R=N-p
    pair,index=np.unique(p*65536+H,return_inverse=True)
    L=np.array([st.length(int(x)//65536,int(x)%65536)for x in pair])[index]
    b=rng.hypergeometric(m-H,R-m+H,R-L)
    c=H+b
    def hfun(x):return 2*np.minimum((L-1)//2,1+53*N*x//(52*(N-L)+106*x))
    h=hfun(c);h0=hfun(c-(c>H))
    s=L-h
    a=rng.hypergeometric(m-c,L-m+c,s)
    C=c+a
    j=np.minimum(C,h//2)
    extra=h-2*j
    k0=N-h-C
    k=k0+extra-rng.hypergeometric(m-C,h-m+C,extra)
    q=H+R/(R-h)*(b+a-b*(s-a)*(h-h0)/((R-h0)*s))
    for i in range(min(B,6)):
        num,den=st.total(p[i],H[i],L[i],c[i],h[i],C[i])
        assert st.reserve(L[i],c[i])==h[i] and abs(q[i]-num/den)<5e-10
    return q,j,k0,k

def countquota(law,rng,B):
    q,c,k,a=law
    ids=rng.choice(len(q),B,p=a)
    return q[ids],c[ids],k[ids],k[ids]

def basis(x):
    f=np.linalg.qr(x,mode='reduced')[0]*math.sqrt(N)
    if f[0,0]<0:f[:,0]*=-1
    f[:,0]=1
    assert f.shape==(N,D) and np.allclose(f.T@f,N*np.eye(D),atol=1e-7)
    return f

def regress(G,symmetric=True):
    # Return coefficients, rank and normalized minimum eigenvalue.
    mat=G[...,:D]
    eig,U=np.linalg.eigh(mat)
    cutoff=eig[...,-1:]*CUT
    assert np.all(eig[...,0]>=-1e-9*eig[...,-1]) and (eig[...,-1]>0).all()
    use=eig>cutoff
    inv=U*np.divide(1.,eig,out=np.zeros_like(eig),where=use)[...,None,:]
    B=inv@(U.swapaxes(-2,-1)@G[...,D:])
    return B,use.sum(axis=-1),eig[...,0]/eig[...,-1]

def fixed_setup(x,y,z):
    m=int(y.sum());law,co=quota(m)
    f=basis(x);u=np.c_[f,z]
    assert z.shape==(N,2)
    mean=[];cov=[]
    for mask in [y,~y]:
        data=u[mask]
        avg=data.mean(0)if mask.any()else np.zeros(D+2)
        mean.append(avg)
        cen=data-avg
        cov.append((cen.T@cen)/max(1,len(data)))
    a=mean[0]-mean[1]
    V=co[0]*np.outer(a,a)+co[1]*cov[0]+co[2]*cov[1]
    V[0,:]=0;V[:,0]=0
    # Constants are in the null space, use a canonical mean for the oracle.
    ls=(f.T@z)/N
    oracle=np.vstack([ls[:1],np.linalg.pinv(V[1:D,1:D],rcond=1.e-12,hermitian=True)@V[1:D,D:]])
    def loss(B):
        res=np.vstack([-B,np.eye(2)])
        return np.diag(res.T@V@res)
    vbase=np.diag(V)[D:];vls=loss(ls);vstar=loss(oracle)
    assert np.all(vls<=vbase+1.e-5*np.maximum(1,vbase))and np.all(vstar<=vls+1.e-10)
    assert np.min(vstar)>-1.e-9
    resid=z-f@ls
    css=((z-z.mean(0))**2).sum(0)
    rss=(resid**2).sum(0)
    blocks=[np.ascontiguousarray(f[b,:,None]*u[b,None,:])for b in (y,~y)]
    return law,co,f,ls,oracle,blocks,np.stack([vbase,vls,vstar,css,rss,z.sum(0)])

_module=None
def moments(pop,counts,seed):
    global _module
    if _module is None:
        _module=ctypes.CDLL(str(ROOT/'.bin/assist_sample.so'))
        _module.draw_moments.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,
           ctypes.c_int,ctypes.c_void_p,ctypes.c_uint64,ctypes.c_void_p]
        _module.draw_moments.restype=ctypes.c_int
    h,n=pop;q,j,k0,k=counts
    assert h.dtype==n.dtype==np.float64 and len(h)+len(n)==N
    B=len(q);out=np.empty((B,3,D,D+2))
    args=np.ascontiguousarray(np.c_[j,k0,k],np.int32)
    assert _module.draw_moments(N,len(h),h.ctypes.data,n.ctypes.data,B,args.ctypes.data,seed,out.ctypes.data)==0
    return out

def evaluate(moms,counts,ls,oracle):
    h,n0,n=moms.transpose(1,0,2,3)
    q,j,k0,k=counts
    assert np.array_equal(moms[:,:,0,0],np.c_[j,k0,k])
    assert np.all((j>0)|(q==0))and np.all((k0>0)|(np.abs(q-N)<1.e-6))
    H=h*(q/np.maximum(j,1))[:,None,None]
    A=H+n*((N-q)/np.maximum(k,1))[:,None,None]
    A0=H+n0*((N-q)/np.maximum(k0,1))[:,None,None]
    B,r,cond=regress(A)
    B0,r0,c0=regress(A0) if not np.array_equal(k0,k)else (B,r,cond)
    P,rp,cp=regress(h+n)
    raw=A[:,0,D:]
    diff=-A[:,0,:D].copy();diff[:,0]+=N
    diff0=-A0[:,0,:D].copy();diff0[:,0]+=N
    GG=A[:,:2,:2];factor=np.linalg.pinv(GG,rcond=CUT,hermitian=True)
    key=factor@A[:,:2,D:]
    def greg(x,delta=diff):return raw+(delta[:,None,:]@x)[:,0,:]
    out=[raw,greg(key,diff[:,:2]),N*P[:,0],greg(B),greg(B0,diff0),
         greg(ls),greg(ls,diff0),greg(P),greg(oracle)]
    # In full rank, two ways to compute the fitted weighted total coincide.
    good=(r==D)&(cond>1.e-6)
    assert np.allclose(N*B[good,0],out[3][good],atol=1.e-6)
    assert np.isfinite(out).all()
    return np.stack(out,axis=1),np.stack([r,r0,rp],axis=1),np.stack([cond,c0,cp],axis=1)

def logged(sid,b,arm,y,z,f,ls,oracle):
    r=load(COMMIT)['records'][f'{sid}_{b}']
    root=ROOT/'runs'/r['folder'];desc=load(root/'done.json')
    assert digest(root/'done.json')==r['hash']
    value=r['paid'][arm]
    perm=np.random.default_rng([117117,2,sid]).permutation(N)
    bought=[];verified=[]
    for row in desc['events']:
        if row['arm']!=arm:continue
        path=root/row['input']
        assert digest(path)==desc['files'][row['input']]
        with np.load(path)as d:
            if '0'in d:bought.extend(d['0'])
            if '1'in d:
                assert np.array_equal(d['1'],d['2'])
                verified.extend(d['1'])
    ycalls=np.array(bought,int)
    assert np.array_equal(perm[:len(ycalls)],ycalls)
    H=np.array(verified,int)
    if arm==3:
        s0=value['info']['admitted'];s=s0
    else:
        s=N-2*len(H);s0=N-value['info']['h']
    assert s<=len(ycalls)and s0<=s
    K=ycalls[:s][~y[ycalls[:s]]]
    K0=ycalls[:s0][~y[ycalls[:s0]]]
    q=value['q'][0]/value['q'][1]
    assert y[H].all() and len(H)==value['j']
    counts=tuple(np.array([v])for v in (q,len(H),len(K0),len(K)))
    moms=np.stack([f[idx].T@np.c_[f[idx],z[idx]] for idx in [H,K0,K]])
    start=time.perf_counter()
    out,r,c=evaluate(moms[None],counts,ls,oracle)
    elapsed=time.perf_counter()-start
    assert np.allclose(out[0,0],[a/b for a,b in value['t']])
    # Independent check using original rows and sample rescaling.
    fitstart=time.perf_counter()
    for low,mode,weight in [(K,2,False),(K,3,True),(K0,4,True)]:
        rows=np.r_[H,low]
        w=np.sqrt(np.repeat([q/max(len(H),1),(N-q)/max(1,len(low))],[len(H),len(low)]))if weight else np.ones(len(rows))
        check=np.linalg.lstsq(f[rows]*w[:,None],z[rows]*w[:,None],rcond=np.sqrt(CUT))[0]
        total=N*check[0]
        if weight:total+=np.einsum('i,ij->j',w*w,z[rows]-f[rows]@check)
        np.testing.assert_allclose(total,out[0,mode],atol=1.e-7,rtol=1.e-9)
    return out[0],dict(q=q,j=len(H),k=len(K),k0=len(K0),fit_time=elapsed,
       recheck_seconds=time.perf_counter()-fitstart,rank=int(r.min()),cond=float(c.min()))

def simulate(sid,b,arm,y,z,setup,repeat=16):
    law,co,f,ls,oracle,pop,known=setup
    m=int(y.sum())
    history=ident(sid,b);history.update(m=m,method=RULES[arm])
    actual,meta=logged(sid,b,arm,y,z,f,ls,oracle)
    start=time.monotonic()
    values=[];ranks=[];conds=[];info=[]
    for rep in range(repeat):
        seed=np.random.SeedSequence([118118,4,sid,b,arm,rep])
        u,v=seed.spawn(2);rng=np.random.default_rng(u)
        census=countpilot(m,rng,BLOCK)if arm==2 else countquota(law,rng,BLOCK)
        moms=moments(pop,census,int(v.generate_state(1,np.uint64)[0]))
        out,r,c=evaluate(moms,census,ls,oracle)
        values.append(out);ranks.append(r);conds.append(c);info.append(np.stack(census,1))
    values=np.concatenate(values);ranks=np.concatenate(ranks);conds=np.concatenate(conds)
    counts=np.concatenate(info)
    theta=known[-1];error=values-theta
    square=error**2;raw=square[:,0]
    assert np.isfinite(square).all()
    num=len(values);time1=time.monotonic()-start
    hist=[]
    base=dict(**history,**meta,orders=num,seconds=time1,missing=int((ranks.min(1)<D).sum()),mineig=float(conds.min()),
              extra_nonhits=float((counts[:,3]-counts[:,2]).mean()))
    print('simulation',base,'total',theta,flush=True)
    for side in range(2):
        ref,vls,vstar,css,rss,t=known[:,side]
        subset=dict(**base,metric='t'+str(side+1),value=int(t),ref=ref,ls_oracle=vls,best=vstar,
                    css=css,rss=rss,Q=co[0],H=co[1],L=co[2])
        for mode,name in enumerate(MODES):
            sq=square[:,mode,side];err=error[:,mode,side];diff=sq-raw[:,side]
            def stdev(x):return float(np.std(x,ddof=1)/math.sqrt(len(x)))
            dpre=sq-square[:,4,side]
            dref=sq-square[:,8,side]
            hist.append(dict(**subset,calibration=name,paid=actual[mode,side],paid_error=actual[mode,side]-t,
                mse=sq.mean(),se=stdev(sq),delta=diff.mean(),dse=stdev(diff),
                delta_noextra=dpre.mean(),se_noextra=stdev(dpre),delta_oracle=dref.mean(),se_oracle=stdev(dref),
                maximum=sq.max(),bias=err.mean(),bse=stdev(err),hits=int(np.sum(np.abs(err)>.5))))
    return hist

def selftest():
    rng=np.random.default_rng(40118)
    f=get_features(0)
    for m in [0,1,2,19,200,4000,32100,49998,49999,50000]:
        y=rng.permutation(N)<m
        z=(rng.random((N,2))<.69)*y[:,None]
        setup=fixed_setup(f,y,z)
        law,co,X,ls,oracle,pop,_=setup
        for arm in ARMS:
            counts=countpilot(m,rng,25)if arm==2 else countquota(law,rng,25)
            moms=moments(pop,counts,118118+arm)
            vals,r,c=evaluate(moms,counts,ls,oracle)
            if m==0:assert np.max(np.abs(vals))<1e-10
        print('ok',m,co,flush=True)

def main(sid):
    assert load(RESULT)['commit']==digest(COMMIT)
    out=[]
    for b in range(4):
        xy=table(sid,b)
        y=xy[0];z=(y&~xy[1:]).T
        setup=fixed_setup(get_features(b),y,z)
        for arm in ARMS:out.extend(simulate(sid,b,arm,y,z,setup))
    io.write(f'assist/law_{sid}.csv',out)
if __name__=='__main__':
    selftest() if sys.argv[1]=='test'else main(int(sys.argv[1]))
