"""Conditional risks and additional controls for study 121.
Reads the locked table only after census verification. Study 117 used
only by the separate function for checking integration code.
"""
import math,time,sys
import numpy as np
import stats_io as io
import assist_law as ls
import fit_risk as core
from learned import N,BASE,RESULT,LAUNCH,COMMIT,Fmat,ident,data,digest,load,restore,rows

def table(sid,b):
    receipt=load(RESULT)
    assert receipt['commit']==digest(COMMIT) and load(COMMIT)['launch']==digest(LAUNCH)
    return restore(BASE/'tables.npz',receipt['views'])[f'{sid}_{b}']

def restrict_intercept(A):
    # Column 0 is the intercept, the full-panel mean. Fit the remaining
    # columns after centering within the sample. No intercept shrinkage.
    M=A[...,1:,1:]-A[...,1:,:1]*A[...,:1,1:]/A[...,:1,:1]
    v,Q=np.linalg.eigh(M[...,:6])
    cut=np.linalg.eigvalsh(A[...,:7])[...,-1:]*ls.CUT
    w=np.divide(1.,v,out=np.zeros_like(v),where=v>cut)
    slope=(Q*w[...,None,:])@(Q.swapaxes(-1,-2)@M[...,6:])
    return A[...,0,7:]-np.einsum('...i,...ij->...j',A[...,0,1:7],slope)

def quota_estimates(mt,ct,lsfit,oracle):
    h,_,n=mt.transpose(1,0,2,3);q,j,_,k=ct
    A=(h+n)*(N/(j+k))[:,None,None]
    assert (j+k>0).all()
    B,r,cond=ls.regress(A)
    raw=A[:,0,7:]
    diff=-A[:,0,:7].copy();diff[:,0]+=N
    def adjust(beta):return raw+(diff[:,None,:]@beta)[:,0,:]
    a=adjust(B);centered=restrict_intercept(A)
    good=(r==7)&(cond>1.e-6)
    assert np.allclose(a[good],centered[good],atol=2.e-6)
    clipped=np.clip(a,0,q[:,None])
    vals=np.stack([raw,a,clipped,centered,adjust(lsfit),adjust(oracle)],axis=1)
    return vals,r,cond

def quota_stats(tag,y,z,setup,version,paid=True,repeat=16):
    law,co,f,lsfit,oracle,pop,known=setup
    sid,b=tag['sid'],tag['band'];m=int(y.sum());n=len(y)
    assert n==N and f.shape[1]==7
    logged=None
    if paid:
        a=load(COMMIT)['records'][f'{sid}_{b}']['paid'][1]
        assert a['rule']=='quota'
        # Reconstruct admitted set from the disjoint known order without
        # relying on the logged counts for membership.
        order=rows(sid,b)
        k=int(np.sum(np.cumsum(1+2*y[order])<=N))
        assert k==a['info']['admitted']
        admitted=order[:k]
        j=y[admitted].sum()
        h=admitted[y[admitted]];u=admitted[~y[admitted]]
        M=np.c_[f,z]
        mom=lambda ix: f[ix].T@M[ix]
        mt=np.stack([mom(h),mom(u),mom(u)])[None]
        ct=np.array([[j*N/k],[j],[k-j],[k-j]])
        actual,r,c=quota_estimates(mt,ct,lsfit,oracle)
        logged=actual[0]
        assert r[0]==a['rank']
        np.testing.assert_allclose(logged[:2],np.array([a['raw'],a['estimate']]),atol=1e-7,rtol=0.)
        X=f[admitted,1:]
        xc=X-X.mean(0)
        Z=z[admitted].astype(float)
        G=f[admitted].T@f[admitted]
        lam,Q=np.linalg.eigh(xc.T@xc)
        use=lam>ls.CUT*np.linalg.eigvalsh(G)[-1]
        coef=(Q[:,use]/lam[use])@Q[:,use].T@xc.T@(Z-Z.mean(0))
        np.testing.assert_allclose(logged[3],N*(Z.mean(0)-X.mean(0)@coef),atol=1e-7,rtol=0.)
    start=time.monotonic();vs=[];ranks=[];conds=[]
    for rep in range(repeat):
        u,v=np.random.SeedSequence([version,4,sid,b,3,rep]).spawn(2)
        ct=ls.countquota(law,np.random.default_rng(u),ls.BLOCK)
        mt=ls.moments(pop,ct,int(v.generate_state(1,np.uint64)[0]))
        result,rank,cond=quota_estimates(mt,ct,lsfit,oracle)
        vs.append(result);ranks.append(rank);conds.append(cond)
    v=np.concatenate(vs);rank=np.concatenate(ranks);cond=np.concatenate(conds)
    err=v-known[-1];sq=err**2
    assert np.isfinite(sq).all()
    num=len(v);se=lambda x:float(np.std(x,ddof=1)/math.sqrt(num))
    info=dict(**tag,m=m,count=num,seconds=time.monotonic()-start,
        deficient=int(np.sum(rank<7)),min_eigen=cond.min())
    print('control',info,flush=True)
    records=[]
    for i in range(2):
        ref,fixed,best,css,rss,t=known[:,i]
        exact={0:ref,4:fixed,5:best}
        for j,label in enumerate(('quota','wls','clip','intercept','projection','best')):
            delta=sq[:,j,i]-sq[:,0,i]
            col=sq[:,j,i]
            rec=dict(**info,metric=f't{i+1}',value=int(t),method=label,ref=ref,best=best,fixed=fixed,css=css,rss=rss,
                     mse=exact[j] if j in exact else col.mean(),se=0 if j in exact else se(col),
                     mc=col.mean(),s_mc=se(col),paired=ref+delta.mean(),s_paired=se(delta),
                     maximum=math.sqrt(col.max()),bias=err[:,j,i].mean(),s_bias=se(err[:,j,i]),
                     paid=logged[j,i] if paid else '',paid_error=logged[j,i]-t if paid else '')
            if int(t)==1:rec['single_lower']=(2/N)/best if best else ''
            records.append(rec)
    return records

def check_previous(sid):
    from assist_features import get_features
    from news_law import table as old
    from news import ident as old_tag
    hist=io.csv_rows(io.RES/'assist/law.csv')
    records=[]
    for b in range(4):
        tab=old(sid,b);y=tab[0];z=(y&~tab[1:]).T
        setup=ls.fixed_setup(get_features(b),y,z)
        subset=quota_stats(old_tag(sid,b),y,z,setup,118118,False)
        for v in subset:
            if v['method']not in ('wls','quota'):continue
            orig,=[r for r in hist if int(r['sid'])==sid and int(r['band'])==b and r['metric']==v['metric']and r['method']=='quota'and r['calibration']==('wls' if v['method']=='wls' else 'raw')]
            for k in ('mse','se','bias','bse'):
                key=dict(mse='mc',se='s_mc',bias='bias',bse='s_bias')[k]
                np.testing.assert_allclose(v[key],float(orig[k]),atol=2.e-8,rtol=1.e-6)
        records+=subset
    io.write(f'assist/controls_{sid}.csv',records)

def measure(sid):
    records=[];controls=[]
    for b in range(2):
        tag=ident(sid,b);f=Fmat(b)
        a=table(sid,b);y=a[0];z=(y&~a[1:]).T
        assert a.shape==(3,N) and y.dtype==bool
        setup=ls.fixed_setup(f,y,z)
        ctl=quota_stats(tag,y,z,setup,121121)
        controls+=ctl
        assert int(y.sum())<=1200
        for top in (False,True):
            data=core.estimates(tag,f,y,z,seed=121121,top_only=top)
            for v in data:
                match,=[q for q in ctl if q['metric']==v['metric']and q['method']=='quota']
                assert match['value']==v['value']
                v.update({k:match[k]for k in ('ref','best','fixed','css','rss')})
            records+=data
    io.write(f'learned/panel_{sid}.csv',records)
    io.write(f'learned/controls_{sid}.csv',controls)
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[2]=='previous':check_previous(int(sys.argv[1]))
    elif len(sys.argv)==2:measure(int(sys.argv[1]))
    else:raise ValueError(sys.argv)
