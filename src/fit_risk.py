"""Conditional risk integration for 119. Integrate the remaining b-row
sample and all paid screens after the prescribed training set and prefix.
No model inference or optimization based on the resulting MSE.
"""
import csv,sys,math,time
from pathlib import Path
from functools import lru_cache
import numpy as np
from fifty_risk import hyper
from assist_features import get_features
from assist_law import fixed_setup
import assisted_audit as aud
import stats_io as io
from news_law import table
from news import ident,N,REPORT

OUT=io.RES/'assist'
S=aud.SIZE

@lru_cache(None)
def grid(b,mx=1200):
    loc=OUT/'integrals'/f'{b}_0_{mx}.csv'
    x=np.genfromtxt(loc,delimiter=',',names=True)
    assert np.array_equal(x['m'],np.arange(mx+1))
    assert max(abs(x['mass']-1))<1.e-9 and max(abs(x['bias']))<1.e-7
    return np.column_stack([x[k]for k in ('Q','H','L','unextended')])

@lru_cache(maxsize=65536)
def conditional(b,M,D,mx=1200):
    # R=b+2D, a uniform b-subset. M remaining hits, D with known labels.
    R=b+2*D;l=R-M
    assert M<=mx and 2<=l
    lost,a=hyper(R,M,2*D)
    x=M-lost;z=b-x
    Q,H,L,_=grid(b,mx)[x].T
    factor=(R/b)**2
    total=factor*(a@(Q+(x-M*b/R)**2))
    def dispersion(num,c,H):
        if num<=1:return 0.
        weights=((Q+c*c)*(num-c)+H*num*(c-1))/(np.maximum(c,1)*(num-1))
        assert np.all(weights>=-1e-12)
        return factor*float(a@weights)
    hp=dispersion(M,x,H);hm=dispersion(l,z,L)
    cost=2*(M+D)/b
    assert total<=1.038*cost*M*l/R+1e-8
    assert hp<=1.038*cost*M+1e-8 and hm<=1.038*cost*l+1e-8
    return total,hp,hm

def training(f,proba,priority,rank,rng,B):
    # Generate independent proposals until B pass. Excess accepted
    # proposals at the end of a block are discarded.
    d=f.shape[1];bat=[];w=[];g=[];eig=[]
    remaining=B;failed=0
    while remaining:
        draws=rng.choice(N,(remaining,S),replace=True,p=proba)
        u=f[draws]
        rhs=u.transpose(0,2,1)/(S*N*proba[draws,None].transpose(0,2,1))
        A=rhs@u
        lo=np.linalg.eigvalsh(A)[:,0]
        keep=lo>=aud.CUTOFF
        failed+=(~keep).sum()
        bat.append(draws[keep]);w.append(rhs[keep]);g.append(A[keep]);eig.append(lo[keep])
        remaining-=int(keep.sum())
    draws=np.concatenate(bat)
    sorted_=np.sort(draws,axis=1)
    select=np.c_[np.ones(B,bool),np.diff(sorted_,axis=1)>0]
    need=S-select.sum(1)
    other=np.ones((B,S+1),bool)
    other[np.arange(B)[:,None],np.minimum(rank[draws],S)]=False
    use=other[:,:S]&(other[:,:S].cumsum(1)<=need[:,None])
    chosen=np.column_stack([sorted_,np.broadcast_to(priority[:S],(B,S))])[np.c_[select,use]].reshape(B,S)
    return chosen,draws,np.concatenate(w),np.concatenate(g),np.concatenate(eig),failed

def background(train,rng):
    # Uniform ordered sample without replacement, excluding prescribed.
    # A partial shuffle for each row implemented in NumPy by rejection
    # of repeated positions in a longer independent uniform list.
    B=train.shape[0];A=2*S
    def attempt():
        x=rng.integers(0,N,(B,A+128))
        allids=np.column_stack([train,x])
        order=np.argsort(allids,kind='stable',axis=1)
        use=np.zeros_like(allids,bool)
        keep=np.c_[np.ones(B,bool),np.diff(np.take_along_axis(allids,order,axis=1),axis=1)>0]
        np.put_along_axis(use,order,keep,axis=1)
        assert use[:,:S].all()
        uniq=use[:,S:]
        valid=uniq.sum(1)>=A
        sel=uniq&(uniq.cumsum(1)<=A)
        ans=np.empty((B,A),dtype=int)
        ans[valid]=x[valid][sel[valid]].reshape(-1,A)
        return ans,valid
    # Conditioning on enough distinct entries does not affect the ordering.
    out,ok=attempt()
    if not ok.all():
        for i in np.flatnonzero(~ok):
            pool=np.ones(N,bool);pool[train[i]]=False
            out[i]=rng.choice(np.flatnonzero(pool),A,replace=False)
    return out

class Energy:
    def __init__(self,f,y,z):
        self.q=np.c_[f,z]
        self.m=int(y.sum())
        self.hits=y
        self.dim=f.shape[1]
        self.nvar=z.shape[1]
        self.total=[]
        self.y=z
        for mask in [y,~y]:
            u=self.q[mask]
            self.total.append((u.sum(0),u.T@u))
    def evaluate(self,idx,bits,taken,D,b,coef,raw=False,maximum=1200):
        m=self.m
        M=m-D;R=b+2*D;l=R-M
        B=len(D)
        dim=self.dim
        mat=np.concatenate([-coef,np.broadcast_to(np.eye(self.nvar),(B,self.nvar,self.nvar))],1)
        # Sufficient statistics of the fixed residual, omitting the
        # required rows. This removes their loss, including that on T.
        g=np.einsum('bij,bjk->bik',self.q[idx],mat,optimize=True)
        modes=[]
        for (s,gram),flag,count in zip(self.total,[bits,~bits],[M,l]):
            w=flag&taken
            t=s@mat-np.einsum('ij,ijk->ik',w,g)
            r=np.sum(mat*(gram@mat),axis=1)-np.einsum('ij,ijk,ijk->ik',w,g,g)
            u=t/np.maximum(1,count[:,None])
            v=r/np.maximum(1,count[:,None])-u*u
            assert np.min(v)>-1.e-7 and np.max(abs(u[count==0]),initial=0.)<1.e-7
            v[count<=1]=0
            modes.append((u,np.maximum(0.,v)))
        q,h,hm=np.array([conditional(int(a),int(t),int(d),maximum)for a,t,d in zip(b,M,D)]).T
        (u,v),(u0,v0)=modes
        risk=q[:,None]*(u-u0)**2+h[:,None]*v+hm[:,None]*v0
        assert np.min(risk)>=0
        return risk

def history(sid,band):
    xy=table(sid,band)
    y=xy[0];z=(y&~xy[1:]).T
    x=get_features(band)
    tag=ident(sid,band)
    return tag,x,y,z

def estimates(tag,x,y,z,mode='draw',reps=128,block=128,seed=119119,maximum=1200,top_only=False):
    start=time.monotonic()
    rng=np.random.default_rng([seed,tag['sid'],tag['band'],int(top_only)])
    f=aud.basis(x)*np.sqrt(N)
    scores=(f*f).sum(1)
    proba=scores/scores.sum()
    priority=np.argsort(-scores,kind='stable')
    rank=np.empty_like(priority);rank[priority]=np.arange(N)
    d=f.shape[1]
    pop=Energy(f,y,z);m=pop.m
    records=[];raw=[];hits=[];pre=[];rejected=0;cond=[];contains=[]
    for i in range(reps):
        B=block
        if not top_only:
            train,draws,op,G,lo,bad=training(f,proba,priority,rank,rng,B)
            coef=np.linalg.solve(G,op@z[draws])
            rejected+=bad;cond.append(lo)
        else:
            train=np.broadcast_to(priority[:S],(B,S))
            coef=np.zeros((B,d,z.shape[1]))
        extra=background(train,rng)
        idx=np.c_[train,extra]
        bits=y[idx]
        K=bits[:,:S].sum(1)
        left=2*(S-K)
        cum=np.c_[np.zeros(B,int),np.cumsum(1+2*bits[:,S:],axis=1)]
        pos=np.argmax(cum>=left[:,None]-2,axis=1)
        rem=left-cum[np.arange(B),pos]
        assert np.all((0<=rem)&(rem<=2))
        take=np.arange(3*S)[None,:]<(S+pos)[:,None]
        D=(take&bits).sum(1)
        b=N-3*S+rem
        assert np.all(b+2*D==N-S-pos)
        a=pop.evaluate(idx,bits,take,D,b,coef,maximum=maximum)
        base=pop.evaluate(idx,bits,take,D,b,np.zeros_like(coef),maximum=maximum)if not top_only else a
        records.append(a);raw.append(base);hits.append(K);pre.append(D)
        contains.append((train==priority[0]).any(1))
        if i==0:
            for u in range(2):
                assert len(np.unique(idx[u]))==3*S
                if not top_only:
                    rows=draws[u];w=1/np.sqrt(proba[rows])
                    check=np.linalg.lstsq(f[rows]*w[:,None],z[rows]*w[:,None],rcond=None)[0]
                    np.testing.assert_allclose(check,coef[u],atol=1.e-9)
            assert np.all(a[y.sum()==0,:]==0)if m==0 else True
    latency=time.monotonic()-start
    output=[]
    meta=dict(**tag,m=m,num=block*reps,seconds=latency,train_hits=float(np.mean(hits)),
              prescribed=float(np.mean(pre)),rejects=int(rejected),in_top=float(np.mean(contains)),
              min_eigen=float(np.min(cond)) if cond else '')
    print('simulation',meta,flush=True)
    for label,val in ([('top',records)]if top_only else [('fit',records),('base',raw)]):
        for i,col in enumerate(np.concatenate(val).T):
            output.append(dict(**meta,metric='t'+str(i+1),method=label,value=int(z[:,i].sum()),
                mse=col.mean(),se=col.std(ddof=1)/math.sqrt(len(col)),maximum=col.max(),zero=int(np.sum(col==0))))
    return output

def main(sid):
    rows=[]
    for b in range(4):
        for mark in [False,True]:
            rows.extend(estimates(*history(sid,b),top_only=mark))
    io.write(f'assist/panel_{sid}.csv',rows)
if __name__=='__main__':main(int(sys.argv[1]))
