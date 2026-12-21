"""325. Optimal allocation for simultaneous zero-sum effects, at most one new terminal outcome per row."""
from dataclasses import dataclass
import numpy as np
from pathlib import Path
import os,time,sys,json,itertools
def capped(z,b):
    """Solve min sum(z_i^2/h_i) s.t. sum(h)=min(B,nactive)."""
    z=np.asarray(z,dtype=float)
    assert (z.ndim==1 and np.min(z,initial=0.)>=0. and np.isfinite(z).all()and int(b)==b and b>=0)
    n=int((z>0).sum())
    if n<=b:return 1.*(z>0.)
    assert b>0
    order=np.argsort(-z,kind='stable')
    v=z[order]
    left=v[::-1].cumsum()[::-1]
    ids=np.arange(int(b))
    chosen=int(np.flatnonzero(v[ids]*(b-ids)<=left[ids]+1.e-13*left[0])[0])
    h=np.zeros_like(z);h[order[:chosen]]=1.
    h[order[chosen:]]=np.minimum(1.,v[chosen:]*(b-chosen)/left[chosen])
    assert abs(h.sum()-b)<1.e-8 and np.array_equal(h>0.,z>0.)
    return h

@dataclass
class Lottery:
    h:np.ndarray
    forced:np.ndarray
    pairs:np.ndarray
    probs:np.ndarray
    depths:list
    def one(self,rng):
        return self.sample(rng,1)[0]
    def sample(self,rng,n=1):
        v=np.broadcast_to(self.forced,(n,len(self.forced))).copy()
        # Same-depth pairs have no overlap, so split them together.
        for L in self.depths[::-1]:
            u,w,d=self.pairs[L].T
            take=rng.random((n,len(L)))<self.probs[L]
            both=v[:,u]&d.astype(bool)
            active=v[:,u]|d.astype(bool)
            v[:,u]=both|(active&take)
            v[:,w]=both|(active&~take)
        assert np.all(v.sum(1)==round(self.h.sum()))
        return v
def combine(h):
    """Mass-preserving random binary split with a prescribed diagonal covariance bound."""
    h=np.asarray(h,dtype=float);p=h.copy()
    assert h.ndim==1 and np.all(h>=0.)and np.all(h<=1.) and abs(h.sum()-round(h.sum()))<1.e-8
    groups=[];prob=[];pairs=[]
    ids=np.flatnonzero((p>0.)&(p<1.))
    while len(ids)>1:
        l=len(ids)//2
        u=ids[:l];w=ids[l:2*l]
        x=p[u];y=p[w];z=x+y
        hi=z>1.
        q=np.empty_like(z)
        q[hi]=(1.-y[hi])/((1.-x[hi])+(1.-y[hi]))
        q[~hi]=x[~hi]/z[~hi]
        groups.append(np.arange(len(pairs),len(pairs)+l))
        pairs.extend(zip(u,w,hi));prob.extend(q)
        p[u]=z-hi;p[w]=0.
        rem=np.concatenate([u,ids[2*l:]])
        ids=rem[(p[rem]>0.)&(p[rem]<1.)]
    assert np.max(np.abs(p-np.rint(p)),initial=0.)<1.e-8
    return Lottery(h,p>.5,np.array(pairs,int).reshape(-1,3),np.array(prob,float),groups)
def conditional(marginal):
    h=marginal.sum(axis=1)
    return marginal/np.where(h>0,h,1.)[:,None]
def draw(marginal,rng,n=1):
    """Selected action, with -1 for a skipped row."""
    p=conditional(marginal)
    h=np.minimum(1.,marginal.sum(1))
    selected=combine(h).sample(rng,n)
    j,i=np.where(selected)
    u=rng.random((len(i),1))
    d=p.cumsum(1);d[:,-1]=1.
    a=np.sum(u>=d[i],axis=1)
    assert np.all(marginal[i,a]>0)
    out=np.full((n,len(p)),-1,int);out[j,i]=a
    return out
def norms(c):
    assert c.ndim==3 and np.max(np.abs(np.sum(c,1)),initial=0.)<1.e-9 and np.isfinite(c).all()
    return np.linalg.norm(c,axis=-1)
def optimal(c,budget):
    s=norms(c)
    h=capped(s.sum(1),budget)
    return conditional(s)*h[:,None]
def design(s,allocation,budget):
    h=capped(allocation,budget)
    return conditional(s)*h[:,None]
def envelope(c,p):
    d=c.shape[-1]
    assert np.all((norms(c)==0)|(p>0))and np.all(p>=0.)and np.max(p.sum(1),initial=0.)<=1.+1.e-8
    x=(c/np.sqrt(np.where(p>0.,p,1.))[:,:,None]).reshape(-1,d)
    return .25*x.T@x
def estimate(c,p,actions,observed):
    row=np.flatnonzero(actions>=0)
    a=actions[row]
    assert len(observed)==len(row)and np.all((observed>=0.)&(observed<=1.))and np.all(p[row,a]>0.)
    return (c[row,a].T @ ((observed-.5)/p[row,a]))
def signs(d):
    return np.array(list(itertools.product([-1.,1.],repeat=d)))
def contrasts(d,which='joint'):
    x=signs(d);n=len(x)
    wt=np.ones(n)
    if which=='joint':return (np.eye(n)-np.full((n,n),1/n))/np.sqrt(n)
    if which=='base':return ((np.eye(n)-np.eye(n)[0])/np.sqrt(n-1))[:,1:]
    if which=='main':return x/n
    if which=='mixed':
        return np.stack([np.prod(x[:,np.flatnonzero(z>0)],axis=1)for z in x if (z>0).sum()>=2],1)/n
    raise ValueError(which)
def columns(answers,coef,m):
    assert answers.ndim==2 and answers.shape[1]==len(coef) and answers.min()>=0 and answers.max()<m
    c=np.zeros((len(answers),m,coef.shape[1]),float)
    for k,v in enumerate(coef):c[np.arange(len(c)),answers[:,k]]+=v
    c[np.abs(c)<1.e-14]=0.
    return c
def enumerate_split(h):
    """Exact law of small designs by reverse recursion. Independent of the vectorized sampler."""
    design=combine(h)
    states=[(design.forced.copy(),1.)]
    for (u,w,hi),q in zip(design.pairs[::-1],design.probs[::-1]):
        nxt=[]
        for r,p in states:
            num=int(r[u])+hi
            if num==1:
                for take,prob in [(True,q),(False,1.-q)]:
                    v=r.copy();v[u]=take;v[w]=not take
                    nxt.append((v,p*prob))
            else:
                v=r.copy();v[u]=v[w]=(num==2)
                nxt.append((v,p))
        states=nxt
    T=np.stack([v for v,p in states]);mass=np.array([p for v,p in states])
    assert abs(mass.sum()-1.)<1.e-10 and (T.sum(1)==round(sum(h))).all()
    assert np.max(abs(mass@T-h))<1.e-9
    cov=(T-h).T@(mass[:,None]*(T-h))
    err=np.linalg.eigvalsh(np.diag(h)-cov).min()
    assert err>-1.e-10
    return T,mass,cov
def design_test():
    from shop_world import ROOT,sha
    rng=np.random.default_rng(325);t=time.monotonic()
    n=0;upper=0.;err=0.;laws=0;vert=0
    for d in range(1,12):
        for B in range(d+1):
            for e in range(12):
                z=rng.lognormal(0.,2.,d)
                if B==0:z[:]=0.
                elif e%2==0:z[rng.random(d)<.2]=0.
                h=capped(z,B)
                tt,pm,cov=enumerate_split(h)
                x=combine(h).sample(rng,512)
                assert np.max(abs(x.mean(0)-h))<.145
                n+=1
    # Directly enumerate the outcome cube and the selection law, including two actions with identical effects.
    for d,k in [(3,2),(3,3),(4,2)]:
        for b in range(1,d+1):
            for rep in range(8):
                c=rng.normal(size=(d,k,4));c-=c.mean(axis=1,keepdims=True)
                if b%2==0 and k==3:
                    c[0,1]=c[0,0];c[0,2]=-2*c[0,0]
                a=optimal(c,b);h=a.sum(1)
                choice=conditional(a);V=envelope(c,a)
                tt,pm,_=enumerate_split(np.minimum(1.,h))
                paths=[];prob=[]
                for mask,w in zip(tt,pm):
                    ids=np.flatnonzero(mask)
                    for acts in itertools.product(range(k),repeat=len(ids)):
                        x=np.zeros((d,k),float)
                        x[ids,np.array(acts)]=1.
                        paths.append(x.ravel())
                        prob.append(w*np.prod(choice[ids,np.array(acts)]))
                T=np.stack(paths);pr=np.array(prob)
                assert abs(pr.sum()-1.)<1.e-9 and np.max(abs(pr@T-a.ravel()))<1.e-10
                F=c.reshape(d*k,-1)
                Y=(signs(d*k)+1.)/2
                pred=np.einsum('ra,va,aj->vrj',T/a.ravel(),Y-.5,F,optimize=True)
                truth=Y@F
                err=max(err,float(np.max(abs(np.einsum('vrj,r->vj',pred,pr)-truth))))
                assert err<1.e-10
                W=pred-truth[:,None,:]
                S=np.einsum('vri,vrj,r->vij',W,W,pr,optimize=True)
                assert np.min(np.linalg.eigvalsh(V-S))>-1.e-9
                assert np.max(abs(S[0]-V))<1.e-9 and np.max(abs(S[-1]-V))<1.e-9
                # Verify the Bessel moment identities by conditioning on hard signs.
                allconst=np.all(Y.reshape(len(Y),d,k)==Y.reshape(len(Y),d,k)[:,:,[0]],axis=(1,2))
                moment=np.einsum('vri,ra,va,r->ia',pred[allconst],T,2*Y[allconst]-1,pr,optimize=True)/allconst.sum()
                assert np.max(abs(moment-F.T/2.))<1.e-10
                vert+=len(Y);laws+=1
                a0=draw(a,rng)[0];ids=np.flatnonzero(a0>=0)
                out=estimate(c,a,a0,np.zeros(len(ids)))
                found=np.flatnonzero((T.reshape(-1,d,k)[:,ids,a0[ids]]==1).all(axis=1))
                assert np.max(abs(pred[0,found]-out))<1.e-7
    # Parseval identities and upper/lower bounds for the induced allocation.
    from interaction import partitions,rectangles
    nmap=0
    for t0 in partitions(8):
        x=np.array(t0)[None,:]
        c=columns(x,contrasts(3,'mixed'),8)
        count=np.bincount(x[0],minlength=8)/8.
        idx=columns(x,contrasts(3,'main'),8)
        assert np.allclose(norms(c)**2,count*(1.-count)-np.square(idx).sum(-1))
        w=rectangles(x.reshape(2,4))
        assert norms(c).sum()**2+1.e-10>=w['product']
        nmap+=1
    doc=dict(job=os.environ['SLURM_JOB_ID'],source=sha(Path(__file__)),covariance=n,actions=laws,
           outcomes=vert,error=err,maps=nmap,time=time.monotonic()-t)
    p=ROOT/'results/skills/check325.json'
    assert not p.exists()
    p.write_text(json.dumps(doc,indent=1))
    print('verified',doc,flush=True)
if __name__=='__main__':design_test()

