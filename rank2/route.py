"""Fitted system and judge policies. Test grades are not inputs."""
import numpy as np
from rank2.incoming import percentile
from rank2.mt_eval import choose,normalize

def policy(score):
    s=np.asarray(score)
    assert np.isfinite(s).all() and s.ndim==2
    return normalize((s>=s.max(1,keepdims=True)-1.e-12).astype(float))

def center(x):
    return x-x.mean(1,keepdims=True)

def expectation(w,x):
    assert len(w)==len(x)
    return np.tensordot(w,x,axes=(0,0))

def scale(A,B,w):
    """Weighted training center and scale for each scalar judge, applied to both splits."""
    loc=expectation(w,A.mean(1))
    std=expectation(w,((A-loc)**2).mean(1))**.5
    sd=np.where(std>1.e-12,std,1.)
    return np.clip((A-loc)/sd,-6.,6.),np.clip((B-loc)/sd,-6.,6.)

def cdf(A,B,w,by_system):
    n,t,j=A.shape
    if not by_system:
        x,y=cdf(A.reshape(n*t,1,j),B.reshape(-1,1,j),w.repeat(t)/t,True)
        return x.reshape(A.shape),y.reshape(B.shape)
    def values(s):
        return .5*(cum[np.searchsorted(z,s,side='left')]+cum[np.searchsorted(z,s,side='right')])
    X=np.empty(A.shape);Z=np.empty(B.shape)
    for system in range(t):
        for judge in range(j):
            v=A[:,system,judge]
            order=v.argsort(kind='stable')
            z=v[order];cum=np.r_[0.,np.cumsum(w[order])]
            X[:,system,judge]=values(v)
            Z[:,system,judge]=values(B[:,system,judge])
    return X,Z

def ridge(X,y,w,penalty):
    """Average loss over slot labels, with a fixed L2 penalty."""
    n,t,p=X.shape
    u=X.reshape(-1,p);W=u.T*(w.repeat(t)/t)
    return np.linalg.solve(W@u+penalty*np.eye(p),W@y.ravel())

def features(A,B,w):
    p,q=percentile(A),percentile(B)
    x,z=scale(A,B,w)
    u,v=cdf(A,B,w,False)
    r,s=cdf(A,B,w,True)
    def stack(a,b,c,m):
        # Shared features. No generator identity in these columns.
        return np.concatenate([a,a*a,b*.25,c,c*c,
              m==m.max(1,keepdims=True),m==m.min(1,keepdims=True)],axis=2)
    X,Z=stack(p,x,u,A),stack(q,z,v,B)
    return dict(p=p,q=q,x=x,z=z,u=u,v=v,r=r,s=s,X=X,Z=Z)

def override(g,e,anchor,make_margin):
    """Fixed system except when a learned score gap clears a prespecified hurdle."""
    use=g.max(1)-g[:,anchor]>make_margin
    return np.where(use[:,None],policy(g),e)

def predict(A,Y,B,w,choices,trees=False):
    # Historical archive: n x t x j judge scores, n x t human utility.
    # Deployment archive: r x t x j judge scores available, no utility inputs.
    n,t,j=A.shape;d=len(B)
    assert (t,j)==B.shape[1:] and (n,t)==Y.shape and np.all(w>0) and np.isclose(w.sum(),1)
    assert all(np.isfinite(x).all() for x in [A,Y,B])
    f=features(A,B,w)
    p,q=f['p'],f['q']
    mu=w@Y;order=np.argsort(-mu,kind='stable');b=int(choose(mu))
    anchor=np.broadcast_to(np.eye(t)[b],(d,t))
    raw={k:B[:,:,idx] for k,idx in choices.items()}
    out=dict(Fixed=anchor,Uniform=np.full((d,t),1/t))
    scores={**raw,'Borda':q.mean(2),'Median':np.median(q,axis=2),
        'Zmean':f['z'].mean(2),'Zmedian':np.median(f['z'],axis=2),
        'GlobalRank':f['v'].mean(2),'SystemRank':f['s'].mean(2)}
    for name,v in scores.items():
        out[name]=normalize((v==v.max(1,keepdims=True)).astype(float)) if name in raw else policy(v)
    # Score-only law compared with its per-system calibration.
    C=center(Y)
    X,Z=center(f['X']),center(f['Z'])
    for name,x,z in [('Ordinal',center(p.mean(2)[:,:,None]),center(q.mean(2)[:,:,None])),
                     ('Ranks',center(p),center(q)),('Stack',X,Z),
                     ('Rich',np.concatenate([X,center(f['r'])],2),np.concatenate([Z,center(f['s'])],2))]:
        gamma=.01
        out[name+'Only']=policy(z@ridge(x,C,w,gamma))
        x0=expectation(w,x);mu0=w@C
        H=x-x0;D=z-x0
        beta=ridge(H,C-mu0,w,gamma)
        g=mu0+D@beta
        out[name]=policy(g)
        if name in ('Stack','Ordinal','Rich'):
            scores[name]=g
            out[name+'NoPrior']=policy(D@beta)
            out[name+'Uncentered']=policy(mu0+z@beta)
            for level in [.5,1.5,2.]:out[name+'Signal'+str(level)]=policy(mu0+level*(D@beta))
    for name in ['Pair','Full','Borda','Zmean','Stack','Ordinal','Rich']:
        if name not in scores:continue
        for m in [2,4,8,16]:
            if m>=t:continue
            mask=np.zeros((1,t),bool);mask[:,order[:m]]=True
            out[name+'Top'+str(m)]=policy(np.where(mask,scores[name],-1.e90))
    # For uncalibrated scores, standardize the difference using the historical
    # RMS gap between top and anchor. This is a fixed continuum of overrides.
    for name,train,test in [('Borda',p.mean(2),q.mean(2)),('Zmean',f['x'].mean(2),f['z'].mean(2))]:
        sd=np.sqrt(w@((train.max(1)-train[:,b])**2))
        for i,r in enumerate([.5,1.,1.5,2.]):
            out[name+'Gate'+str(i)]=override(test,anchor,b,sd*r)
    for name in ['Stack','Ordinal','Rich']:
        for i,r in enumerate([.025,.05,.10]):
            out[name+'Gate'+str(i)]=override(scores[name],anchor,b,r)
    if trees:
        from sklearn.ensemble import HistGradientBoostingRegressor
        for use_system in (False,True):
            x,z=f['X'],f['Z']
            if use_system:
                x=np.concatenate([x,np.broadcast_to(np.eye(t),(n,t,t))],2)
                z=np.concatenate([z,np.broadcast_to(np.eye(t),(d,t,t))],2)
            model=HistGradientBoostingRegressor(learning_rate=.08,max_iter=100,max_leaf_nodes=15,
                l2_regularization=4,min_samples_leaf=16,early_stopping=False,random_state=613)
            model.fit(x.reshape(n*t,-1),C.ravel(),sample_weight=(w*n).repeat(t))
            g=model.predict(z.reshape(d*t,-1)).reshape(d,t)
            out['Tree'+('Identity' if use_system else 'Only')]=policy(g)
    for k,v in out.items():
        assert v.shape==(d,t) and np.min(v)>=0 and np.allclose(v.sum(1),1.)
    return out
