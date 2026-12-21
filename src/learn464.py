"""Logged action learners. No file access. The model routines receive only the chosen verdicts."""
import numpy as np
P=.01
def transform(x,t):
    mean=x.mean(0);sd=x.std(0)
    def scale(z):
        v=(z-mean)/np.maximum(sd,.001)
        return np.column_stack((np.ones(len(z)),np.clip(v,-3,3)))
    return scale(x),scale(t)
def operator(x,z,reg=300.,intercept=50.):
    a=x.T@x
    a[np.diag_indices(len(a))]+=reg
    a[0,0]+=intercept-reg
    return np.linalg.solve(a,z.T).T@x.T
def reward(X,hist,assigned,out):
    n,b=out.shape
    assert assigned.shape==(n,b)and (hist.shape==(n,))and set(hist)=={0,1}
    pred=np.zeros((n,b))
    for u in [0,1]:
        train=hist!=u;test=~train
        x,z=transform(X[train],X[test])
        pred[test]=np.clip(operator(x,z,200.,0.)@out[train],0.,1.)
    # Only one assigned arm was observed. The pre-computed assignment design is uniform.
    y=pred[:,:,None]+np.eye(3)[assigned]*(out-pred)[:,:,None]*3
    assert np.allclose(y.mean(2),out)
    return y
def policy(g,cold):
    return (g-np.array([0.,P,P])).argmax(2).astype(np.int8)
def ridge(X,Z,Y):
    x,z=transform(X,Z)
    A=operator(x,z)
    return (A@Y.reshape(len(x),-1)).reshape(len(z),*Y.shape[1:])
def fit_observed(X,Z,assigned,out):
    x,z=transform(X,Z)
    g=np.zeros((len(Z),out.shape[1],3))
    for b in range(out.shape[1]):
        for j in range(3):
            mask=assigned[:,b]==j
            target=out[:,b]
            if j==0:
                mask=mask|(X[:,0]==0)
                target=np.where(X[:,0],target,0.)
            if not mask.any():continue
            p=x[mask];S=p.T@p+np.eye(p.shape[1])*100
            S[0,0]-=100
            g[:,b,j]=z@np.linalg.solve(S,p.T@target[mask])
    g[Z[:,0]==0,:,0]=0.
    return g
def choices(X,Z,Y,mode):
    # X columns are query/answer features (35), then 8 confidence, then 12 change statistics.
    assert X.shape[1]==55
    scores={}
    fixed=Y.mean(0)
    scores['pooled']=np.broadcast_to(fixed,(len(Z),*fixed.shape))
    cond=np.asarray([Y[X[:,0]==j].mean(0)if (X[:,0]==j).any()else fixed for j in (0,1)])
    cond[0,:,0]=0.
    scores['validity']=cond[Z[:,0].astype(int)]
    cuts=np.r_[-np.inf,np.quantile(X[:,35],np.arange(1,10)/10),np.inf]
    retry=(X[:,:1]==0)|(X[:,35:36]>cuts)
    delta=Y[:,:,1:]-Y[:,:,:1]-P
    R=(retry.T@delta.reshape(len(Y),-1)).reshape(len(cuts),Y.shape[1],2)
    e=R.transpose(1,0,2).reshape(Y.shape[1],-1).argmax(1)
    best=(Z[:,:1]==0)|(Z[:,35:36]>cuts[e//2])
    cutoff=(best*(1+e%2)).astype(np.int8)
    for k,s in [('shape',35),('confidence',43),('change',55)]:
        y=ridge(X[:,:s],Z[:,:s],Y)
        scores[k]=y
        if k=='confidence':
            a=y.copy();a[Z[:,0]==0,:,0]=0.
            scores['structural']=a
    return scores,cutoff
def logged(X,Z,hist,assigned,out):
    Y=reward(X[:,:43],hist,assigned,out)
    # Keep the complexity-only baseline independent of likelihood features.
    basic=reward(X[:,:35],hist,assigned,out)
    g,cut=choices(X,Z,Y,'log')
    g['shape']=ridge(X[:,:35],Z[:,:35],basic)
    g['observed']=fit_observed(X[:,:43],Z[:,:43],assigned,out)
    return g,cut,Y
def supervised(X,Z,Y):
    return choices(X,Z,Y[:,None,:],'truth')
def tests():
    rng=np.random.default_rng(4383)
    X=rng.normal(size=(210,55));X[:,0]=(X[:,0]>0)
    X[:,35]=np.abs(X[:,35])
    Y=rng.integers(0,2,(210,3))
    Y[X[:,0]==0,0]=0
    A=rng.integers(0,3,(210,16))
    hist=rng.integers(0,2,len(Y))
    a=Y[np.arange(len(Y))[:,None],A]
    g,cut,z=logged(X,X[:12],hist,A,a)
    assert max(np.max(np.abs(t))for t in g.values())<30 and cut.shape==(12,16)
    assert all(v.shape==(12,16,3)for v in g.values())
    # Exact balanced propensities checked directly for any baseline value.
    base=rng.random((210,1))
    assert np.allclose(np.mean([base+np.eye(3)[j]*3*(Y[:,j:j+1]-base)for j in range(3)],0),Y)
    # Relabel all unobserved alternatives for a log. No induced forecast may change.
    alternate=np.array([1-Y[:,j]for j in range(3)]).T
    a=A[:,:1]
    alternate[np.arange(len(Y)),a[:,0]]=Y[np.arange(len(Y)),a[:,0]]
    first,second=[logged(X,X[:10],hist,a,F[np.arange(len(Y))[:,None],a])for F in (Y,alternate)]
    for k in first[0]:assert np.array_equal(first[0][k],second[0][k])
    assert np.array_equal(first[1],second[1])
if __name__=='__main__':tests();print('passed')
