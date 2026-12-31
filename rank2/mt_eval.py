"""Scoring and judging for fixed translation portfolios."""
from math import comb
from functools import lru_cache
import numpy as np

def normalize(w):
    d=w.sum(axis=-1,keepdims=True)
    assert np.all(d>0)
    return w/d

def group_weights(groups):
    _,ix,n=np.unique(groups,return_inverse=True,return_counts=True)
    return normalize(1./n[ix])

@lru_cache(None)
def rank_matrix(t):
    return np.array([[comb(t-i-1,k-1)/comb(t,k) for i in range(t)] for k in range(1,t+1)])

def profile(s,y):
    """Integrate tie priorities via a mean over each rank block."""
    n,t,j=s.shape
    assert y.shape==(n,t) and np.isfinite(s).all() and np.isfinite(y).all()
    order=np.argsort(-s,axis=1,kind='stable')
    score=np.take_along_axis(s,order,axis=1)
    grade=np.take_along_axis(y[:,:,None],order,axis=1)
    ties=score[:,:-1]==score[:,1:]
    for a,b in zip(*np.where(ties.any(1))):
        x=grade[a,:,b]
        stops=np.flatnonzero(~ties[a,:,b])+1
        for v in np.split(x,stops):
            if len(v)>1:v[:]=v.mean()
    return grade

def utility(s,y):
    v=rank_matrix(s.shape[1])[None]@profile(s,y.astype(float,copy=False))
    assert np.allclose(v[:,0],y.mean(1)[:,None],atol=1.e-11,rtol=0)
    return v

def top(s):
    a=s==s.max(1,keepdims=True)
    return a/a.sum(1,keepdims=True)

def label_support(s):
    a=s==s.max(1,keepdims=True)
    d=a.sum(1,keepdims=True)
    eligible=(a*d[:,:,:1]!=a[:,:,:1]*d).any(2)
    assert np.array_equal(eligible,np.ptp(top(s),axis=2)>0)
    return eligible

def coupled(s,y,a,b):
    """System switch and grade comparison with one common uniform slot priority.

    If the first slot in the union belongs to both sets, both judges pick it.
    Otherwise the other judge's winner is uniform in its own top set.
    """
    v=top(s[:,:,[a,b]])>0
    n=len(y);ans=np.zeros((n,4))
    for i,(pair,g) in enumerate(zip(v,y)):
        A,B=pair.T;u=(A|B).sum()
        ans[i,0]=(A^B).sum()/u
        for left,right,size in [(g[A&~B],g[B],B.sum()),(g[A],g[B&~A],A.sum())]:
            if not len(left) or not len(right):continue
            diff=left[:,None]-right[None]
            q=1/(u*size)
            ans[i,1]+=q*(diff>0).sum()
            ans[i,2]+=q*(diff<0).sum()
            ans[i,3]+=q*np.abs(diff).sum()
    assert np.all(ans[:,1]+ans[:,2]<=ans[:,0]+1.e-12)
    return ans

class Calibrator:
    """Step function of acc23 over tie thresholds. Segment weights can change."""
    def __init__(self,metric,human):
        assert metric.shape==human.shape and np.isfinite(metric).all() and np.isfinite(human).all()
        n,t=metric.shape
        i,j=np.triu_indices(t,1)
        dh=human[:,i]-human[:,j]
        dx=metric[:,i]-metric[:,j]
        now=np.sign(dx)==np.sign(dh)
        self.base=now.mean(1)
        self.size=len(i)
        good=dh!=0
        self.count=good.sum(1)
        self.strict=((now+.5*(dx==0))*good).sum(1)/np.maximum(1,self.count)
        delta=(dh==0).astype(np.int8)-now.astype(np.int8)
        a,b=np.nonzero(delta)
        vals=np.abs(dx[a,b])
        assert np.all(vals>0)
        order=vals.argsort(kind='stable')
        self.row=a[order]
        self.delta=delta[a,b][order]
        self.dist=vals[order]
        if len(vals):
            self.ends=np.r_[np.where(np.diff(self.dist)!=0)[0],len(vals)-1]
        else:self.ends=np.array([],dtype=int)
    def fixed(self,w,threshold):
        p=np.searchsorted(self.dist,threshold,side='right')
        return w@self.base+np.sum(w[...,self.row[:p]]*self.delta[:p],axis=-1)/self.size
    def optimize(self,w):
        assert w.ndim==2 and w.shape[1]==len(self.base)
        base=w@self.base
        if not len(self.ends):return base,np.zeros_like(base)
        vals=[];threshold=[]
        x=np.r_[0.,self.dist[self.ends]]
        for start in range(0,len(w),64):
            w0=w[start:start+64]
            all=np.cumsum(w0[:,self.row]*self.delta[None,:],axis=1)
            gains=np.column_stack([np.zeros(len(w0)),all[:,self.ends]/self.size])
            m=gains.max(1)
            arg=(gains>=m[:,None]-1.e-12).argmax(1)
            vals.append(m)
            threshold.append(x[arg])
        return base+np.concatenate(vals),np.concatenate(threshold)

class Evaluation:
    def __init__(self,s,y):
        assert y.shape==s.shape[:2]
        n,t,j=s.shape
        self.s=s;self.y=y
        self.top=top(s)
        self.f=utility(s,y)
        self.rrp=(self.top*(y==y.max(1,keepdims=True))[:,:,None]).sum(1)
        self.cal=[Calibrator(s[:,:,a],y) for a in range(j)]
        self.query=label_support(s)
        known=np.where(self.query,y,0)
        alt=(known[:,:,None]*self.top).sum(1)
        d=self.f[:,-1]-alt
        assert np.max(np.ptp(d,axis=1))<1e-10
        assert np.max(np.abs(self.f[:,-1]-(y[:,:,None]*self.top).sum(1)))<1e-10
        self.dense=dict(Full=self.f[:,-1],Two=self.f[:,1],Four=self.f[:,3],Eight=self.f[:,7],
            RRP=self.rrp,Area=self.f[:,1:].mean(1),Log=self.f[:,[1,3,7,t-1]].mean(1),
            Zero=np.column_stack([c.base for c in self.cal]))
    def fit(self,w):
        assert w.ndim==2 and w.shape[1]==len(self.s) and np.all(w>=0) and np.allclose(w.sum(1),1)
        out={k:w@v for k,v in self.dense.items()}
        valid=self.cal[0].count>0
        # Strict accuracy regroups only scorable segments. A fully homogeneous
        # corpus has no strict decisions and leaves all judges tied.
        strict=np.column_stack([c.strict for c in self.cal])
        mass=w@valid
        out['Strict']=(w@strict)/np.where(mass>0,mass,1)[:,None]
        pair,eps=zip(*(a.optimize(w) for a in self.cal))
        out['Pair']=np.column_stack(pair)
        return out,np.column_stack(eps)

def choose(v):
    """Scores have judge IDs in lexicographic order."""
    assert np.isfinite(v).all()
    return (v>=v.max(-1,keepdims=True)-1.e-12).argmax(-1)

def pool(scores):
    """Input sequence of within-panel tables from a single year and unit."""
    assert len(scores)>=2
    for key in ('Pair','Full'):
        mean=np.mean([a[key] for a in scores],0)
        for z in scores:
            local=z[key]
            loo=(len(scores)*mean-local)/(len(scores)-1)
            z[key+'Loo']=loo-loo.mean(-1,keepdims=True)
            z[key+'Half']=(z[key+'Loo']+local-local.mean(-1,keepdims=True))/2
            z[key+'Global']=mean
