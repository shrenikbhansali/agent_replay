"""Small conic experiments for 415. No neural or private data dependencies."""
import sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.solver415'))
from types import SimpleNamespace as NS
import clarabel as cl,numpy as np
import scipy.sparse as sp
assert cl.__version__=='0.11.1'
class Program:
    """Each row denotes sum(coefficient times variable) <= b, or equality or a cone slack."""
    def __init__(self):
        self.n=0;self.rows=[];self.cols=[];self.vals=[];self.b=[];self.cones=[];self.cost={}
    def vars(self,*shape):
        n=int(np.prod(shape));x=np.arange(self.n,self.n+n).reshape(shape)
        self.n+=n
        return x
    def row(self,values,b=0):
        i=len(self.b);self.b.append(float(b))
        for key,val in values:
            if val:
                self.rows.append(i);self.cols.append(int(key));self.vals.append(float(val))
        return i
    def eq(self,v,b=0):
        self.cones.append(cl.ZeroConeT(1));return self.row(v,b)
    def le(self,v,b=0):
        self.cones.append(cl.NonnegativeConeT(1));return self.row(v,b)
    def epi(self,p,x,h):
        # Rotation of h * p >= dot(x,x), h,p >= 0
        self.cones.append(cl.SecondOrderConeT(2+len(x)))
        self.row([(p,-1),(h,-1)])
        self.row([(p,-1),(h,1)])
        for v in x:self.row([(v,-2)])
    def solve(self,tol=2.e-10,certified=False):
        A=sp.coo_matrix((self.vals,(self.rows,self.cols)),shape=(len(self.b),self.n)).tocsc()
        b=np.array(self.b)
        cfg=cl.DefaultSettings();cfg.verbose=False;cfg.max_iter=300;cfg.max_threads=1
        cfg.tol_gap_abs=tol;cfg.tol_gap_rel=tol;cfg.tol_feas=tol
        q=np.zeros(self.n)
        for k,v in self.cost.items():q[k]=v
        answers=[]
        for pre,reg,eps in [(True,1.e-8,tol),(False,1.e-9,max(tol,2.e-8)),(False,1.e-11,max(tol,1.e-7)),(True,1.e-7,max(tol,5.e-7))]:
            cfg.equilibrate_enable=pre;cfg.static_regularization_constant=reg
            cfg.tol_gap_abs=eps;cfg.tol_gap_rel=eps;cfg.tol_feas=eps
            ans=cl.DefaultSolver(sp.csc_matrix((self.n,self.n)),q,A,b,self.cones,cfg).solve()
            answers.append(ans)
            if str(ans.status)in ('Solved','AlmostSolved'):break
        else:
            # A raw iterate may only be used as a proposal when independently certified below.
            assert certified,[(a.status,a.obj_val,a.obj_val_dual,a.r_prim,a.r_dual)for a in answers]
            ans=min(answers,key=lambda a:a.r_prim+a.r_dual+abs(a.obj_val-a.obj_val_dual))
        return NS(x=np.array(ans.x),z=np.array(ans.z),val=float(ans.obj_val),dual=float(ans.obj_val_dual),
                  rp=ans.r_prim,rd=ans.r_dual,steps=ans.iterations)
def waterfloor(weight,low):
    """Minimize sum w_j^2/p_j, p in simplex with lower bounds."""
    w=np.asarray(weight,float);b=np.asarray(low,float)
    assert w.shape==b.shape and w.ndim==1 and w.min()>=0 and b.min()>=0 and b.sum()<=1+1.e-10
    if b.sum()>=1:return b/b.sum()
    ans=b.copy()
    if w.max()==0:return b+(1-b.sum())/len(b)
    active=w>0
    while active.any():
        remain=1-b[~active].sum()
        target=w*(remain/w[active].sum())
        bad=active&(target<b)
        if not bad.any():
            ans[active]=target[active]
            return ans
        active[bad]=False
    assert abs(ans.sum()-1)<1.e-10
    return ans
def variance(Y,C,p,B):
    """Per-state conditional variances by output coordinate."""
    active=p>0
    assert np.all(C[~active]==0)and np.all(B[~active]==0)
    z=B[None,active,:]+Y[:,active,None]*C[None,active,:]
    v=(z**2/p[None,active,None]).sum(1)-(Y@C)**2
    assert v.min()>-1.e-6 and np.max(abs(B.sum(0)))<1.e-8
    return np.maximum(v,0)
def certificate(Y,C,low,nu,fixed):
    u=nu@Y
    w=np.sqrt(np.maximum(0.,u*(1-u)))*np.linalg.norm(C,axis=1)
    q=low if fixed else waterfloor(w,low)
    sel=q>0
    assert np.all(w[~sel]<1.e-10)
    return np.sum(w[sel]**2/q[sel])-nu@np.sum(((Y-u)@C)**2,axis=1)
def binary(Y,C,low,tol=2.e-10):
    """Y has one row per state, C has one row per action, low are floors (or fixed p if sum=1)."""
    Y=np.asarray(Y,int);C=np.asarray(C,float);low=np.asarray(low,float)
    n,m=Y.shape;d=C.shape[1]
    assert C.shape==(m,d)and low.shape==(m,)and m>0
    assert np.all((Y==1)|(Y==0))and np.array_equal(Y[:m+1],np.vstack([np.zeros(m,int),np.eye(m,dtype=int)]))
    assert low.min()>=0 and low.sum()<=1+1.e-10
    fixed=low.sum()>1-1.e-11
    norm=np.linalg.norm(C,axis=1)
    if fixed:assert np.all(low[norm>0]>0)
    if not (norm>0).any()or m==1 or(fixed and (low>0).sum()==1):
        p=low.copy();p[0]+=max(0.,1-p.sum())
        return NS(p=p,B=np.zeros_like(C),nu=np.eye(n)[0],upper=0.,lower=0.,raw=0.,gap=0.)
    M=Program();p=M.vars(m);X=M.vars(m,2,d);h=M.vars(m,2);cost=M.vars(1)[0];M.cost[cost]=1.
    for j in range(m):
        if fixed:
            if j<m-1:M.eq([(p[j],1)],low[j])
        else:M.le([(p[j],-1)],-low[j])
    M.eq([(t,1)for t in p],1)
    for k in range(d):M.eq([(v,1)for v in X[:,0,k]])
    for j in range(m):
        for k in range(d):M.eq([(X[j,1,k],1),(X[j,0,k],-1)],C[j,k])
        for u in range(2):M.epi(p[j],X[j,u],h[j,u])
    idx=[]
    for y in Y:
        idx.append(M.le([(cost,-1)]+[(h[j,b],1)for j,b in enumerate(y)],np.sum((y@C)**2)))
    r=M.solve(tol=tol,certified=True)
    # Make the bounds valid independently of the solver's stationarity and gradients.
    a=low.copy()
    if fixed:a/=a.sum()
    else:
        slack=np.maximum(0.,r.x[p]-low)
        slack[(norm==0)&(slack<1.e-8)]=0.
        assert slack.sum()>0
        a+=(1-a.sum())*slack/slack.sum()
    assert np.all(a[norm>0]>0)and abs(a.sum()-1)<1.e-9
    B=r.x[X[:,0]];B[a==0]=0.;B-=a[:,None]*B.sum(0)
    nu=np.maximum(0.,r.z[idx]);assert nu.sum()>0
    nu/=nu.sum()
    up=variance(Y,C,a,B).sum(1).max()
    lo=max(0.,certificate(Y,C,low,nu,fixed))
    if fixed or up-lo>2.e-7*(1+up):
        # Given p, the minimum enclosing ball re-solves the vector offsets without small-p cone scaling.
        from leastfav import ball
        keep=a>0
        root=np.sqrt(a[keep])
        pts=(Y[:,keep,None]*C[None,keep,:]/root[None,:,None]-(Y@C)[:,None,:]*root[None,:,None])
        center,weights=ball(pts.reshape(len(Y),-1))
        beta=np.zeros_like(C);beta[keep]=-center.reshape(len(root),d)*root[:,None]
        beta-=a[:,None]*beta.sum(0)
        new=variance(Y,C,a,beta).sum(1).max()
        if new<up:B,up=beta,new
        bound=certificate(Y,C,low,weights,fixed)
        if bound>lo:lo,nu=bound,weights
    assert up>=lo-1.e-8 and up-lo<5.e-5*(1+up),(up,lo,r.val,r.rp,r.rd,C,low,Y)
    return NS(p=a,B=B,nu=nu,upper=up,lower=lo,raw=r.val,gap=max(0.,up-lo))
