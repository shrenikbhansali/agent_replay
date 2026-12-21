"""331. A bank of separate one-hot minimax updates. Small batched dual Newton solves, with a certificate."""
import numpy as np,time,sys,json,os,itertools,hashlib
from pathlib import Path
def diag(G):return G.diagonal(axis1=1,axis2=2)
def col(X):return X[:,:,None]
def mv(G,y):return (G@col(y))[:,:,0]
def dot(x,y):return (x*y).sum(1)
def objective(G,x):
    s=np.sqrt(diag(G))
    z=s*np.sqrt(x*(1.-x))
    return z.sum(1)**2-dot(diag(G),x)+dot(x,mv(G,x))
def check(G,x,p):
    """Worst conditional risk over zero and every hot state, including a rigorous dual interval."""
    d=diag(G);a=d/p
    diag0=a-d
    v=a*x-mv(G,x)
    grad=diag0-2.*v
    zero=dot(x,v)
    states=np.column_stack((zero,zero[:,None]+grad))
    primal=states.max(1)
    dual=objective(G,x)
    return primal,dual,states
def interior(G,tol=2.e-10,cap=190):
    n,k,_=G.shape
    assert n and k>=2 and np.min(diag(G))>0.
    x=np.full((n,k),min(.25,1./k))
    ids=np.arange(n)
    for r in range(cap):
        g=G[ids];u=x[ids]
        d=diag(g);s=np.sqrt(d)
        sol=np.sqrt(u*(1.-u));z=(sol*s).sum(1,keepdims=True)
        df=s*(1.-2.*u)/(2.*sol)
        grad=2.*z*df-d+2.*mv(g,u)
        err=np.maximum(0.,grad.max(1))-dot(u,grad)
        ok=err<=tol
        if ok.all():break
        loc=np.flatnonzero(~ok)
        ids=ids[loc]
        g,u,s,sol,z,df,grad=(w[loc]for w in (g,u,s,sol,z,df,grad))
        # Negative Hessian, equilibrated at the diagonal term of the square-root barrier.
        sc=(2.*sol**3/(s*z))**.5
        H=np.eye(k)[None]-2.*(col(df)*df[:,None,:]+g)*col(sc)*sc[:,None,:]
        W=np.linalg.solve(H+np.eye(k)*1.e-12,np.stack((sc*grad,sc),axis=-1))*col(sc)
        b,j=W[:,:,0],W[:,:,1]
        mu=np.maximum(0.,(b.sum(1)+u.sum(1)-1.)/j.sum(1))
        step=b-j*mu[:,None]
        alpha=np.minimum(1.,.975/np.maximum(1.e-16,np.maximum(-step/u,step/(1.-u)).max(1)))
        f0=objective(g,u);gain=dot(grad,step)
        for _ in range(45):
            trial=u+step*alpha[:,None]
            bad=objective(g,trial)<f0+.1*alpha*gain-2.e-14*(1.+abs(f0))
            if not bad.any():break
            alpha[bad]*=.5
        x[ids]=trial/np.maximum(1.,trial.sum(1,keepdims=True))
    t=np.sqrt(x*(1.-x)*diag(G))
    return x,t/t.sum(1,keepdims=True),r+1
def optimum(G,tol=2.e-10):
    G=np.asarray(G,dtype=float)
    assert G.ndim==3 and G.shape[1]==G.shape[2]and abs(G-G.transpose(0,2,1)).max()<1.e-8
    G=.5*(G+G.transpose(0,2,1))
    scale=diag(G).sum(1)
    assert np.all(scale>0.)and np.all(diag(G)>0.)
    g=G/scale[:,None,None]
    x,p,steps=interior(g,tol)
    primal,dual,cases=check(g,x,p)
    gap=primal-dual
    assert gap.min()>-2.e-10 and gap.max()<1.e-7,(steps,gap.max(),x[gap.argmax()],g[gap.argmax()])
    assert abs(p.sum(1)-1.).max()<1.e-10 and np.all(x.sum(1)<1.+1.e-10)and np.all(x>0.)and np.all(p>0.)
    return x,p,dual*scale,primal*scale,steps
def test():
    tic=time.monotonic()
    q=np.random.default_rng(331)
    num=0;stats=[]
    for k in (2,3,4,5,6,8,12,20):
        # Equal centered norms, all vectors parallel, general full rank, centered and deliberately unequal cases.
        flat=(np.eye(k)-np.full((k,k),1./k))/np.sqrt(1.-1./k)
        r=q.normal(size=(100,k,7))
        C=np.concatenate([flat[None]@np.eye(k, max(k,7)),
              np.pad(np.concatenate([np.ones((1,k,7)),r,r-r.mean(1,keepdims=True),
               r*np.exp(q.uniform(-3.,3.,(100,k,1))),r*np.exp(q.uniform(-5.,5.,(100,k,1)))]),((0,0),(0,0),(0,max(k,7)-7)))])
        G=C@C.transpose(0,2,1)
        x,p,lo,hi,it=optimum(G)
        scale=diag(G).sum(1)
        assert abs(hi[0]-(k-2 if k>=3 else .25))<1.e-8
        states=np.vstack([np.zeros(k),np.eye(k)])
        err=0.;n=0
        for y in states:
            targ=mv(C.transpose(0,2,1),y[None,:]+np.zeros_like(p))
            answer=mv(C.transpose(0,2,1),x)[:,None,:]+C*col((y[None,:]-x)/p)
            got=(answer*col(p)).sum(1)
            err=max(err,float((abs(got-targ)/np.sqrt(scale[:,None])).max()))
            risk=dot(((answer-targ[:,None,:])**2).sum(2),p)
            assert np.all(risk<=hi+1.e-9*scale)
            n+=len(p)
        assert err<1.e-10
        num+=n
        entry=dict(k=k,rows=len(x),steps=it,maxgap=float(((hi-lo)/scale).max()),meanerr=err,symmetric=hi[0])
        stats.append(entry);print('checked',entry,flush=True)
    path=Path('results/skills/check331.json')
    assert not path.exists()
    path.write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),states=num,stats=stats,sec=time.monotonic()-tic),indent=1))
if __name__=='__main__':test()

