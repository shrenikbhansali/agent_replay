"""A common action offset for every version of the same list. Margin and witness computations."""
import numpy as np
from itertools import product,permutations
from cl_cube_eval import TABLE,ROWS,HOT,position,DESIGN,exact_margin,fit,center
EPS=1.e-8

def arc(z,target):
    """Complete graph of minimum pairwise advantages. All target labels must occur."""
    n,t,k=z.shape
    target=np.broadcast_to(target,(n,t))
    out=np.empty((n,k,k),dtype=np.float64)
    for a in range(k):
        h=np.where((target==a)[:,:,None],z[:,:,a,None]-z,np.inf)
        out[:,a]=h.min(1)
    assert np.isfinite(out).all()
    return out

def cycle3(d,check=True):
    """Exact optimum for three actions and a maximizing vector via shortest paths."""
    assert d.shape[1:]==(3,3)and np.isfinite(d).all()
    u,v,w=d[:,0],d[:,1],d[:,2]
    scores=np.stack([(u[:,1]+v[:,0])/2,(u[:,2]+w[:,0])/2,(v[:,2]+w[:,1])/2,
                     (u[:,1]+v[:,2]+w[:,0])/3,(u[:,2]+w[:,1]+v[:,0])/3],axis=1)
    mu=scores.min(1)
    length=d-mu[:,None,None]
    length[:,np.arange(3),np.arange(3)]=0.
    q=length.min(axis=1)
    q=(length+q[:,:,None]).min(1)
    if check:
        z=d+q[:,:,None]-q[:,None,:]
        z[:,np.arange(3),np.arange(3)]=np.inf
        assert np.allclose(z.min((1,2)),mu,rtol=1.e-10,atol=1.e-9)
    return mu,center(q),scores

def corr(z,table):
    assert table.shape[0]==z.shape[1]
    return np.take_along_axis(z,table[None],axis=-1).mean(1)

def audit(z,col,table=TABLE):
    """One margin for each possible key. No test uses these true keys as predictions."""
    n,t,k=z.shape
    assert k==3
    m=table.shape[1]
    assert np.all(np.sort(table,axis=0)==np.sort(table[:,0,None],axis=0))
    p=np.arange(n)
    y=table.T[col]
    trials=[cycle3(arc(z,target))for target in table.T]
    mu=np.stack([q[0]for q in trials],1)
    offset=np.stack([q[1]for q in trials],1)
    cyc=np.stack([q[2]for q in trials],1)
    right=mu[p,col]
    chosen=offset[p,col]
    assert np.allclose(exact_margin(z+chosen[:,None,:],y),right,rtol=1.e-9,atol=1.e-8)
    # Check every pair, also where no positive margin exists.
    S=corr(z,table)
    dist=(table[:,:,None]!=table[:,None,:]).mean(0)
    gap=S[:,:,None]-S[:,None,:]
    loss=gap-mu[:,:,None]*dist[None]
    assert loss.min()>-EPS and np.all((mu>EPS).sum(1)<=1)
    assert np.all((right<=EPS)|(S.argmax(1)==col))
    gx=S.copy();gx[p,col]=-np.inf
    pairgap=S[p,col]-gx.max(1)
    wanted=right[:,None]*dist[col]
    wanted[p,col]=np.inf
    assert (pairgap>=wanted.min(1)-EPS).all()
    win=mu.argmax(1)
    maxscore=mu.max(1)
    assert np.all((maxscore<=EPS)|(S.argmax(1)==win))
    g=cyc[p,col]
    two=g[:,:3].min(1);three=g[:,3:].min(1)
    return dict(oracle=right,ok=right>EPS,ambiguous=np.abs(right)<=EPS,near025=right>=.25,
       best_candidate=maxscore,any_works=maxscore>EPS,wrong_works=(maxscore>EPS)&(win!=col),
       restored=exact_margin(z-z.mean(1,keepdims=True),y)>EPS,
       score_hit=S.argmax(1)==col,score_gap=pairgap,
       two_cycle=two,three_cycle=three,missed_by_pairs=(two>EPS)&(three<=EPS),
       cost=np.ptp(chosen,axis=1),raw=exact_margin(z,y))

def compare(z,col):
    """Pointwise estimates. Scores freshly centered before each read."""
    z=center(z.astype(np.float64))
    grid=audit(z,col)
    n=len(z);idx=np.arange(n)
    v,_,b,w,p=fit(z,'full')
    err=np.ptp(v-p,2).max(1)
    upper=w[idx,col]-(np.abs(w).sum(1)-np.abs(w[idx,col]))
    optimum=grid['oracle']
    mean=exact_margin(z-b[:,None,:],TABLE.T[col])
    assert np.all(mean<=optimum+EPS)
    assert np.all(np.abs(upper-optimum)<=err+EPS) and np.all(optimum-mean<=2*err+EPS)
    grid.update(upper_model=upper,worst_residual=err,mean_margin=mean)
    for k in ('code3','code9'):
        a=DESIGN[k];rows=position(a)
        b=audit(z[:,rows],col,a)
        assert (optimum<=b['oracle']+EPS).all()
        assert ((optimum<=EPS)|b['score_hit']).all()
        grid.update({k+'_'+name:val for name,val in b.items()})
    return grid

def verify_lp(z,y):
    from scipy.optimize import linprog
    n,k=z.shape
    assert y.shape==(n,) and k==3
    edges=[];values=[]
    for row,x in zip(z,y):
        for j in range(k):
            if j==x:continue
            vec=np.zeros(k+1)
            vec[j]=1;vec[x]=-1;vec[-1]=1
            edges.append(vec);values.append(row[x]-row[j])
    res=linprog([0.,0.,0.,-1.],A_ub=edges,b_ub=values,bounds=[(0,0)]+[(None,None)]*3,method='highs')
    assert res.success,res.message
    return res.x[-1]

def tests():
    rng=np.random.default_rng(156)
    n=500;col=rng.integers(4,size=n)
    y=TABLE.T[col]
    a=rng.normal(size=(n,1,3))*33
    w=rng.normal(size=(n,4))*2
    base=a+np.einsum('ni,tia->nta',w,HOT)
    base[:5]=0
    num=0
    for scale in (0.,.05,3.,20.):
        z=base+scale*rng.normal(size=(n,81,3))
        r=compare(z,col)
        if scale==0:assert np.allclose(r['oracle'],r['mean_margin'])
        common=500*rng.normal(size=(n,1,3))+30*rng.normal(size=(n,81,1))
        alt=compare(z+common,col)
        for k in ('oracle','code3_oracle','code9_oracle','score_gap','mean_margin'):
            assert np.allclose(r[k],alt[k],rtol=1.e-9,atol=1.e-8)
        for i in range(60):
            for key,A in [('',TABLE),('code3_',DESIGN['code3']),('code9_',DESIGN['code9'])]:
                p=position(A)
                assert abs(verify_lp(z[i,p],y[i,p])-r[key+'oracle'][i])<EPS
                num+=1
    # Nonlinear values which are all recoverable under one shift, including a hostile offset.
    force=np.eye(3)[y]*rng.uniform(1.,4.,size=(n,81,1))
    z=force-rng.random((n,81,3))*.3
    z[:,:,0]+=500
    assert np.all(z.argmax(2)==0)
    r=compare(z,col)
    assert r['ok'].all() and r['code3_score_hit'].all() and (r['raw']<0).all()
    # The zero-sum three-cycle excludes all shifts despite the three favorable pair comparisons.
    y0=np.array([0,1,2])
    v=np.array([[[0.,1.,-2.],[-2.,0.,1.],[1.,-2.,0.]]])
    mu,x,cycles=cycle3(arc(v,y0))
    assert (cycles[:,:3]>.4).all() and mu[0]==-1
    # A high losing score under the third target suppresses the first. Mean centering can fail.
    v=np.array([[[1.,0.,0.],[0.,1.,0.],[9.,0.,10.]]])
    mu,x,cycles=cycle3(arc(v,y0))
    assert mu[0]==1 and exact_margin(v-v.mean(1,keepdims=True),y0[None])[0]<0
    print('strict margin, offsets, duality, additive optimum, strong residuals and two counterexamples checked',num,'independent LPs')
if __name__=='__main__':tests()
