"""Check exact minimal simultaneous total variation repair against a direct LP."""
from cl_anchor_score import *
import itertools
from scipy.optimize import linprog

def lp(u,v,w,y):
    # nu = b[0:a], q[0:m]. X0 * nu and X1 * nu are the two readings.
    # residual magnitudes for first and second observation and a shared radius.
    a=len(u);m=len(w);d=a+m
    X0=np.column_stack([np.eye(a),np.eye(a)[w].T])
    X1=np.column_stack([np.eye(a),np.tile(np.eye(a)[y][:,None],(1,m))])
    X=np.vstack([X0,X1]);z=np.r_[u,v]
    obj=np.zeros(d+2*a+1);obj[-1]=1
    U=np.c_[X,-np.eye(2*a),np.zeros(2*a)]
    L=np.c_[-X,-np.eye(2*a),np.zeros(2*a)]
    C=np.zeros((2,len(obj)));C[0,d:d+a]=C[1,d+a:d+2*a]=1.;C[:,-1]=-2.
    E=np.zeros((1,len(obj)));E[0,:d]=1.
    r=linprog(obj,A_ub=np.vstack([U,L,C]),b_ub=np.r_[z,-z,0.,0.],A_eq=E,b_eq=np.array([1.]),
              bounds=(0.,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    assert r.success,r.message
    return r.fun

def construct(u,v,w,y):
    a=u.shape[1];i=np.arange(len(u));is_y=np.eye(a)[y]
    support=np.eye(a)[w].sum(1)>0
    d=u-v
    pos=np.maximum(d,0)*support*(1-is_y)
    capacity=pos.sum(1)
    used=np.minimum(np.maximum(-d[i,y],0),capacity)
    selected=pos*(used/np.maximum(capacity,1e-300))[:,None]
    wanted=selected-is_y*used[:,None]
    repair=.5*(d-wanted)
    uu=u-repair;vv=v+repair
    mass=abs(repair).sum(1)*.5
    # Repeated values can share the mass of one destination equally.
    same=(w[:,:,None]==w[:,None,:]).sum(-1)
    q=np.take_along_axis(selected,w,axis=1)/same
    b=vv-is_y*q.sum(1)[:,None]
    assert np.abs(b.sum(1)+q.sum(1)-1.).max()<1e-10 and b.min()>-1e-10 and q.min()>-1e-10
    assert np.abs((q[:,:,None]*np.eye(a)[w]).sum(1)+b-uu).max()<1e-10
    delta=distance(d+is_y,support | (is_y>0))
    assert np.abs(delta/2-mass).max()<1e-10
    return mass

def run():
    worst=0;total=0;checked=0;record=[]
    rng=np.random.default_rng(124415)
    for a,m in itertools.product([2,3,5,9],[1,2,4,7]):
        u=rng.dirichlet(np.ones(a),640);v=rng.dirichlet(np.ones(a),640)
        w=rng.integers(0,a,(640,m));y=rng.integers(0,a,640)
        u[:a*a]=np.repeat(np.eye(a),a,axis=0)
        v[:a*a]=np.tile(np.eye(a),(a,1))
        u[-3:]=v[-3:]
        w[-4:]=y[-4:,None]
        z=construct(u,v,w,y)
        ix=np.r_[0:a*a,-5:0,100:115]
        err=max(abs(lp(u[i],v[i],w[i],y[i])-z[i])for i in ix)
        worst=max(worst,err);total+=len(z);checked+=len(ix)
        record.append(dict(kind='random',ds='',seed=0,a=a,m=m,count=len(z),n_lp=len(ix),maxerr=err))
    buckets=[]
    for ds,s in itertools.product(DSETS,SEEDS):
        p,d=parent(ds,'olmo1',s)
        p1,d1=extra(ds,'olmo1',s)
        obs,boards=schedule(ds,s)
        y,b,l=gold(ds,s,obs,boards)
        with np.load(p/'teacher.npz')as f:u=f['cyclic'][:,0]
        with np.load(p1/'diagnostics.npz')as f:
            v=f['unanimous'];valid=f['valid'];delta=f['violation']
        with np.load(p1/'targets.npz')as f:target=f['anchor']
        w=np.array([x['payload']for x in boards])
        m=construct(u[valid],v[valid],w[valid],b[valid])
        assert np.max(abs(delta[valid]/2-m))<1e-10
        ids=rng.choice(np.flatnonzero(valid),32,replace=False)
        err=max(abs(lp(u[i],v[i],w[i],b[i])-delta[i]/2)for i in ids)
        worst=max(worst,err);total+=len(m);checked+=len(ids)
        record.append(dict(kind='lm',ds=ds,seed=s,a=3,m=4,count=len(m),n_lp=len(ids),maxerr=err))
        bounds=[-1.,1e-8,1e-3,.01,.05,.1,.2,.5+1e-8]
        for kind,j in [('all',valid),('change',valid & (y!=b)),('other',valid & (l<0))]:
            for lo,hi in list(zip(bounds,bounds[1:]))+[(-1.,1.)]:
                mask=j & (delta/2>lo) & (delta/2<=hi)
                n=mask.sum()
                if not n:continue
                right=target[mask].argmax(1)==y[mask]
                bad=~right & (target[mask].max(1)>.9)
                buckets.append(dict(ds=ds,seed=s,scope=kind,lo=lo,hi=hi,n=n,correct=int(right.sum()),
                                    high_conf_errors=int(bad.sum()),sum_radius=delta[mask].sum()/2,
                                    tv=(1.-target[mask,y[mask]]).sum()))
    print('certificates',total,'LPs',checked,'largest difference',worst)
    assert worst<1e-6
    out=DEST/'anchor_olmo1'
    save(out/'spec.csv',record);save(out/'calibration.csv',buckets)
    for ds,scope,hi in itertools.product(DSETS,['all','change','other'],[1.,1e-8]):
        r=[x for x in buckets if x['ds']==ds and x['scope']==scope and x['hi']==hi]
        n=sum(x['n']for x in r)
        if n:print(ds,scope,hi,n,*(round(sum(x[k]for x in r)/n,6)for k in ['correct','high_conf_errors','sum_radius','tv']))
if __name__=='__main__':run()
