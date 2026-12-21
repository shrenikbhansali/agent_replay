"""Finite checks for optimal worst-case error on 3 actions and 4 keys."""
from cl_recovery import *
from cl_delta_report import save,DEST
from itertools import combinations
def matrix(tab):
    x=np.eye(3)[tab].transpose(0,2,1)
    return (x-x.mean(0)).reshape(-1,tab.shape[1])
def slots():
    table=np.array(list(product(range(3),repeat=3)))
    x=matrix(table.T)
    L=np.array(list(combinations(range(len(table)),4)))
    gram=(x.T@x)[L[:,:,None],L[:,None,:]]
    a=np.linalg.eigvalsh(gram)
    top=a[:,0].max()
    aud=np.isclose(a[:,0],top,atol=1.e-10)
    assert np.isclose(top,1.)and len(L)==17550
    cfg=DESIGN['code3']
    u=matrix(cfg)
    assert np.allclose(u,basis('code3'))
    assert np.allclose(np.linalg.svd(u,compute_uv=False)**2,[3.,3.,1.,1.])
    loc=[np.flatnonzero((table==i).all(1))[0]for i in cfg.T]
    assert aud[np.all(L==sorted(loc),axis=1)].all()
    rows=[]
    for v in np.unique(a[:,0].round(9)):
        cols=np.flatnonzero(np.isclose(a[:,0],v,atol=1.e-9,rtol=1.e-10))
        rows.append(dict(min_eigenvalue=v,count=len(cols),example=L[cols[0]].tolist()))
    assert sum(r['count']for r in rows)==len(a)
    save(DEST/'recovery_math/spectra.csv',rows)
    print('designs',len(a),'rank four',int((a[:,0]>1e-10).sum()),'best',top,'achieved',int(aud.sum()),'distinct',len(rows))
    singular=np.linalg.svd(u,full_matrices=False)
    error=singular[0][:,-1].reshape(1,3,3)
    assert abs(np.linalg.norm(estimate('code3',error))-1)<1e-10
def action():
    rng=np.random.default_rng(1)
    rows=[]
    for n in [1,2,3,4,5,6]:
        payload=np.array(list(product(range(3),repeat=n)))
        a=np.eye(3)[payload]-1/3
        strengths=rng.normal(size=(len(payload),n))
        actual=np.sum(a*strengths[:,:,None],axis=1)
        for q,solve in [(2,difference),(3,combine)]:
            design=np.stack([np.roll(actual,j,axis=1)for j in range(q)],axis=1)
            b=rng.normal(size=(len(a),1,3))*10
            z=design+b+rng.normal(size=(len(a),q,1))
            err=np.max(abs(solve(z)-actual))
            assert err<=1.e-12
            stack=np.eye(3*q).reshape(-1,q,3)
            eigen=np.linalg.svd(solve(stack),compute_uv=False)**2
            radius=(2/3 if q==2 else 1/3)**.5
            assert np.allclose(eigen,[radius**2,radius**2,0])
            single=np.stack([np.roll(a[:,0],j,axis=-1)for j in range(q)],axis=1)
            single-=single.mean(1,keepdims=True)
            e=single/np.linalg.norm(single.reshape(len(a),-1),axis=1)[:,None,None]
            assert np.allclose(np.linalg.norm(solve(e),axis=1),radius)
            any_column=np.eye(3)[np.array(list(product(range(3),repeat=q)))]
            assert np.allclose(np.linalg.norm((any_column-any_column.mean(1,keepdims=True)).reshape(-1,q*3),axis=1).max(),(2/3)**.5/radius)
            rows.append(dict(slots=n,calls=q,assignments=len(a),radius=radius,exact_error=err))
    save(DEST/'recovery_math/action.csv',rows)
    print('action responses',sum(r['assignments']for r in rows),'max recovery error',max(r['exact_error']for r in rows))
if __name__=='__main__':slots();action()
