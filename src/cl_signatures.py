"""Conditional distinguishability among four deliberately randomized conventions."""
import itertools,math,numpy as np

def classes(actions):
    z=np.asarray(actions)
    assert z.ndim==3 and z.shape[0]==4
    # [history, request, other history]
    links=(z[:,:,None,:]==z.transpose(1,0,2)[None,:,:,:]).all(-1)
    assert np.all(links.transpose(2,1,0)==links)
    return links
def bound(actions,source,scores):
    # Only this diagnostic sees other learners. It is not a deployment policy.
    links=classes(actions)
    which=np.asarray(source)
    assert which.shape==links.shape[:2] and (np.sort(which,0)==np.arange(4)[:,None]).all()
    assert scores.shape==links.shape and np.isfinite(scores).all()
    offered=(links[:,:,:,None]&(which.T[None,:,:,None]==np.arange(4))).any(2)
    m=links.sum(-1)
    assert np.array_equal(m,offered.sum(-1)) and np.all(np.take_along_axis(offered,which[...,None],-1))
    restricted=np.where(offered,scores,-np.inf).argmax(-1)==which
    used=scores.argmax(-1)==which
    assert np.all(restricted>=used)
    return dict(size=m,cap=1./m,uncertainty=np.log2(m),raw=used.astype(int),restricted=restricted.astype(int))
def h2(p):
    assert 0<=p<=1
    if p in (0.,1.):return 0.
    return -p*math.log2(p)-(1-p)*math.log2(1-p)
def lower(h,e,count):
    return max(0.,h-h2(e)-e*math.log2(count-1))if count>1 else 0.
def report(out):
    size=out['size'];mean=np.mean
    rate=mean(out['raw']);ent=mean(out['uncertainty']);cap=mean(out['cap'])
    box=dict(upper=cap,residual=ent,accuracy=rate,advantage=rate-cap,
             public_bound=lower(ent,1-rate,4),narrow_bound=0.,
             ambiguous=mean(size>1),restricted=mean(out['restricted']))
    for m in [1,2,3,4]:
        mask=(size==m);p=mean(mask)
        acc=mean(out['restricted'][mask])if mask.any()else 0.
        part=p*lower(math.log2(m),1-acc,m)
        box['narrow_bound']+=part
        box['freq_'+str(m)]=p
        box['resolved_'+str(m)]=p*acc
        box['bits_'+str(m)]=part
    assert -1e-7<=box['narrow_bound']<=ent+1e-7 and 0<=box['public_bound']<=ent+1e-7
    box['bits']=max(box['public_bound'],box['narrow_bound'])
    return {k:float(t)for k,t in box.items()}
def proof():
    checked=0;parts=0
    for v in itertools.product(range(4),repeat=4):
        if any(j>max(v[:i],default=-1)+1 for i,j in enumerate(v)):continue
        parts+=1
        k=max(v)+1
        guess=np.array(list(itertools.product(range(4),repeat=k)))[:,v]
        g=np.asarray(v)[:,None,None]
        for alias in itertools.permutations(range(4)):
            a=np.asarray(alias)[:,None]
            best=(guess==a[:,0]).mean(1).max()
            exact=bound(g,a,np.eye(4)[a]);values=report(exact)
            assert best==k/4 and np.isclose(best,values['upper'])
            assert np.isclose(values['bits'],values['residual'])
            for choice in (np.asarray(v)[:,None],guess[0][:,None],guess[-1][:,None]):
                unhelpful=report(bound(g,a,np.eye(4)[choice]))
                assert unhelpful['accuracy']<=best and abs(unhelpful['narrow_bound'])<1e-7
            checked+=len(guess)
    assert parts==15
    print('checked',parts,'partitions',checked,'deterministic assignments')
    from cl_alias import DESIGN,estimate,position,TABLE
    for j in range(4):
        z=np.eye(3)[TABLE[:,j]][None]+np.array([1.e3,0.,-1.e3])[None,None]
        assert np.all(z.argmax(2)==0)
        for k,m in DESIGN.items():
            if k not in ('code3','code9'):continue
            out=estimate(k,z[:,position(m)])
            assert np.allclose(out,np.eye(4)[j])
    rng=np.random.default_rng(166)
    for i in range(80):
        n=2048
        a=rng.random((4,n)).argsort(0)
        z=rng.integers(0,(i%4)+1,(4,n,1+i%2))
        p=rng.standard_normal((4,n,4))+(i/15)*np.eye(4)[a]
        d=bound(z,a,p);stats=report(d)
        assert np.isclose(stats['upper'],sum(len(set(map(tuple,y)))for y in z.transpose(1,0,2))/(4*n))
    print('all entropy and noiseless checks pass')
if __name__=='__main__':proof()

