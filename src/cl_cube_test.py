"""Independent finite checks including degeneracy, brute-force probabilities and margin formula."""
from cl_cube_eval import *

def test():
    rng=np.random.default_rng(155)
    n=CASES
    for ds,s in product(DSETS,SEEDS):
        tab=population(ds,s)
        details=arrays(tab)
        col,blank,rect,z,_,_,_=details
        target=np.repeat(blank[:,None],M,axis=1)
        truth=np.stack((z,target,target),axis=1)
        ideal=behavior(blank,truth,details)
        assert all(v.all()for k,v in ideal.items()if k.startswith('mean')or k.startswith('F')or k.startswith('J'))
        const=behavior(blank,np.repeat(target[:,None],3,axis=1),details)
        assert not (const['F2']|const['F81']).any()and const['always_default'].all()
        fake={'match':np.eye(3)[z]*5.,'other':np.eye(3)[target]*4.,'review':np.eye(3)[target]*4.,'blank':np.eye(3)[blank[:,None]]}
        lex=np.concatenate([np.eye(4)[col],np.zeros((n,4))])
        cuts={k:.1 for k in NAMES[2:]}
        y,ans=calc(fake,cuts,lex)
        assert np.array_equal(y,blank)
        for k,v in ans.items():assert np.array_equal(v,truth),k
        # All forms of inference must use their own list. Changing one must leave every other list intact.
        alt=fake.copy();alt['other']=rng.normal(size=(n,M,3));alt['review']=rng.normal(size=(n,M,3))
        a,t=calc(alt,cuts,lex)
        for k,v in ans.items():assert np.array_equal(t[k][:,0],v[:,0])
        noise=rng.integers(3,size=(n,3,M))
        scores=behavior(blank,noise,details)
        for i in range(8):
            b=blank[i];j=col[i]
            xs=[];ys=[]
            for row,vals in enumerate(TABLE):
                if vals[j]==b:continue
                c=vals.copy();c[j]=b
                both=noise[i,0,row]==vals[j]and noise[i,0,position(c)]==b
                xs.append(both)
                for other in range(3):
                    c[j]=other
                    ys.append(both and noise[i,1,position(c)]==b and noise[i,2,row]==b)
            assert np.isclose(scores['mean_F'][i],np.mean(xs))and np.isclose(scores['mean_J'][i],np.mean(ys))
        for tt in ('full','code3','code9'):
            for k in BLOCKS:
                f=functionals(fake[k],tt,col,blank,k=='match')
                assert f['certified'].all() and f['exact'].all()
        print('passed',ds,s,n,flush=True)
    x=rng.normal(size=(1024,4));a=rng.normal(size=(1024,3))
    x[:8]=0;a[:8]=0
    z=a[:,None,:]+np.einsum('ni,tia->nta',x,HOT)
    col=rng.integers(4,size=len(a));default=rng.integers(3,size=len(a))
    for noise in [0.,1.e-4,.05,3.,100.]:
        h=z+rng.normal(size=z.shape)*noise
        for kind in ('full','code3','code9'):
            y,idx,b,w,p=fit(h,kind)
            if not noise:assert np.allclose(w,x)and np.allclose(b,center(a))and np.allclose(p,center(z))
            for status in (True,False):
                r=functionals(h,kind,col,default,status)
                assert all(np.isfinite(u).all()for u in r.values())
                if not noise:assert np.allclose(r['observed_margin'],r['margin'])and np.max(r['bound'])<1.e-10
    print('margin and energy checks',len(a)*5*3*2)
if __name__=='__main__':test()
