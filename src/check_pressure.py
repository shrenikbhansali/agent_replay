"""Tests independent of any benchmark outcome for 277. Use longest walks and discrete enumeration."""
import itertools,sys,math,numpy as np
from skill_pressure import lift,adjust,one,route,collapse
from solver_data import ROOT,write
OUT=ROOT/'results'/'skills'
def positive(n,arcs,eps=1e-9):
    # A positive cycle exists iff n iterations of synchronous relaxation still improve a distance.
    w=np.full((n,n),-np.inf)
    np.fill_diagonal(w,0.)
    for a,b,c in arcs:w[a,b]=max(w[a,b],c)
    y=np.zeros(n)
    for step in range(n):
        z=(y[:,None]+w).max(0)
        if max(z-y)<=eps:return False
        y=z
    return True
def discover(i,j,h,case,keys,d):
    k=max(keys)+1
    comp=[(keys[s]*d+b,keys[s]*d+a,v)for a,b,v,s in zip(i,j,h,case)]
    if positive(k*d,comp):return np.inf
    changes=[(x*d+a,z*d+a)for x,z in itertools.permutations(range(k),2)for a in range(d)]
    if not positive(k*d,comp+[(a,b,0)for a,b in changes]):return 0.
    l=0;u=sum(abs(v)for v in h)
    for _ in range(31):
        m=(l+u)/2
        if positive(k*d,comp+[(a,b,-2*m)for a,b in changes]):l=m
        else:u=m
    return u
def main():
    rng=np.random.default_rng(277)
    counts=dict(radius=0,infinite=0,positive=0,trivial=0,slack=0,gauge=0,discrete=0,hyper=0)
    for _ in range(125):
        n=int(rng.integers(2,10));d=int(rng.integers(2,6))
        case=np.repeat(np.arange(n),rng.integers(1,4,size=n))
        keys=rng.integers(0,rng.integers(1,n+1),size=n)
        j,i=np.array([rng.choice(d,2,replace=False)for q in case]).T
        h=rng.integers(-6,7,size=len(case)).astype(float)/4
        expected=discover(i,j,h,case,keys,d)
        val,y=collapse(i,j,h,case,keys,d,np.inf,radius=True)
        assert (np.isinf(val)and np.isinf(expected))or abs(val-expected)<1e-6
        counts['infinite' if np.isinf(val)else 'positive'if val>1e-6 else'trivial']+=1
        counts['radius']+=1
        a=lift(i,j,d)
        prev=np.inf
        for B in [0.,.25,1.,2.]:
            opt=adjust(a,h,case,keys,B)
            assert opt.value<=prev+1.e-6
            prev=opt.value
            assert np.max(np.abs(opt.imbalance))<1e-6
            assert (opt.value<1e-6)==(val<=B+1e-6)
            q=opt.shared+opt.memory[keys]
            assert (q[case,i]-q[case,j]+opt.slack[case]>=h-1e-6).all()
            counts['slack']+=1
        v=rng.normal(size=d)
        move=adjust(a,h+a@v,case,keys,1.)
        assert abs(move.value-adjust(a,h,case,keys,1.).value)<1e-6
        counts['gauge']+=1
        fit=adjust(a,h,case,keys,0.7,price=.1,read=.25,R=1.)
        assert abs(fit.dual-fit.value)<1.e-6
        # For arbitrary linear priority corrections the dual still certifies the optimum.
        b=rng.normal(size=(d,4));b=b-b.mean(0)
        fit=adjust(a@b,h,case,keys,.55,price=.125,read=.03125,R=1.)
        assert np.allclose(fit.dual,fit.value)
        counts['hyper']+=1
    for _ in range(40):
        # Tiny two-dimensional LP. Difference constraints and integer bounds give integer grid optima.
        # Each task here supplies one comparison only.
        n=4;case=np.arange(n);keys=rng.permutation([0,0,1,1])
        i=rng.integers(0,2,size=n);j=1-i;h=rng.integers(-3,5,size=n)
        fit=adjust(lift(i,j,2),h,case,keys,1.,price=.1,read=.25,R=1.)
        choices=np.asarray(list(itertools.product(range(-1,2),repeat=6)))
        scores=choices[:,:2][:,None,:]+choices[:,2:].reshape(-1,2,2)
        obj=.1*np.abs(choices[:,:2]).sum(1)+.25*np.abs(choices[:,2:]).sum(1)
        obj+=np.maximum(0,h-scores[:,keys,i]+scores[:,keys,j]).sum(1)
        assert abs(fit.value-obj.min())<1e-6
        counts['discrete']+=1
    for b in [0,.25,.5,1,1.5]:
        x=collapse([0,1],[1,0],[1.,1.],[0,1],[0,1],2,b)
        assert np.isclose(x.value,max(0,2-4*b))
    print(counts,flush=True)
    write(OUT/'conflicts277_checked.json',counts)
if __name__=='__main__':main()
