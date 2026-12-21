"""Independent recursion over arbitrary subsets of the 2n *labeled* bits."""
import functools,itertools,unittest,math
import numpy as np
import round_game as rg


def brute(n,b,W,prior):
    """Bayes estimator over all 4**n ordered data sets, all legal bit masks."""
    index={h:j for j,h in enumerate(rg.histograms(n,4))}
    ids=np.arange(4**n)
    x=np.array([(ids>>(2*i+1))&1 for i in range(n)]).T
    y=np.array([(ids>>(2*i))&1 for i in range(n)]).T
    XY=2*x+y
    hist=[tuple(np.bincount(row,minlength=4)) for row in XY]
    rho=np.array([prior[index[t]]/rg.multinomial(t) for t in hist])
    f=(XY==1).sum(axis=1)
    r=np.maximum(1,np.maximum(x.sum(axis=1),y.sum(axis=1)))
    assert abs(rho.sum()-1)<1.e-12
    mass=n*rho/r**2
    charge=np.array([(W*x[j].sum()+y[j].sum()) for j in ids])
    @functools.lru_cache(maxsize=None)
    def recurse(mask,obs,left):
        total=charge[mask]
        avail=(ids&mask)==obs
        if not left or total==n:
            wt=mass[avail]
            if not wt.sum():return 0.
            t=f[avail];u=wt@t/wt.sum()
            return wt@((t-u)**2)
        ok=ids[(ids>0)&((ids&mask)==0)&(charge<=n-total)]
        best=math.inf
        for a in ok:
            answers=np.unique(ids[avail]&a)
            val=sum(recurse(int(mask|a),int(obs|t),left-1) for t in answers)
            best=min(best,val)
        return best
    return recurse(0,0,b)


class Direct(unittest.TestCase):
    def test_dense(self):
        rng=np.random.default_rng(713)
        worst=0.
        for n,w in [(1,1),(2,1),(2,2),(3,1),(3,2),(4,1),(4,2),(4,3)]:
            for b in range(1,n+1):
                game=rg.Game(n,b,w)
                for alpha in [1.,.12]:
                    prior=rng.dirichlet(np.full(len(game.tables),alpha))
                    v=game.bayes(prior)[0]
                    raw=brute(n,b,w,prior)
                    err=abs(v-raw)
                    worst=max(err,worst)
                    self.assertAlmostEqual(raw,v,places=12,msg=(n,w,b))
        print('Maximum discrepancy between bitwise and aggregated Bayes risks',worst)


if __name__=='__main__':unittest.main()
