"""Paired task and seed estimates. This module reads no private simulator state."""
import numpy as np
class Paired:
    """Seed and cluster axes are crossed. Resample each axis once for all compared agents."""
    def __init__(self,groups,seeds=1,seed=1168,rep=10000):
        keys=sorted(set(groups));g=len(keys)
        assert seeds>=1 and g>1 and rep>=1000
        loc={value:i for i,value in enumerate(keys)}
        index=np.array([loc[k]for k in groups])
        self.inc=np.eye(g)[index]
        rng=np.random.default_rng(seed)
        group_counts=rng.multinomial(g,np.full(g,1/g),size=rep)
        self.weights=group_counts/(group_counts@self.inc.sum(0))[:,None]
        self.seeds=rng.multinomial(seeds,np.full(seeds,1/seeds),size=rep)/seeds
        self.shape=(seeds,len(index));self.groups=g
    def rows(self,x):
        x=np.atleast_2d(np.array(x,dtype=float))
        assert x.shape==self.shape and np.isfinite(x).all(),(x.shape,self.shape)
        return x
    def dist(self,delta):
        units=self.rows(delta)@self.inc
        task=(self.weights@units.T)
        return (task*self.seeds).sum(axis=1),task.mean(axis=1)
    def effect(self,delta,scale=100):
        x=self.rows(delta)
        both,task=self.dist(x)
        interval=lambda v:np.percentile(v*scale,[2.5,97.5]).tolist()
        return dict(mean=float(scale*x.mean()),interval=interval(both),fixed_seeds=interval(task),
                    by_seed=(scale*x.mean(axis=1)).tolist())
    def change(self,a,b,scale=100):
        a,b=self.rows(a),self.rows(b)
        return dict(self.effect(a-b,scale),a=float(scale*a.mean()),b=float(scale*b.mean()),
                    up=(a>b).sum(axis=1).tolist(),down=(a<b).sum(axis=1).tolist())
    def display(self,a0,a1,b0,b1,scale=100):
        a0,a1,b0,b1=map(self.rows,(a0,a1,b0,b1))
        return dict(none=self.change(a0,b0,scale),cue=self.change(a1,b1,scale),
                    interaction=self.effect((a0-b0)-(a1-b1),scale),
                    equal=self.effect((a0+a1-b0-b1)/2,scale),
                    effect_a=self.change(a1,a0,scale),effect_b=self.change(b1,b0,scale))
def test():
    a=Paired([1,1,2],1,rep=2000)
    assert a.effect([.5,.5,.5])['interval']==[50.,50.]
    q=a.change([1,0,1],[0,1,0])
    assert q['up']==[2]and q['down']==[1]and abs(q['mean']-100/3)<1e-12
    # With two paired seeds, resampling tasks alone cannot capture between-fit variation.
    b=Paired([1,1,2],2,rep=2000)
    d=b.effect([[1,1,1],[-1,-1,-1]])
    assert d['interval']==[-100.,100.]and d['fixed_seeds']==[0.,0.]
    v=a.display([1]*3,[1]*3,[0]*3,[1]*3)
    assert v['interaction']['mean']==100 and v['effect_b']['mean']==100
    # Explicit cluster duplication on an unequal-size panel.
    x=np.array([1.,-1.,1.,1.,0.]);groups=np.array([2,1,2,2,1])
    sampler=Paired(groups,1,seed=113,rep=1000)
    counts=np.random.default_rng(113).multinomial(2,[.5,.5],size=1000)
    direct=[np.repeat(x,n[groups-1]).mean()for n in counts]
    assert np.allclose(direct,sampler.dist(x)[0])
    print('bootstrap checks passed')
if __name__=='__main__':test()
