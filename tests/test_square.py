import unittest
import itertools
from dataclasses import replace
import numpy as np
import square as s
import square_risk as sr


class SquareTest(unittest.TestCase):
    def test_change_of_basis(self):
        rng=np.random.default_rng(184)
        for _ in range(50):
            f=rng.normal(size=(4,6))
            d=rng.normal(size=(20,4,6))
            z=s.edge_weights(f,d)
            direct=f[0]-f[1]-f[2]+f[3]
            assert np.allclose(z.sum(1),direct)
            assert np.allclose(s.shift(f,z),d-d.mean(1,keepdims=True))
            g=s.scores(f,d)
            assert np.allclose(g[:,:,0]-g[:,:,1],2*z)
            for ix in range(4):
                ids=np.where(s.PAIR==ix)
                assert np.allclose(g[:,ids[0],ids[1],:].mean(1),f[ix])

    def test_law_identity(self):
        rng=np.random.default_rng(411)
        for _ in range(25):
            p=rng.dirichlet(np.ones(4))
            q=rng.uniform(.001,1.,size=4)
            m=s.A@p
            f=rng.normal(size=(4,3))
            d=rng.normal(size=(4,3));d-=p@d
            u=s.edge_weights(f,d)
            a=m*q
            check=p@(d*d)+(1/a-1/m)*p[s.PAIR].prod(1)@(u*u)
            g=s.scores(f,d)
            post=p[s.PAIR]/(2*m[:,None])
            avg=(post[...,None]*g).sum(1)
            vg=(post[...,None]*g*g).sum(1)-avg*avg
            got=m@(avg*avg+vg/q[:,None])-p@(f*f)
            assert np.allclose(check,got)
            x,y=p[2:].sum(),p[1]+p[3]
            high,frac=s.worst(d,a,f,x,y)
            assert np.min(high-check)>-1e-7
            lo,hi=s.vertices(x,y)
            for j,z in enumerate(frac):
                nu=z*hi+(1-z)*lo
                val=nu@d[:,j]**2-(nu@d[:,j])**2+((1/a-1/m)*nu[s.PAIR].prod(1))@(u[:,j]**2)
                assert np.allclose(val,high[j])

    def test_enumerate_all(self):
        # Fixed folds, every first assignment, then every legal stratified sample.
        rng=np.random.default_rng(1443)
        for a in [np.array([0,0,1,1,2,3,3]),np.array([3,1,2,0,3,2,2])]:
            n=len(a)
            pair=np.c_[a//2,a%2]
            folds=np.array_split(np.arange(n),2)
            target=s.SCORE[a].mean(0)
            D=np.array(list(itertools.product([0,1],repeat=n)))
            tab=np.zeros((len(D),2,2,4),int)
            for j,idx in enumerate(folds):
                for i in idx:tab[np.arange(len(D)),j,D[:,i],a[i]]+=1
            h=[sr.Half(tab[:,j],tab[:,1-j]) for j in range(2)]
            for version in ['reg','all']:
                lib=s.Library(10,version)
                for B in [2,5,7]:
                    got=[]
                    coef=[t.candidate(b,lib) for t,b in zip(h,[(B+1)//2,B//2])]
                    theory=sum(t.n/n*x[0] for t,x in zip(h,coef))
                    var=sum((t.n/n)**2*x[1] for t,x in zip(h,coef))
                    for j,c in enumerate(D):
                        log=pair[np.arange(n),c]+2*c
                        request=s.plan(log,B,rng,lib,folds=folds)
                        orders=[]
                        for r in request:
                            if r.fallback:
                                orders.append(list(itertools.combinations(r.ix,len(r.order))))
                            else:
                                groups=[list(itertools.combinations(r.ix[r.first==ell],sum(log[r.order]==ell))) for ell in range(4)]
                                orders.append([list(itertools.chain(*p)) for p in itertools.product(*groups)])
                        outcomes=[]
                        for picks in itertools.product(*orders):
                            jobs=[replace(r,order=np.asarray(idx,dtype=int)) for r,idx in zip(request,picks)]
                            answers={i:pair[i,1-c[i]] for r in jobs for i in r.order}
                            assert len(answers)==B
                            outcomes.append(s.estimate(jobs,answers))
                        assert np.allclose(np.mean(outcomes,0)-target,theory[j])
                        assert np.allclose(np.var(outcomes,0),var[j])
                        got.append(np.mean(outcomes,0))
                    assert np.allclose(np.mean(got,0),target)


if __name__=='__main__':unittest.main()
