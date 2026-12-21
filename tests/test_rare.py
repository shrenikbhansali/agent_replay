import unittest
from itertools import product,combinations
import numpy as np
import rare
import rare_risk as r
from dataclasses import replace


class RareTests(unittest.TestCase):
    def test_rare(self):
        assert int(rare.rarest([2,4,3,5]))==0
        assert int(rare.rarest([2,4,1,5]))==2
        assert int(rare.rarest([0,0,3,2]))==3
        for a in product(range(4),repeat=4):
            v=np.array(a)[r.END]
            for i in np.flatnonzero(v.sum(1)==v.sum(1).min()):
                assert v.prod(1)[i]==v.prod(1).min()
            if sum(a):
                x=np.argmin(v.sum(1))
                h=v.sum(1).min()/2
                nu=np.zeros(4);nu[r.END[x]]=h
                opposite=np.arange(2)+2*(1-x//2)
                for z in opposite:
                    i=int(next(j for j in r.END[z] if j not in r.END[x]))
                    nu[i]=v[z].sum()-h
                assert np.allclose(nu[r.END].sum(1),v.sum(1)) and min(nu)>=h
                assert np.isclose(nu[r.END].prod(1).min(),h*h)

    def test_all_assignments(self):
        # Enumerate assignments, both folds and every SRS result, without Monte Carlo.
        rng=np.random.default_rng(21393)
        for q in [[0,1,2,3,0,3,2],[1,0,1,3,2,2,1]]:
            N=len(q)
            a=np.array(q)
            pairs=np.stack((a//2,a%2),1)
            fold=np.array_split(np.arange(N),2)
            for mode in (None,0,1,2,3):
                obs=[]
                for D in product((0,1),repeat=len(a)):
                    D=np.array(D)
                    log=pairs[np.arange(N),D]+2*D
                    requests=rare.plan(log,3,rng,folds=fold,orientation=mode)
                    choices=[]
                    ex=[];s2=[]
                    for req in requests:
                        valid=req.idx if req.use_srs else req.idx[req.log==req.orient]
                        choices.append(list(combinations(valid,len(req.selected))))
                        counts=np.bincount(D[req.idx]*4+a[req.idx],minlength=8).reshape(1,2,4)
                        n,mean,coef,m=r.orientation_eval(counts,np.array([req.orient]))
                        b=len(req.selected)
                        assert b<=3
                        ex.append(n/N*mean[0])
                        s2.append((n/N)**2*coef[0]*(1/b-1/m[0]) if b else np.zeros(4))
                    ys=[]
                    for decisions in product(*choices):
                        selection=[replace(req,selected=np.array(ids,int)) for req,ids in zip(requests,decisions)]
                        keys=np.concatenate([req.selected for req in selection])
                        assert len(keys)==len(np.unique(keys))<=3
                        answers={i:pairs[i,1-D[i]] for i in keys}
                        ys.append(rare.estimate(selection,answers,r.SCORE))
                    obs.append(np.mean(ys,axis=0))
                    assert np.allclose(obs[-1],np.sum(ex,axis=0))
                    assert np.allclose(np.var(ys,axis=0),np.sum(s2,axis=0))
                assert np.allclose(np.mean(obs,axis=0),r.SCORE[a].mean(0),atol=1e-11)

    def test_ambiguity_srs(self):
        a=np.array([0,0,1,3,1,2])
        rng=np.random.default_rng(9273)
        for _ in range(5):
            D=rng.integers(2,size=len(a))
            tab=np.bincount(4*D+a,minlength=8).reshape(1,2,4)
            M,v=r.ambiguity(tab)
            for j in range(4):
                ell=2*D+np.where(D==0,a//2,a%2)
                scores=r.SCORE[r.END[ell],j]
                need=np.ptp(scores,axis=1)>0
                mid=scores.mean(1)
                errors=r.SCORE[a,j]-mid
                b=min(2,M[0,j])
                val=[]
                for ids in combinations(np.flatnonzero(need),b):
                    val.append(mid.mean()+M[0,j]/len(a)*np.mean(errors[list(ids)]) if b else mid.mean())
                assert np.allclose(np.mean(val),r.SCORE[a,j].mean())
                assert np.allclose(np.var(val),v[0,j]*max(0.,1/2-1/max(1,M[0,j])))


if __name__=='__main__':unittest.main()
