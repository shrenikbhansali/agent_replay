import unittest
from itertools import product,combinations
import numpy as np
import menu
import missed as m
import ordinal_design as d
import ordinal_risk as o


class OrdinalTests(unittest.TestCase):
    def test_grid(self):
        for q in (2,3):
            rng=np.random.default_rng(q)
            for _ in range(15):
                k=rng.integers(1,100,size=3)
                v=m.certify(k,q,L=2048)
                assert (q==3)==(v['C_hi']<v['Q_lo'])
                val=m.value(k/sum(k),q,np.linspace(0,np.pi/2,20001))
                assert val.max()<v['C_hi']+1e-13
                assert abs(val.max()-v['C_lo'])<1e-7

    def test_rates(self):
        rng=np.random.default_rng(71375)
        for n in [1,2,3,4]:
            N=rng.integers(1,15,size=n)
            v=rng.exponential(size=(5,n,2))*(rng.uniform(size=(5,n,2))>.5)
            v[-1,:,:]=0.
            opt=d.fit_rates(v,N)
            for prob,val in zip(opt,v):
                b=menu.allocation(val,N/N.sum())['upper']
                achieved=np.sqrt(np.max((N**2/np.maximum(prob,1e-14))@val))/N.sum()
                assert abs(achieved-b)<1e-6
            probs=d.fit_rates(v,N,.02)
            for b in range(n,N.sum()+1):
                assert np.all(d.spend(probs,N,b).sum(-1)==b)

    def test_projection(self):
        rng=np.random.default_rng(73094)
        A,f,g,h,hb=m.instance(3)
        p=rng.dirichlet(np.ones(9),size=(11,3))
        z=d.weighted_fit(A,f,p,1.)
        expected=(A*p[:,:,None,:])@f/(p@A.T)[:,:,:,None]
        assert np.allclose(z,expected)
        for gamma in [.02,.3,.8,1.]:
            z=d.weighted_fit(A,f,p,gamma)
            def score(h):
                v,m,_,_=d.moments(A,f,h,p)
                return m+gamma*v
            assert np.all(score(z)<=score(hb[None])+1e-11)
            for _ in range(8):assert np.all(score(z)<=score(z+rng.standard_normal(z.shape)*.012)+1e-11)

    def test_actual_estimator(self):
        # All first-side assignments and second samples including pilot on two nonempty strata.
        q=3
        P=d.Parameters(q,np.array([3,0,3]),5)
        A,f=P.table[:2]
        v=[np.array([0,2,7]),np.array([3,5,8])]
        full=np.asarray([np.bincount(x,minlength=9) for x in v])
        target=(full[:,:,None]*f).sum((0,1))/P.n
        for i,j in product(range(3),repeat=2):
            first=[np.array([i]),np.array([j])]
            first_state=[x[I] for x,I in zip(v,first)]
            paid=np.asarray([np.bincount(x,minlength=9) for x in first_state])[None,:,:]
            h,p=P.decisions(P.N-1,paid,'full')
            a,b,spent,bytype=o.variance_srs(P,paid,full,h,p)
            n=bytype[0]-1
            comb=[list(combinations(sorted(set(range(3))-set(ids)),m)) for m,ids in zip(n,first)]
            outcomes=[]
            for which in product((0,1),repeat=P.n):
                L=[np.where(flags,S%q+q,S//q) for flags,S in zip(np.array(which).reshape(2,-1),v)]
                for s in product(*comb):
                    choices=[np.asarray(ids) for ids in s]
                    states=[S[c] for S,c in zip(v,choices)]
                    outcomes.append(d.score_srs(P,L,first,first_state,choices,states,h[0]))
            assert np.allclose(np.mean(outcomes,axis=0),target,atol=1e-12,rtol=0.)
            assert np.allclose(np.var(outcomes,axis=0),a+b,atol=1e-12,rtol=0.)

    def test_wr(self):
        q=2;P=d.Parameters(q,np.array([2,0,2]),4)
        A,f=P.table[:2]
        pairs=np.array([[0,1],[1,2]])
        full=np.sum(np.eye(4)[pairs],axis=1).astype(int)
        # Pilot consists of the second row from each type.
        paid=np.eye(4,dtype=int)[pairs[:,1]][None,:,:]
        h,p=P.decisions(P.N,paid,'cyclic')
        a,b,spent,bytype=o.variance_wr(P,paid,full,h,p)
        w=np.repeat(p[0]/P.N,P.N)
        target=(full[:,:,None]*f).sum((0,1))/P.n
        res=f-A.T@h[0]
        residual=np.concatenate([x[y] for x,y in zip(res,pairs)])/(P.n*w)[:,None]
        obs=[];cost=[];ww=[]
        for labels in product((0,1),repeat=P.n):
            L=np.where(np.asarray(labels).reshape(2,-1),q+pairs%q,pairs//q)
            start=h[0,np.arange(2)[:,None],L].mean((0,1))
            for i,j in product(range(4),repeat=2):
                obs.append(start+.5*(residual[i]+residual[j]))
                ww.append(w[i]*w[j]/16)
                cost.append(len({1,3,i,j}))
        assert np.allclose(np.asarray(ww)@obs,target)
        assert np.allclose(np.asarray(ww)@(np.array(obs)-target)**2,a+b)
        assert np.isclose(np.dot(ww,cost),spent[0])

    def test_conditional(self):
        for q in (2,3):
            x,y=np.indices((q,q)).reshape(2,-1)
            pair=np.tile(np.stack([x,y],1),(3,1))
            D=np.repeat([-1,1,0],len(x))
            p=np.random.default_rng(5923).dirichlet(np.ones(q),size=(len(D),2))
            st=m.Study({},p,pair,D)
            elig,u,z,v=o.conditional_inputs(st)
            for i in range(len(D)):
                for j in (0,1):
                    possibles=[k for k in range(len(D)) if D[i]==D[k] and pair[i,j]==pair[k,j]]
                    si=sorted(possibles,key=lambda k:pair[k,1-j])
                    f=st.scores[si]
                    assert np.allclose(u[i,j],p[i,1-j]@f-st.scores[i])
                    assert np.allclose(z[i,j],f.max(0)/2-st.scores[i])
                    assert elig[i,j]==(np.ptp(f,axis=0)>0).any()
                    assert np.isclose(v[i,j],(p[i,1-j]@((f-p[i,1-j]@f)**2)).sum())


if __name__=='__main__':unittest.main()
