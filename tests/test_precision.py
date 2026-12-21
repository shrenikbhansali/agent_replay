"""Independent finite checks of the identities in the precision supplement.

The first test charges posterior variance to *all* deterministic decision
trees on one row. The second explores every order of the binary population
under a deliberately irregular stopping rule. No fitted audit choices.
"""
from fractions import Fraction as F
import unittest,itertools,math
import numpy as np


def treegaps(w):
    """Exact posterior losses plus shadow cost, recursively evaluating every tree."""
    W=sum(w);p=F(1,4*W); k=len(w)
    v=p*(2-p)/4;price=v/(1+W*p)
    Y=0
    def visit(state):
        rem=[i for i,x in enumerate(state) if x is None]
        y=p if state[0] is None else state[0]
        targets=[y*(F(1,2) if bit is None else (1-bit)) for bit in state[1:]]
        variance=sum(F(c,W)*t*(1-t) for t,c in zip(targets,w))
        # Compare equality count as well as the best objective.
        def branch(i,bit):
            child=state[:i]+(bit,)+state[i+1:]
            return visit(child)
        values={variance:1}
        for i in rem:
            mass=p if i==Y else F(1,2)
            charge=price*(1 if i==Y else w[i-1])
            for (a,na),(b,nb) in itertools.product(branch(i,0).items(),branch(i,1).items()):
                val=(1-mass)*a+mass*b+charge
                values[val]=values.get(val,0)+na*nb
        return values
    values=visit((None,)*(k+1))
    assert min(values)==v and sorted(values)[1]>v
    efficient=1
    for h in range(1,k+1):
        efficient=h*efficient**2
    assert values[v]==efficient+1,(w,values[v],efficient)
    return sum(values.values()),sorted(values)[1]-v


def stop_identities(n,m):
    x=F(m,n)
    # At every length preserve at least 3 unseen elements to test all
    # three factorial identities. Stop using the observed order itself.
    means=[F() for _ in range(4)];paths=0
    for pos in itertools.combinations(range(n),m):
        Y=[int(i in pos) for i in range(n)]
        t=1
        while t<n-3 and (2*sum(Y[:t])+Y[t-1]+t)%5!=2:
            t+=1
        c=sum(Y[:t]);L=n-t;y=F(m-c,L)
        z=F(c-t*x,n-t)
        assert z==x-y
        for W in [1,2,6]:
            B=n-t-W*c
            assert L*(1+W*x-W*z)==n*W*x+B
            assert L*(1-W*z)==t*W*x+B
        pair=y*(1-y)/(L-1)
        triple=2*y*(1-y)*(2*y-1)/((L-1)*(L-2))
        means[0]+=z
        means[1]+=z*z-pair
        means[2]+=z**3-3*z*pair+triple
        means[3]+=math.prod(x-r for r in Y[-3:])
        paths+=1
    assert means[0]==0 and means[1]==-paths*x*(1-x)/(n-1)
    assert means[2]==means[3]==paths*2*x*(1-x)*(2*x-1)/((n-1)*(n-2))


def check_integral(k):
    """One-dimensional tilted multinomial with arbitrary partial observations.

    Integrate the information identity over the T=1 probability. The
    conditional law on each side of T is fixed, so the log-likelihood score
    for an observation with latent T is the one in the proof. Evaluate the
    two sides by quadrature and summing every possible leaf separately.
    """
    # The root distribution is Beta(2,3). Truncate neither the prior nor the data.
    pts,weights=np.polynomial.legendre.leggauss(128)
    loss=first=second=penalty=0.
    for x,w in zip((pts+1)/2,weights/2):
        w*=12*x*(1-x)**2
        # X is correct, wrong indicated by the second bit. T=Y*correct.
        probs={(1,0):x,(1,1):(1-x)*.31,(0,1):(1-x)*.44,(0,0):(1-x)*.25}
        p=x+(1-x)*.31;g=p*k
        b=g*(2-5*x)+k*.69*x*(1-x)
        # Three rows. Query old first, possibly current on a different row.
        leaves={}
        for tab in itertools.product(probs,repeat=3):
            a=tab[0][1];y=tab[1+a][0]
            z=tab[0][0] if not y else tab[2-a][1]
            mass=math.prod(probs[t] for t in tab)
            total=sum(t==(1,0) for t in tab)
            leaf=leaves.setdefault((a,y,z),[0.,0.,0.])
            leaf[0]+=mass;leaf[1]+=mass*total;leaf[2]+=mass*total**2
        for (a,y,z),(mass,t,s) in leaves.items():
            M=t/mass
            V=s/mass-M*M
            A=.75*a-.31*y+.25*z
            score=g*(M-3*x)+b
            loss+=w*mass*(V+(A-M)**2)
            first+=w*mass*(A-M)*score
            second+=w*mass*g*V
            penalty+=w*mass*((1+2*g)*V-g**2*(M-3*x)**2-b*b+(A-M-score)**2)
    np.testing.assert_allclose([first,loss],[second,penalty],atol=1e-11,rtol=0)


class Precision(unittest.TestCase):
    def test_rows(self):
        for w in [(1,),(2,),(35,),(1,1),(1,4),(3,2),(1,1,1),(1,2,3)]:
            print('posterior trees, gap',w,treegaps(w))

    def test_tail(self):
        for n in (5,7,10,12):
            for m in range(n+1):stop_identities(n,m)

    def test_information(self):
        for W in (1,2,4):check_integral(W)


if __name__=='__main__':unittest.main(verbosity=2)

