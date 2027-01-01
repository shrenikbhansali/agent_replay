"""Check V9 report implications given each panel's exact pass-count proportions.

The outer half of each certificate holds for fixed question counts, including
ties. The inner half permits arbitrary replication of the observed histogram.
Requires only the standard library. No optimizer, fitted model or resampling.
"""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import accumulate
from math import comb, lcm
from pathlib import Path
import gzip
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
from rank2.check_gaps import records, curve, MATERIAL

PROOFS = HERE/'histogram_proofs.json.gz'
SCALE = 10**9


@lru_cache(None)
def weights(t,k):
    return tuple(comb(t-i-1,k-1) for i in range(t))


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def exposure(panel):
    """C[i] counts questions with at least i+1 passing answers."""
    h = panel['class_counts']
    assert len(h)==panel['t']+1 and sum(h)==panel['n']
    return [sum(h[i:]) for i in range(1,len(h))]


class Panel:
    def __init__(self, panel, archive):
        self.n,self.t,self.j = panel['n'],panel['t'],panel['j']
        self.u = [curve(panel,i) for i in range(self.j)]
        self.b = Q(str(panel['bands']['fband'][0]))
        self.c = exposure(panel)
        self.grid = [2**i for i in range(1,self.t.bit_length())]
        self.shown = [[round(10000*u[s]) for s in self.grid] for u in self.u]
        self.archive = archive
        self.prefix = list(accumulate(self.c))
        for i,u in enumerate(self.u):
            assert u[1]==Q(sum(self.c),self.t*self.n)
            x = [Q(int(x),int(panel['exact_den'])) for x in panel['exact_num'][i]]
            assert all(v*self.n<=c for v,c in zip(accumulate(sorted(x,reverse=True)),self.prefix))

    def initial(self,j,k,d):
        """Reuse any dual coefficients as a starting bound. The constant
        F1 term cancels since every histogram has exactly the same F1."""
        co = self.archive[j]['proofs'][str(k)][int(d==1)]['coef']
        return [round(Q(co.get(str(s),0))*SCALE) for s in self.grid]

    def outside(self,j,k,d,a):
        """Upper bound on d * F_k, with integer multiples of 1/SCALE."""
        assert len(a)==len(self.grid) and all(type(x) is int for x in a)
        t=self.t
        den=lcm(*(comb(t,s) for s in self.grid+[k]))
        v=[d*SCALE*(den//comb(t,k))*b for b in weights(t,k)]
        cost=0
        for s,y,p in zip(self.grid,self.shown[j],a):
            cost+=2*y*p+abs(p)
            z=p*(den//comb(t,s))
            v=[x-z*b for x,b in zip(v,weights(t,s))]
        # Within a row with m passes the residual cannot exceed the
        # sum of the m largest entries. Average over known pass counts.
        return Q(cost,20000*SCALE)+Q(dot(sorted(v,reverse=True),self.c),den*SCALE*self.n)

    def inside(self,j,k,d,proof):
        """A feasible synthetic profile. Rank means satisfy majorization."""
        den,z=proof
        assert type(den) is int and den>0
        assert len(z)==self.t and all(type(b) is int and 0<=b<=den for b in z)
        assert sum(z)*self.n==sum(self.c)*den
        assert all(v*self.n<=c*den for v,c in zip(accumulate(sorted(z,reverse=True)),self.prefix))
        def val(s):
            return Q(dot(z,weights(self.t,s)),den*comb(self.t,s))
        assert [round(10000*val(s)) for s in self.grid]==self.shown[j]
        return d*val(k)


def classify(panel,k,proofs,extend=None):
    """Bound every possible deterministic recommendation. Return + for
    a strict certificate and - if every single choice can strictly lose."""
    order=sorted(range(panel.j),key=lambda i:-panel.u[i][k])
    best=order[0]
    assert panel.u[best][k]>panel.u[order[1]][k]
    limits={}
    fixed=set()
    def enter(i,d):
        key=f'{i},{k},{d}'
        if key in proofs:
            a,x=proofs[key]
            low=panel.inside(i,k,d,x)
            fixed.add((i,d))
        else:
            a=panel.initial(i,k,d)
            low=d*panel.u[i][k]
        high=panel.outside(i,k,d,a)
        assert high>=max(low,d*panel.u[i][k])
        limits[i,d]=(low,high)
    for i in order:
        for d in (-1,1):
            enter(i,d)
    def decision(e):
        while True:
            uncertain=[]
            for i in order:
                rivals=[h for h in order if h!=i]
                loss0=max(limits[h,1][0] for h in rivals)+limits[i,-1][0]
                if loss0>e:
                    continue
                h=max(rivals,key=lambda h:limits[h,1][1])
                loss1=limits[h,1][1]+limits[i,-1][1]
                if loss1<e:
                    if e==0:
                        assert i==best
                    return True
                uncertain.extend([(i,-1),(h,1)])
            if not uncertain:
                return False
            missing=[(i,d) for i,d in uncertain if (i,d) not in fixed]
            assert extend and missing,(k,float(e),uncertain)
            i,d=missing[0]
            proofs[f'{i},{k},{d}']=extend(panel,i,k,d)
            enter(i,d)
    forced=decision(Q(0))
    safe=decision(Q(1,100))
    assert not forced or safe
    robust=decision(-panel.b)
    gap=panel.u[best][k]-panel.u[order[1]][k]
    strictlead=-limits[best,-1][1]-max(limits[i,1][1] for i in order[1:])
    assert (strictlead>0)==forced
    assert not robust or forced and gap>panel.b
    return (int(forced),int(not safe),int(gap>panel.b),int(forced and gap>panel.b),int(robust)),strictlead


def check(proofs,extend=None):
    source=json.loads(gzip.decompress(MATERIAL.read_bytes()))
    total=[0]*6
    head=[]
    for tag,doc,p in records():
        panel=Panel(p,source[tag]['powers'])
        proof=proofs.setdefault(tag,{}) if extend else proofs[tag]
        counts=[0]*6
        for k in range(2,panel.t+1):
            if k in panel.grid:
                continue
            row,lower=classify(panel,k,proof,extend)
            counts=[x+y for x,y in zip(counts,(1,)+row)]
            if tag in ('h6','h7') and 20<=k<=29:
                head.append((tag,k,lower,row[-1]))
        print(tag,*counts,'extra certificates',len(proof),flush=True)
        total=[x+y for x,y in zip(total,counts)]
    print('Omissions, forced, >1 pp risk, measured above band, above-band forced, lower above band:',total)
    print('Smallest lower bound among 20 in pp',min((float(x*100),tag,k) for tag,k,x,_ in head))
    print('Among the 20, guaranteed above band',sum(row[-1] for row in head))
    assert len(head)==20 and all(v>0 for _,_,v,_ in head)
    assert total==[515,377,80,58,58,15] and sum(row[-1] for row in head)==2
    return total


if __name__=='__main__':
    assert __debug__
    check(json.loads(gzip.decompress(PROOFS.read_bytes())))
