"""Additional author-side check of the fixed example. This is outside the scored PDF."""
from pathlib import Path
from fractions import Fraction as Q
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'paper/ranking-disclosure-fixed'))
from fixed import D,records
from rank2.shape import variation

tag,_,p=next(row for row in records() if row[0]=='ppe_ifeval')
n=p['n']
def profile(j):
    return [Q(int(x),int(p['exact_den'])) for x in p['exact_num'][j]]
observed=[variation(profile(i)) for i in range(p['j'])]
assert all(abs(float(x)-a)<1e-12 for x,a in zip(observed,p['positive_variation']))
print('Observed IFEval range',float(min(observed)),float(max(observed)))
assert sum(abs(z) for z in D)==370
print('Fraction of scores moved per affected judge',370/(n*p['t']))
for j,sign in [(10,1),(11,-1)]:
    alt=[x+Q(sign*z,n) for x,z in zip(profile(j),D,strict=True)]
    assert variation(alt)>max(observed)
    print(p['models'][j],float(observed[j]),float(variation(alt)))
