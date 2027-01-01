"""Describe the conflicting-neighbor omissions on the existing reports."""
from pathlib import Path
import sys
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from rank2.check_gaps import records,curve

n=m=0
for tag,_,p in records():
    values=[curve(p,i) for i in range(p['j'])]
    def col(k):return [round(10000*x[k]) for x in values]
    def tops(c):return {j for j,v in enumerate(c) if v==max(c)}
    for k in range(2,p['t']):
        a=2**(k.bit_length()-1)
        if a==k:continue
        l=col(a);r=col(2*a)
        if tops(l)&tops(r):continue
        actual=[x[k] for x in values]
        pred=[Q((2*a-k)*x+(k-a)*y,a*10000) for x,y in zip(l,r)]
        best,runner=sorted(range(len(values)),key=lambda i:-actual[i])[:2]
        assert tops(pred)=={best}
        near=min(tops(l if k-a<=2*a-k else r),key=lambda j:p['models'][j])
        n+=1;m+=int(near!=best)
        gap=100*(actual[best]-actual[runner])
        estimate=100*(pred[best]-pred[runner])
        print(tag,k,','.join(p['models'][i] for i in (best,runner)),
              f'gap {float(gap):.4f} pp, interpolated gap {float(estimate):.4f} pp, nearest correct {near==best}')
assert (n,m)==(7,3)
