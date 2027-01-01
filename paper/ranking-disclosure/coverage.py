"""A short certificate at K=28. All values below are in percentage points."""
from fractions import Fraction as Q
from math import comb
import json, gzip
from pathlib import Path

def weights(k):
    return [Q(comb(32-i,k-1),comb(32,k)) for i in range(1,33)]

def limits(cap):
    a,b=Q(21,32),Q(7,16)
    e=Q(5,1000)
    v=[x-a*y-b*z for x,y,z in zip(weights(28),weights(32),weights(16))]
    assert v[0]==v[1]==0 and max(v)==0 and sum(v)==-Q(3,32)
    lo=a*(Q('77.08')-e)+b*(Q('76.16')-e)+sum(v)*cap
    assert weights(28)[0]==Q(7,8) and sum(weights(28)[1:])==Q(1,8)
    hi=Q(7,8)*(Q('73.56')+e)+cap/8
    return lo,hi

def main():
    assert __debug__
    lower,upper=limits(Q(61000,733))
    assert lower-upper==Q(1242801,938240)>Q('1.324')
    assert lower>Q('76.096') and upper<Q('74.772')
    a,b=limits(Q(84))
    assert a-b>Q('1.15')
    print('Certificate at 28 with exact coverage',float(lower),float(upper),float(lower-upper))
    print('With coverage bounded by 84 percent',float(a-b))
    data=Path(__file__).resolve().parents[2]/'rank2/evidence'
    m=json.loads((data/'census/h6_census.json').read_bytes())
    assert m['models']==['prm-7b','sky-8b']
    assert m['t']==32 and m['n']==733 and m['class_counts'][0]==123
    assert sum(i*h for i,h in enumerate(m['class_counts']))==14903
    rows=[[Q(int(v),int(m['exact_den'])) for v in num] for num in m['exact_num']]
    def f(j,k):return sum(x*w for x,w in zip(rows[j],weights(k)))
    assert [[round(f(i,s)*10000) for s in (2,4,8,16,32)] for i in range(2)]==[
        [6952,7307,7495,7616,7708],[6909,7195,7308,7338,7356]]
    assert round((f(0,28)-f(1,28))*100000)==3453
    assert round(100000*m['bands']['fband'][0])==2046
    archive=json.loads(gzip.decompress((data/'reporting/gap_witnesses.json.gz').read_bytes()))
    lo,hi=[Q(row['bounds']['28'][j]) for j,row in enumerate(archive['h6']['powers'])]
    assert (hi-lo)*100>Q('1.22')
    assert round(lo*100000)==74911 and round(hi*100000)==76132
    print('Without coverage, limiting adverse lead',float(100*(hi-lo)))
if __name__=='__main__':main()
