"""Sharp simultaneous bounds under known grade marginals and monotone rank profiles."""
from fractions import Fraction as Q
from itertools import accumulate
from math import comb
from pathlib import Path
import json,sys,os
from rank2.source_transfer import ROOT,sha

def curve(x):
    t=len(x)
    return [sum(v*comb(t-1-i,k-1) for i,v in enumerate(x))/comb(t,k) for k in range(1,t+1)]

def profile(counts):
    n=sum(counts)
    return [Q(n-v,n) for v in list(accumulate(counts))[:-1]]

def bounds(c,f2):
    c=list(map(Q,c));t=len(c)
    assert t>=2 and all(1>=c[i]>=c[i+1]>=0 for i in range(t-1))
    def two(y):return sum(v*(t-i-1) for i,v in enumerate(y))/comb(t,2)
    flat=[sum(c)/t]*t
    if f2<two(flat) or f2>two(c):return None
    def endpoint(upper):
        last=flat;old=two(last)
        if f2==old:return last
        for i in range(1,t):
            z=c[:i]+[sum(c[i:])/(t-i)]*(t-i) if upper else [sum(c[:-i])/(t-i)]*(t-i)+c[-i:]
            a=two(z)
            assert a>=old
            if a>=f2:
                u=(f2-old)/(a-old)
                x=[y*(1-u)+v*u for y,v in zip(last,z)]
                assert two(x)==f2
                return x
            last=z;old=a
        raise ArithmeticError()
    lower,upper=endpoint(False),endpoint(True)
    return lower,upper

def report(path):
    z=json.loads(path.read_text());t=z['t']
    c=profile(z['class_counts']);n=z['n']
    assert sum(z['class_counts'])==n and t==len(c)
    f1=sum(c)/t
    rows=[]
    for a,model in enumerate(z['models']):
        x=[Q(int(v),int(z['exact_den'])) for v in z['exact_num'][a]]
        assert all(u<=v for u,v in zip(accumulate(sorted(x,reverse=True)),accumulate(c)))
        y=curve(x)
        assert list(map(float,y))==z['utility'][a]
        assert y[0]==f1
        r=dict(a=a,model=model,observed_monotone=(x==sorted(x,reverse=True)))
        b=bounds(c,y[1]);r['feasible']=bool(b)
        if b:
            lo,hi=b;w,v=curve(lo),curve(hi)
            assert w[:2]==v[:2]==y[:2] and all(k<=h for k,h in zip(w,v))
            for s in (lo,hi):
                assert s==sorted(s,reverse=True)
                assert all(z<=j for z,j in zip(accumulate(s),accumulate(c)))
                assert sum(s)==sum(c)
            covers=all(l<=k<=h for l,k,h in zip(w,y,v))
            assert covers or not r['observed_monotone']
            half=[(h-l)/2 for h,l in zip(v,w)]
            r.update(covered=covers,lo=list(map(str,lo)),hi=list(map(str,hi)),end=float(half[-1]),
                radius=list(map(float,half)),worst=float(max(half)),peak=1+half.index(max(half)),
                prompt_max=z['bands']['individual'][0][a],field_max=z['bands']['global_max'][0])
        else:assert not r['observed_monotone']
        rows.append(r)
    return dict(name=z['name'],digest=sha(path),profile=list(map(str,c)),rows=rows)

def main():
    where=ROOT/'rank2/evidence/census'
    rows={p.stem:report(p) for p in sorted(where.glob('*_census.json'))}
    assert len(rows)==16
    res=dict(program=sha(Path(__file__)),job=os.environ['SLURM_JOB_ID'],panels=rows)
    path=Path(os.environ['RANK_PRIVATE'])/'histogram.json'
    path.write_text(json.dumps(res,indent=2)+'\n')
    f=[r for x in rows.values() for r in x['rows'] if r['feasible']]
    from statistics import median
    for k in ['worst','end']:
        print(k,len(f),median(x[k] for x in f),sum(x[k]>x['field_max'] for x in f))

if __name__=='__main__':main()
