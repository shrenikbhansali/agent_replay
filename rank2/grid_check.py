"""Standalone proof check. No imports from design code, optimization libraries or benchmark data."""
from fractions import Fraction as Q
import sys, gzip, json, os, hashlib
from functools import lru_cache
from math import comb
from pathlib import Path

def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))

def volume(t,intervals):
    # DP over strictly increasing lists in the coordinate intervals.
    x=[1]+[0]*t
    for l,h in intervals:
        c=0;new=[]
        for i in range(t+1):
            new.append(c if l<=i<=h else 0)
            c+=x[i]
        x=new
    return sum(x)

def check(path):
    f=Path(path)
    z=json.loads(gzip.decompress(f.read_bytes()))
    t,m=z['t'],z['m']
    a=tuple(z['nodes'])
    assert 1<=m<t-1 and len(a)==m and tuple(sorted(set(a)))==a and all(2<=k<=t for k in a)
    assert Q(z['noise'])==Q(1,20000)
    eps=Q(z['noise'])
    W={k:[Q(comb(t-i,k-1),comb(t,k)) for i in range(1,t+1)] for k in range(1,t+1)}
    # Independent upper calculation with best rank first.
    errors={}
    for k in range(2,t+1):
        b={int(s):Q(w) for s,w in z['coef'][str(k)].items()}
        assert set(b)<={1,*a}
        err=sum(abs(W[k][i]-sum(w*W[s][i] for s,w in b.items())) for i in range(t))/2
        errors[k]=err+eps*sum(abs(w) for s,w in b.items() if s>1)
    value=max(errors.values())
    assert value==Q(z['radius'])
    @lru_cache(maxsize=None)
    def witness(s,pivots,sign):
        # Pivoted Gauss-Jordan solve, later re-check every moment and box coordinate directly.
        free=[i for i in range(t) if i not in pivots]
        assert len(pivots)==len(s) and len(pivots)+len(free)==t
        x=[(-1,1)[(sign>>(t-i-1))%2] for i in range(t)]
        M=[[W[r][i] for i in pivots]+[-sum(W[r][i]*x[i] for i in free)] for r in s]
        for j in range(len(s)):
            i=next(i for i in range(j,len(s)) if M[i][j])
            M[i],M[j]=M[j],M[i]
            M[j]=[v/M[j][j] for v in M[j]]
            for h in range(len(s)):
                if h!=j and M[h][j]:M[h]=[v-M[h][j]*c for v,c in zip(M[h],M[j])]
        for j,i in enumerate(pivots):x[i]=M[j][-1]
        d=max(map(abs,x))*2
        u=tuple(Q(v)/d for v in x)
        assert all(dot(W[k],u)==0 for k in s) and max(map(abs,u))==Q(1,2)
        return u
    visited=0;match=[];count=0;worst=Q(1)
    def walk(branch,space):
        nonlocal visited,count,worst
        n=volume(t,space)
        assert n>=1
        if len(branch)==4:
            j,c,l,r=branch
            assert 0<=j<m and space[j][0]<=c<space[j][1]
            left=space.copy();right=space.copy()
            left[j]=(space[j][0],c);right[j]=(c+1,space[j][1])
            for i in reversed(range(j)):left[i]=(left[i][0],min(left[i][1],left[i+1][1]-1))
            for i in range(j+1,m):right[i]=(max(right[i][0],right[i-1][0]+1),right[i][1])
            assert n==volume(t,left)+volume(t,right)
            walk(l,left);walk(r,right)
            return
        visited+=1;count+=n
        loc,k,B,sign,h=branch
        assert 0<=loc<=m and 2<=k<=t
        assert all(right<k if i<loc else left>k for i,(left,right) in enumerate(space))
        closest=(1,)+tuple(right if i<loc else left for i,(left,right) in enumerate(space))
        assert len(set(closest))==m+1
        allowed=set(x for l,r in space for x in range(l,r+1))
        if h is None:v=[eps]*int(t//2)+[Q(0)]*(t%2)+[-eps]*(t//2)
        else:
            scale,raw=h
            assert scale>0 and len(raw)==t
            v=[Q(x,scale) for x in reversed(raw)]
            # Scale with an exact fraction rather than upward rounding the new denominator.
            factor=max(1,2*max(map(abs,v)),max(abs(dot(W[s],v))/eps for s in allowed))
            v=[y/factor for y in v]
        assert not sum(v) and max(map(abs,v))<=Q(1,2)
        assert all(abs(dot(W[s],v))<=eps for s in allowed)
        lo=abs(dot(W[k],v))
        if B:
            u=witness(closest,tuple(t-1-i for i in B),sign)
            lo+=(1-2*max(map(abs,v)))*abs(dot(W[k],u))
        assert lo>=value
        if lo==value:match.append(space)
        else:worst=min(worst,lo)
    walk(z['tree'],[(i+2,t-m+1+i) for i in range(m)])
    assert count==comb(t-1,m) and match==[[(k,k) for k in a]]
    return dict(t=t,m=m,nodes=a,leaves=visited,tables=count,radius=str(value),error_pp=100*float(value),
      other_lower_pp=100*float(worst),k=[k for k,v in errors.items() if v==value],unique=True,
      source=hashlib.sha256(f.read_bytes()).hexdigest())
if __name__=='__main__':
    data=[]
    for path in sys.argv[1:]:
        data.append(check(path))
        print(data[-1],flush=True)
    out=dict(job=os.environ['SLURM_JOB_ID'],records=data,checker=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (Path(os.environ['RANK_PRIVATE'])/'grid_check.json').write_text(json.dumps(out,indent=2)+'\n')
