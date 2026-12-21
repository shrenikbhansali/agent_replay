"""Post-choice comparisons, note 91."""
import sys,math
import stats_io as io
import numpy as np
import four_round as f
import insertion as ins
import insertion_risk as risk

chosen=ins.Design(f.N,f.W,f.P,f.length,f.reserve,'91')


def jump():
    rows=[]
    for z in [4,5,6,7,8,9,10,11,12,13,14]:
        n=1<<z
        d=ins.Design(n,1,0,lambda u:n//2,lambda l,c:1 if c<n//4 else n//4,'jump')
        # No pilot and t=m. Integrate conditional affine means directly.
        r=L=m=n//2
        b,p=risk.hyper(n,m,r)
        h=np.where(b>=r//2,n//4,1)
        hm=np.where(b>r//2,n//4,1)
        s=L-h
        w=n/(n-h);v=n/(n-hm)
        a=s*(m-b)/L
        var=s*h*(m-b)*b/(L*L*(L-1))
        mean=(b+a)*w-b*(1-a/s)*(w-v)
        Q=p@((mean-m)**2+var*(w+b*(w-v)/s)**2)
        B=p@(var*(L/s)**2)
        assert abs(p@mean-m)<1.e-8
        item=dict(n=n,m=m,t=m,SSE_insertion=Q,SSE_symmetric=B,
              ratio=Q/B,scaled_Q=Q/n**1.5,scaled_B=B/n,prob=p[b==r//2][0])
        if n<=512:
            vals=risk.law(d,m)
            assert abs(vals[2]['Q']-Q)<1.e-8 and abs(vals[1]['Q']-B)<1.e-8
        print(n,item['ratio'])
        rows.append(item)
    io.write('insertion/jump.csv',rows)


def schedule():
    bands=risk.bands(chosen)
    rows=[]
    for L,(first,last) in bands.items():
        r=f.R-L
        z=[f.reserve(L,c) for c in range(first,r+last+1)]
        assert r>0 and min(z)>=2 and max(z)<L and min(np.diff(z))>=0
        rows.append(dict(L=L,first=first,last=last,lower_h=min(z),upper_h=max(z),max_diff=max(np.diff(z)),r=r))
    print(rows)
    io.write('insertion/selected_bands.csv',rows)
    jump()


if __name__=='__main__':
    if sys.argv[1]=='schedule':schedule()
    else:getattr(risk,sys.argv[1])(chosen)
