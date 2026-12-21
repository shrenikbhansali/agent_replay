"""Integer upper for the nonhit mode, with the factorial masses of the first pilot proof."""
from pathlib import Path
import sys,time,csv,math
from pilot_certificate import data,hg,domain,n,N,F
from complement_verify import PATH

G=1<<40
D=1<<36

def up(a,b):
    assert a>=0 and b>0
    return -(-a//b)


def components(R,L,c,Q):
    mass,total,T,j,k=Q
    s=L-2*j
    w=up(R*G,R-2*j)
    increase=up(2*(j-k)*R*G,(R-2*j)*(R-2*k))
    # Sum over the hidden pilot's #hits H, b=c-H.
    pilot=mass*(n-R-c)+total
    mid=(R-L)*mass-total
    assert min(pilot,mid)>=0
    early=G*G*pilot+w*w*mid
    late=mass*(s*w)**2+2*total*s*w*increase+T*increase**2
    # The first component sums weights squared in observed
    # nonhits multiplied by the conditional chance of a withheld
    # nonhit. In the last block two distinct nonhits are required.
    return mass,early*s*(L-1),late,2*j,G*G*mass*L*(L-1)*s


def evidence(m,c,L,values):
    A,early,late,reserve,den=values
    u=L-(m-c)
    if u==0:return 0
    assert 0<u<=L
    l=n-m
    return up((early+late*(u-1))*(reserve*u)*D*N,den*l*(l-1)*m)


def check(a,b):
    bands=[]
    t=time.monotonic()
    for R,L,lo,hi,weights in data():
        stat={c:components(R,L,c,Q) for c,Q in weights.items()}
        bands.append((L,lo,hi,stat))
    print('loaded',len(bands),'bands',round(time.monotonic()-t,1))
    with (PATH/f'independent_{a}.csv').open('x') as f:
        w=csv.writer(f)
        w.writerow(['m','upper','fee','D','omitted','F'])
        for m in range(a,b+1):
            value=used=0
            for L,lo,hi,items in bands:
                possible=domain(n,m,n-L,lo,hi)
                if not possible:continue
                odds=hg(n,m,n-L)
                for c in possible:
                    row=items.get(c)
                    if row is None:continue
                    p=row[0]*odds(c)//F
                    if not p:continue
                    value+=p*evidence(m,c,L,row)
                    used+=p
            assert 0<used<=F
            fee=up((F-used)*D*N*n*n,m*(n-m)*F)
            w.writerow([m,up(value,F)+fee,fee,D,F-used,F])
            if m%1000==0:print('complete',m,round(time.monotonic()-t))
    print('done',a,b,round(time.monotonic()-t))

if __name__=='__main__':check(*map(int,sys.argv[1:3]))
