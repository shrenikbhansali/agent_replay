"""Public smoke test of scoring and the holdout scale using made-up assignments and binary outcomes."""
from credit432 import decide,PRIMARY,REF,np,NS
from grade432 import assess
from tempfile import TemporaryDirectory
from itertools import product
from pathlib import Path
from pending431 import threshold,bound
def mock():
    import grade432
    rng=np.random.default_rng(432)
    n,nt=3605,855
    U=[str(i)for i in range(n)];T=[str(i+n)for i in range(nt)];I=U+T
    Y={u:list(rng.multinomial(1,[.37,.28,.35])[:2])for u in I}
    Y.update(unary=[1],empty=[],extra=[1])
    J={u:(int(rng.integers(-1,2)),int(rng.integers(2)))for u in U}
    L=[(u,i,Y[u][i])for u,(i,h)in J.items()if i>=0]+[('unary',0,1)]
    z=np.array(list(J.values()));j,h=z.T;T0=j<0
    yt=np.array([Y[u][i]if i>=0 else -1 for u,(i,h)in J.items()])
    keys=[REF,PRIMARY,'other','first','typed','B_DM','M_DM','structure','only_D','all','D_D','D_M','chooseCV','chooseTrain']
    keys+=[str(i)for i in range(52-len(keys))]
    V={k:rng.integers(0,2,n+nt)for k in keys}
    V[REF][:]=0;V['other'][:]=1
    for w in ('all','half'):
        E=(yt!=1)if w=='all'else (T0|(h==1))
        P=(yt==1)&~E
        a=j[E]if w=='all'else np.where(yt[E]==1,1-j[E],j[E])
        A={u:i for u,i,y in L if y and(w=='all'or u=='unary'or J[u][1]==0)}
        r=dict(ids=I,deploy=V,cv={k:v[:n][P]for k,v in V.items()})
        b=NS(A=A,U=U+['unary','empty'],T=T+['extra'])
        g=NS(T=T0,P=P,r=r,J=J,L=L,b=b,y=yt,idx=j,votes=a,eligible=E,n=n,s='1',k=4321,w=w)
        p,elec=decide(g,999)
        Q={(g.s,g.k,w,d['arm']):d for d in p}
        with TemporaryDirectory()as d:
            grade432.FINAL=Path(d);rows,elected,F=assess(g,Y,Q,elec)
        assert len(elected)==13 and len(rows)==52 and all(len(v)==len(T)+1 for v in F.values())
        print(w,len(rows),len(elected),len(F),flush=True)
def hold():
    # Fix the training assignment. Every remaining row is validation A/B or pending with weights 1,1,2.
    N=0
    for d in range(1,7):
        for outcomes in product(product((0,1),repeat=2),repeat=d):
            data=np.array(outcomes);gain=data[:,1]-data[:,0]
            errs=np.stack([1-2*data[:,0],2*data[:,1]-1,-gain,-gain],1)
            assert (errs.sum(1)==0).all()and (abs(errs)<=1).all()
            pm=np.ones(1)
            for row in errs:pm=np.convolve(pm,np.bincount(row+1,minlength=3)/4)
            assert pm.sum()==1
            assert all(pm[d+k:].sum()<=float(bound(d,k))for k in range(1,d+2))
            N+=1
    print('holdout errors',N)
if __name__=='__main__':
    hold();mock();print('OK')

