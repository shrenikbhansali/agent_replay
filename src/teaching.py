"""Minimal simultaneous query masks for exact inference and a verified margin signal."""
from dataclasses import dataclass
import itertools,numpy as np
from graph_engine import Menu
def marks(menu,u,base=None):
    """Smallest incident exchange gap at each action. A loop or coloop has infinite threshold."""
    base=menu.first(u)if base is None else base
    assert base is not None and menu.valid(base)
    gap={a:float('inf')for a in menu.entries}
    for i,j in menu.exchanges(base):
        d=float(u[i]-u[j])
        gap[i]=min(gap[i],d);gap[j]=min(gap[j],d)
    return gap
def select(menu,u,bound,margin=0.,base=None,cushion=0.):
    assert bound>0 and margin>=0 and cushion>=0
    gaps=marks(menu,u,base)
    return tuple(k for k in menu.entries if gaps[k]<2*bound+margin+cushion)
def violations(menu,choice,score,margin):
    return {(i,j):max(0.,margin-float(score[i]-score[j]))for i,j in menu.exchanges(choice)}
@dataclass
class Result:
    decision:tuple
    error:dict
    asks:tuple
    def value(self):return .5*sum(v*v for v in self.error.values())
    def gradient(self):
        d={}
        for (i,j),v in self.error.items():
            if v==0.:continue
            d[i]=d.get(i,0.)-v;d[j]=d.get(j,0.)+v
        return d
def solve(menu,u,bound,margin,oracle,cushion=0.):
    need=select(menu,u,bound,margin,cushion=cushion)
    residual=oracle(need)
    assert set(residual)==set(need)and all(abs(x)<bound for x in residual.values())
    seen={k:float(u[k])+residual.get(k,0.)for k in menu.entries}
    t=menu.first(seen)
    loss=violations(menu,t,seen,margin)
    return Result(t,loss,need)
def certify(menu,u,t,B,r):
    direct={k:u[k]+t[k]for k in menu.entries}
    calls=[]
    def oracle(need):
        calls.append(need)
        return {k:t[k]for k in need}
    out=solve(menu,u,B,r,oracle)
    T=menu.first(direct)
    pure=Result(T,violations(menu,T,direct,r),tuple(menu.entries))
    assert calls==[out.asks]and T==out.decision and out.error==pure.error
    assert out.gradient()==pure.gradient()and abs(out.value()-pure.value())<1.e-11
    assert set(out.gradient())<=set(out.asks)and set(select(menu,u,B))<=set(out.asks)
    return out
def proof(menu,u,B,r):
    D=menu.first(u)
    minimal=set(select(menu,u,B,r))
    # Independently check necessity by constructing completions agreeing outside one element.
    needed=set()
    for i,j in menu.exchanges(D):
        d=u[i]-u[j]
        assert d>=0.
        if d>=2*B+r:continue
        if r==0:
            b=(B+d/2)/2
            high={k:b if k in D or k==j else -b for k in menu.entries}
            low={k:b if k in D and k!=i else -b for k in menu.entries}
            h=high.copy();h[i]=-b
            for s,k in [(high,i),(low,j)]:
                assert {e for e in h if h[e]!=s[e]}=={k}
                assert certify(menu,u,s,B,r).decision==D and certify(menu,u,h,B,r).decision!=D
                needed.add(k)
        else:
            near,far=max(0.,d-2*B),min(r,d+2*B)
            h=(near+far)/2
            assert near<h<far
            b=(abs(h-d)/2+B)/2
            v={k:b if k in D else -b for k in menu.entries}
            v[i]=(h-d)/2;v[j]=-v[i]
            base=certify(menu,u,v,B,r)
            assert base.decision==D and base.value()>0
            for k in (i,j):
                delta=min(b-abs(v[k]),h,r-h)*.25
                t=v.copy();t[k]+=delta
                p=certify(menu,u,t,B,r)
                assert p.decision==D and p.value()!=base.value()
                needed.add(k)
    assert needed==minimal
    return len(needed)
def test():
    rng=np.random.default_rng(290)
    trials=witness=bases=choices=0
    for l in range(2,6):
        for j in range(25):
            options=tuple(e for e in itertools.permutations(range(l),2)if rng.random()<.5)
            selected=[Menu(tuple((i,i)for i in range(l+2)),int(rng.integers(1,l+2))),
                      Menu(options,l-1,True)]
            for menu in selected:
                u={k:rng.integers(-3,4)/2 for k in menu.entries}
                if menu.first(u)is None:continue
                B=float(rng.choice([.25,.5,1.]))
                possible=[s for s in itertools.combinations(menu.entries,menu.rank)if menu.valid(s)]
                assert len(possible)>0
                bases+=len(possible)
                for r in [0.,.125,.5,1.5]:
                    q=set(select(menu,u,B,r))
                    witness+=proof(menu,u,B,r)
                    for S in possible:
                        assert q<=set(select(menu,u,B,r,S))
                        choices+=1
                    for _ in range(6):
                        t={k:rng.integers(-7,8)*B/8 for k in menu.entries}
                        certify(menu,u,t,B,r);trials+=1
    for n in (1,2,6,12,31):
        menu=Menu(tuple(range(n*2)),n)
        B=.5
        u={i:float(i<n)for i in menu.entries}
        assert len(select(menu,u,B))==0 and len(select(menu,u,B,.01))==2*n
    print('verified',trials,'decisions and gradients,',witness,'pivotal coordinates,',bases,'bases,',choices,'reference costs',flush=True)
if __name__=='__main__':test()
