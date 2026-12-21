"""Conditional query masks with heterogeneous action ranges, menu choice followed by wiring."""
from dataclasses import dataclass
from collections import Counter
import itertools,numpy as np
from teaching import marks,select,violations
from graph_engine import Menu,planner,route_path
from plan_cert import paths,equal,Plans,names
EPS=1.e-8

def signed(menu,v):
    D=menu.first(v);g=marks(menu,v,D)
    return {e:gap if e in D else -gap for e,gap in g.items()}
def mark_menu(menu,u,b):
    """Smallest possible advantage of the better membership status, negative if both can win."""
    L={e:u[e]-b[e]for e in menu.entries}
    H={e:u[e]+b[e]for e in menu.entries}
    bad=signed(menu,L);good=signed(menu,H)
    return {e:max(-bad[e],good[e])-2*b[e]for e in menu.entries}
def filter_keys(g,r=0.,tol=EPS):return tuple(e for e,d in g.items()if d<r+tol)
def menu_sets(menu,u,b,r=.5,tol=EPS):
    if menu.first(u)is None:return (),(),(),()
    g=mark_menu(menu,u,b)
    return filter_keys(g,0.,tol),filter_keys(g,r,tol),tuple(e for e in g if np.isfinite(g[e])),menu.entries

@dataclass
class Stage:
    law:str
    menu:Menu
    queries:tuple
    lessons:tuple
    logistic:tuple
    dense:tuple
    f:object=None
    many:bool=False
    def choose(self,s):
        if self.law=='none':return None
        if self.law=='path':return self.f.rank(s)[0]
        if self.law=='list':return tuple(self.menu.top(s,self.f))
        if self.law=='long':
            b,n=self.f
            return route_path(b,n,s)
        return self.menu.first(s)
    def audit(self,u,b,t,r=.5):
        assert set(self.queries)<=set(self.lessons)<=set(self.logistic)<=set(self.dense)
        assert all(np.isfinite(t[e])and abs(t[e])<b[e] for e in self.dense)
        if self.law=='none':return None
        def mask(keep):
            v=u.copy()
            if keep:
                ix=tuple(zip(*keep));v[ix]+=t[ix]
            return v
        direct=u+t
        a=mask(self.queries)
        c=mask(self.lessons)
        y=self.choose(direct)
        assert y==self.choose(a)==self.choose(c),(y,self.choose(a),self.choose(c),self.law)
        if self.law=='path':
            assert equal(self.f.objective(direct,1,r),self.f.objective(c,1,r))
        elif self.law in ('node','tree'):
            assert violations(self.menu,y,direct,r)==violations(self.menu,y,c,r)
        return y
    def counts(self):
        return tuple(map(len,(self.queries,self.lessons,self.logistic,self.dense)))

def node_step(b,u,w,r=.5):
    M=planner(b,'node')
    return Stage('node',M,*menu_sets(M,u,w,r))

def wire_step(b,zz,u,w,r=.5,law='path'):
    chosen=tuple(i for i,j in zz)
    M=planner(b,'typed_tree',chosen)
    if M.first(u)is None:return Stage('none',M,(),(),(),())
    if law=='path':
        if len(chosen)>7:
            if route_path(b,chosen,np.zeros_like(u))is not None:
                return Stage('long',M,*([M.entries]*4),f=(b,chosen),many=True)
        else:
            f=paths(chosen,M.entries)
            if f is not None:
                one=f.query(u,w,0.,cushion=EPS)
                two=f.query(u,w,r,cushion=EPS)
                smooth=tuple(e for e,v in zip(M.entries,np.any(f.X!=f.X[0],axis=0))if v)
                return Stage('path',M,one,two,smooth,M.entries,f)
    return Stage('tree',M,*menu_sets(M,u,w,r))
def profile(b,u,w,t,r=.5,audit=True,law='path'):
    """t already includes amplitude, w is the vector of bounds."""
    first=node_step(b,u,w,r)
    zz=first.audit(u,w,t,r)if audit else first.choose(u+t)
    second=wire_step(b,zz,u,w,r,law)
    links=second.audit(u,w,t,r)if audit else second.choose(u+t)
    left,right=first.counts(),second.counts()
    if audit:
        chosen=tuple(i for i,j in zz)
        path=route_path(b,chosen,u+t)if law=='path'else None
        assert links==(path if path is not None else second.menu.first(u+t))
    x=dict(zip(('act','teach','smooth','full'),map(sum,zip(left,right))))
    assert 0<=x['act']<=x['teach']<=x['smooth']<=x['full']
    x.update(node_a=left[0],node_l=left[1],node_s=left[2],node_n=left[3],edge_a=right[0],edge_l=right[1],
          edge_s=right[2],edge_n=right[3],act_free=int(not x['act']),teach_free=int(not x['teach']),
          charge_extra=int(x['teach']>x['act']),many=int(second.many),path=int(second.law in ('long','path')),
          infeasible=int(second.law=='none'))
    return zz,links,x

def audit():
    rng=np.random.default_rng(294)
    count=single=sparse=tot=0
    for n in range(2,6):
        for _ in range(65):
            for menu in (Menu(tuple(range(n+2)),n),Menu(tuple(e for e in itertools.permutations(range(n),2)if rng.random()<.55),n-1,True)):
                u={e:rng.integers(-7,8)/4 for e in menu.entries}
                b={e:rng.integers(1,6)/4 for e in menu.entries}
                if menu.first(u)is None:continue
                f=Plans(menu.entries,(s for s in itertools.combinations(menu.entries,menu.rank)if menu.valid(s)))
                g=mark_menu(menu,u,b)
                for r in [0.,.25,.5,1.]:
                    q=f.query(u,b,r)
                    assert q==filter_keys(g,r,tol=0.),(menu,u,b,g,r,q)
                    a,c,l,k=menu_sets(menu,u,b,r,tol=0.)
                    assert c==q and set(a)<=set(c)<=set(l)<=set(k)
                    assert len(l)==int((f.X!=f.X[:1]).any(axis=0).sum())
                    diff=marks(menu,u)
                    assert select(menu,u,.5,r)==menu_sets(menu,u,{e:.5 for e in menu.entries},r,tol=0.)[1]
                    count+=1
                    D=menu.first(u)
                    high=set(e for i,j in menu.exchanges(D) if u[i]-u[j]<b[i]+b[j]+r for e in (i,j))
                    assert set(q)<=high
                    single+=int(set(q)!=high)
                    sparse+=len(q);tot+=len(high)
    print('heterogeneous matches',count,'strict improvements vs single-basis bound',single,'exact',sparse,'upper',tot)
if __name__=='__main__':audit()

