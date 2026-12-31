import itertools, unittest
import numpy as np
from rank2 import utility as u, replay as qr
from rank2.exact_grade import evaluate,partition
from rank2.panel import build

def synthetic(t,j,n=8):
    rng=np.random.default_rng(9193+t+j)
    txt=[[str(m) for m in row] for row in rng.integers(2*t,size=(n,t))]
    y=rng.integers(2,size=(n,t))
    for i,row in enumerate(txt):
        for h,m in enumerate(row):y[i,h]=y[i,row.index(m)]
    s=rng.integers(4,size=(n,t,j))
    return build(y,s,txt,list(map(str,range(j))),['a']*n)

class Replay(unittest.TestCase):
    def test_fixed_costs(self):
        # Compare all query costs to an implementation with only online access.
        for t,j,k in [(4,17,4),(10,4,4),(32,6,8),(64,4,8),(16,3,16)]:
            panel=synthetic(t,j)
            n=len(panel.y);q=11
            perms=np.argsort(np.random.default_rng(713).random((n,q,t)),axis=2)
            b=qr.bank(panel,k,500,q,perms)
            s=panel.cached().s
            for i,h in itertools.product(range(n),range(q)):
                seq=perms[i,h]
                def check(method,c,value=None):
                    a=qr.MEASURES.index(method)
                    assert (b.costs[i,h,a]==c).all(),(method,c,b.costs[i,h,a])
                    if value is not None and np.max(c)>0:
                        np.testing.assert_allclose(b.values[i,h,a],value,atol=1.e-12)
                for m,op,kk in [(k,'direct',k),(min(2*k,t),'longer',k),(t,'all',k),(min(k,4),'small',min(k,4))]:
                    slots=seq[:m]
                    y=panel.y[i,slots]
                    count=len(set(panel.same[i,slots])) if 0<sum(y)<m else 0
                    check(op,count,u.utility(y[None],s[i,slots][None],kk)[0])
                slots=seq[:k]
                distinct=list(dict.fromkeys(panel.same[i,slots]))
                yy=panel.y[i,distinct].tolist()
                for tag,pieces in [('early',64),('blocks',3)]:
                    blocks=[partition(yy.count(g),pieces) for g in range(2)]
                    calls=[]
                    for a in range(j):
                        v=s[i,distinct,a]
                        ans=evaluate(yy,lambda ids:v[list(ids)],blocks=blocks)
                        calls.append(ans.calls)
                    check(tag,calls,b.values[i,h,qr.MEASURES.index('direct')])
                pos,neg=[seq[panel.y[i,seq]==g] for g in (1,0)]
                m=min(len(pos),len(neg),5)
                if m==0:
                    for method in qr.MEASURES:check(method,0)
                    continue
                def pair(a,b):
                    g=np.sign(s[i,a]-s[i,b])
                    return .5+.5*g
                check('pair',2,pair(pos[0],neg[0]))
                cost=len(set(panel.same[i,np.r_[pos[:m],neg[:m]]]))
                check('match',cost,pair(pos[:m],neg[:m]).mean(0))
                check('cross',cost,pair(pos[:m,None],neg[None,:m]).mean((0,1)))
                check('few',len(set(panel.same[i,np.r_[pos[:1],neg[:2]]])),pair(pos[0],neg[:2]).mean(0))

    def test_whole_runs(self):
        for t,j,k in [(4,17,4),(32,6,8),(64,4,8)]:
            panel=synthetic(t,j,90)
            b=qr.bank(panel,k,99,16)
            for budget in [48,192,384]:
                a=b.runs(budget,100,50)
                assert (a==b.runs(budget,100,50)).all()
                assert np.all(a[...,1]<=budget*j)
                # Competition between the same within-slate estimates.
                assert np.all(a[:,:,qr.METHODS.index('early'),2]>=a[:,:,qr.METHODS.index('blocks'),2])
                assert np.all(a[:,:,qr.METHODS.index('blocks'),2]>=a[:,:,qr.METHODS.index('direct'),2])
                assert (a[:,:,0,2]==min(int((b.costs[:,0,0,0]>0).sum()),budget//2)).all()
                if t==4:
                    for m in ['match','cross','mixpair']:
                        # Only one positive is guaranteed in RB2, unlike these arrays.
                        if m=='mixpair':assert (a[:,:,0]==a[:,:,qr.METHODS.index(m)]).all()
            full=b.runs(8192,1000,100)[0]
            a=full[:,qr.METHODS.index('direct'),0]
            for m in ['early','blocks']:
                assert (a==full[:,qr.METHODS.index(m),0]).all()
    def test_strongest(self):
        # A scoring function that always wins, its exact inverse, and a zero vector.
        n=120
        y=np.tile([0,1,1,0,0,0,0,0],(n,1))
        panel=build(y,np.stack([y,-y,0*y],2),[list('abcdefgh')]*n,['a','b','c'],['a']*n)
        b=qr.bank(panel,8,122,32)
        out=b.runs(192,1,100)
        assert (out[...,0]==0).all() and (out[...,1]==576).all()
        assert (out[...,qr.METHODS.index('direct'),2]==24).all()
