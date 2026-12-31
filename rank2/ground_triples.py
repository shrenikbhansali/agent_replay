"""Enumerate every twofold triple system on six labels. No archives required."""
from itertools import combinations,product
import numpy as np
from rank2.mt_eval import choose
from rank2.expansion import token

N=6
TRIPLES=np.array(list(combinations(range(N),3)))
PAIRS=np.array(list(combinations(range(N),2)))

def enumerate_layouts():
    U=np.zeros((20,N),int)
    U[np.arange(20)[:,None],TRIPLES]=1
    I=U[:,PAIRS].prod(-1)
    # Relative to any block, the other nine have 12 summed intersections
    # and share three pairs. Thus 3 have size two, 6 size one and none zero.
    # Every complementary pair contributes exactly one of its two members.
    assert np.all(U+U[::-1]==1)
    choices=np.array(list(product([False,True],repeat=10)))
    cand=np.where(choices,np.arange(20)[::-1][:10],np.arange(10))
    D=np.sort(cand[(I[cand].sum(1)==2).all(1)],axis=1)
    D=np.array(sorted(map(tuple,D)))
    assert D.shape==(12,10) and (U[D].sum(1)==5).all()
    assert len(set(map(tuple,D)))==12 and np.all(np.bincount(D.ravel())==6)
    return D

DESIGNS=enumerate_layouts()
def actions(s,seq,tags):
    """Highest raw score among the historical-order triple. Return system IDs."""
    g=seq[TRIPLES]
    return np.stack([g[np.arange(len(g)),s[j][:,g].argmax(2)] for j in tags],axis=2)

def payoff(y,choice):
    a=y[np.arange(len(y))[:,None,None],choice]
    v=a[:,DESIGNS,:].mean(2)
    assert np.allclose(v.mean(1),a.mean(1))
    return v

def fit(w,y,acts,future,p,tags,groups):
    assert tags==sorted(tags) and p in tags
    mu=np.einsum('i,idj->dj',w,payoff(y,acts))
    _,ix,size=np.unique(groups,return_inverse=True,return_counts=True)
    units=np.lcm.reduce(size)//size[ix]
    assert np.isin(y,[0,1]).all() and np.allclose(w,units/units.sum(),atol=1.e-13,rtol=0)
    marks=y[np.arange(len(y))[:,None,None],acts].astype(np.int64)
    counts=np.einsum('i,idj->dj',units,marks[:,DESIGNS].sum(2))
    assert np.allclose(counts/(10*units.sum()),mu,atol=1.e-13,rtol=0)
    j=tags.index(p)
    low=lambda v:int(choose(-v))
    high=lambda v:int(choose(v))
    select=choose(mu)
    def criterion(pair):
        a,b=pair
        u=counts[a,select[a]]-counts[a,select[b]]
        v=counts[b,select[b]]-counts[b,select[a]]
        return (min(u,v),u+v)
    best=max(combinations(range(len(mu)),2),key=criterion)
    return dict(history=(100*mu).tolist(),choice=select.tolist(),
                uniform=high(mu.mean(0)),scheduled=list(best),
                high=high(mu[:,j]),low=low(mu[:,j]),policy=j,tags=tags,
                scores=token(acts),actions=token(future),incidence=token(DESIGNS))

def readout(b,acts,rec):
    assert token(acts)==rec['actions'] and token(DESIGNS)==rec['incidence']
    v=payoff(b.y,acts);n,d,j=v.shape
    mu=np.einsum('i,idj->dj',100*b.w,v)
    p=rec['policy'];sel=np.asarray(rec['choice'])
    h,l=rec['high'],rec['low']
    def compare(a,c):
        ma,mb=v[:,a,sel[a]],v[:,c,sel[c]]
        wrong_a=v[:,a,sel[c]];wrong_b=v[:,c,sel[a]]
        z={'matched':(ma+mb)/2,'crossed':(wrong_a+wrong_b)/2,'a':ma-wrong_a,'b':mb-wrong_b}
        z['gain']=z['matched']-z['crossed']
        assert np.allclose(z['gain'],(z['a']+z['b'])/2)
        for t,name in enumerate(rec['tags']):z['against_'+name]=z['matched']-(v[:,a,t]+v[:,c,t])/2
        assert min(b.w@z['against_'+name] for name in rec['tags'])<=.5*b.w@z['gain']+1.e-10
        return z
    matched=v[:,np.arange(d),sel].mean(1)
    crossed=v[:,:,sel].mean((1,2))
    uniform=v[:,:,rec['uniform']].mean(1)
    z=dict(high=v[:,h,p],low=v[:,l,p],gap=v[:,h,p]-v[:,l,p],
           all_matched=matched,all_crossed=crossed,all_gain=matched-crossed,
           all_uniform=uniform,all_vs_uniform=matched-uniform)
    for prefix,(a,c) in [('extreme',(h,l)),('target',rec['scheduled'])]:
        z.update({prefix+'/'+k:x for k,x in compare(a,c).items()})
    for t,name in enumerate(rec['tags']):z['all_vs_'+name]=matched-v[:,:,t].mean(1)
    detail=dict(assessment=mu.tolist(),sd=mu.std(axis=0).tolist(),
       span=np.ptp(mu,axis=0).tolist(),optima=choose(mu).tolist(),
       mean_abs=float(np.abs(mu[:,None,p]-mu[None,:,p]).mean()),
       hindsight_transfer=float(mu.max(1).mean()-mu.mean(0).max()),
       transfer=float(100*b.w@matched-mu.mean(0).max()))
    return z,detail
if __name__=='__main__':
    assert sum(1 for r in DESIGNS if 0 in r)==6
    print('PASS',len(DESIGNS),token(DESIGNS))
