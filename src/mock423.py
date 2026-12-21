"""Selector plumbing only. Fully synthetic scores on real public pairs. Never read rejected indices."""
from rule423 import load,pairs,fold,flatten,make,np
from pair423 import fixed,SEEDS
def run(k):
    b=load(k);I=pairs(b);P=[u for u in I if u in b.A];rng=np.random.default_rng(k)
    samples={}
    for f in ('f0','f1','full'):
        A,V=fixed(b,f)
        n=len(V)
        def fresh():
            r=rng.integers(2,110,(n,2))
            return np.stack([-r*rng.exponential(.4,r.shape),r,4*r],axis=-1).tolist()
        samples[f]={'ids':V,'score':{v:{k:fresh()for k in 'DMX'}for v in 'BDM'}}
    score=flatten(samples,I,P)
    item=make(b,*score)
    assert item['deploy']['plurality']==[0]*len(I)
    assert [item['deploy']['memorize'][i]for i,u in enumerate(I)if u not in b.A]==[0]*(len(I)-len(P))
    print('synthetic check',k,len(item['deploy']),len(I),len(P),item['choice'],flush=True)
if __name__=='__main__':
    for k in SEEDS:run(k)

