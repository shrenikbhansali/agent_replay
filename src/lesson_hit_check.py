"""Constructive theorem checks and fixed-world bounds for demonstration selection."""
import json
from lesson_hit import *
from solver_binary import collect_outcomes
from solver_report import csvout
from solver_data import OUT
from skill_nouns import DST

def proofs(max_full=14,max_count=26):
    err=0.
    total=integer=0
    for n in range(2,max_count+1):
        grouped.cache_clear()
        for a in range(1,n):
            for b in range(1,n-a+1):
                c=n-a-b
                for k in range(c+1):
                    A=construct(a,b,c,k)
                    integer+=1
                    if n<=max_full:
                        v,bounds=limits(a,b,c,k)
                        err=max(err,abs(v-upper(a,b,c,k)/((n-k)*comb(n,k))))
                        total+=1
    for n in range(2,301):
        assert abs(oracle(1,1,n-2)[-1]-(1-(n*n//4)/(n*(n-1))))<1e-12
    rng=np.random.default_rng(256)
    for _ in range(300):
        a,b,c=rng.integers(1,32,3).tolist()
        construct(a,b,c,int(rng.integers(c+1)))
    assert err<1.e-7,err
    return dict(lps=total,max_n=max_full,arithmetic=integer,integer_n=max_count,large=300,max_lp_error=err)
def applications(models):
    out=[]
    for m in models:
        d=collect_outcomes(m,'init')
        hit=d['hit'];n=hit.shape[1]
        for label,property in [('tool',np.arange(n)>=4),('quick',d['short'])]:
            a=(hit&property).sum(1)
            b=hit.sum(1)-a
            v=np.array([oracle(int(x),int(y),int(n-x-y))for x,y in zip(a,b)])
            z=dict(model=m,property=label,tasks=len(a),low=v[:,0].mean(),baseline=v[:,1].mean(),high=v[:,2].mean(),
                     all_tested=(a>0).mean(),unreachable=(hit.sum(1)==0).mean(),variable=((a>0)&(b>0)&(a+b<n)).mean())
            assert np.all(v[:,0]-v[:,1]<1e-8)and np.all(v[:,1]-v[:,2]<1e-8)
            print(z);out.append(z)
    csvout(OUT/'envelope256.csv',out)
if __name__=='__main__':
    d=proofs()
    print(d,flush=True)
    (DST/'winner_check.json').write_text(json.dumps(d,indent=2)+'\n')
    applications(['olmo1','olmo7','olmo13'])

