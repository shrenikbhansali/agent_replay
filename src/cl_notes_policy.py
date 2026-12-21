"""Blind note extraction from model outputs only. No linked record or question input."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from itertools import product

def assign(log_scores):
    r,c=linear_sum_assignment(-log_scores)
    assert np.array_equal(r,np.arange(len(log_scores)))
    return c

def extract(bank,scores):
    # No use of identifiers beyond the row order. Input X is (probes, accounts, pool).
    assert scores.ndim==3 and scores.shape[2]==len(bank)>=scores.shape[1] and np.isfinite(scores).all()
    for views in (1,4):
        base=scores[:views].mean(0)
        center=base-base.mean(0)
        for name,z in [('raw',base),('center',center),('match',base),('c_match',center)]:
            cols=assign(z)if 'match'in name else z.argmax(1)
            yield (name,views),[bank[i]for i in cols]

def recover(bank,exact,score):
    b=len(exact)
    assert len(set(bank))==2*b and len(set(exact)&set(bank))==b
    assert score.shape==(4,b,2*b,2)
    assert np.array_equal(score[0,0,:,1],np.round(score[0,0,:,1]))
    assert (score[0,0,:,1]==score[:,:,:,1]).all()
    probs=score[:,:,:,0].astype(np.float64)
    for candidates in (exact,bank):
        ix=[bank.index(x)for x in candidates]
        output=dict(extract(candidates,probs[:,:,ix]))
        if len(candidates)==b:
            for n in (1,4):
                assert output['match',n]==output['c_match',n] or abs(sum(
                    probs[:n,j,bank.index(output['match',n][j])].mean()
                    -probs[:n,j,bank.index(output['c_match',n][j])].mean()for j in range(b)))<1e-8
        for (k,n),notes in output.items():
            if len(candidates)==b and k=='c_match':continue
            yield f'{len(candidates)}_{k}_{n}',notes

def generative(words):
    assert len(words)%5==0
    for j in range(5):
        yield 'seen' if j==4 else f'free{j}',[v.removeprefix(' ') for v in words[j*len(words)//5:(j+1)*len(words)//5]]

def selftest():
    # A common response bias can swamp every local argmax. Square assignment cancels it.
    rng=np.random.default_rng(715)
    for m in (2,3,6,32):
        z=rng.normal(size=(m,m));x=assign(z)
        off=z+rng.normal(size=(1,m))*20+rng.normal(size=(m,1))*17
        assert np.array_equal(x,assign(off))
        if m<=6:
            from itertools import permutations
            assert abs(z[np.arange(m),x].sum()-max(z[np.arange(m),p].sum()for p in permutations(range(m))))<1e-9
        z=np.zeros((4,m,2*m,2));z[...,1]=5
        z[np.arange(4)[:,None],np.arange(m),x,0]=2
        alt=z.copy();alt[...,0]+=np.arange(2*m)*10
        bank=list(range(2*m));exact=bank[:m]
        for a in (z,alt):
            rows=dict(recover(bank,exact,a))
            assert rows[f'{m}_match_4']==list(x)
            assert rows[f'{2*m}_c_match_4']==list(x)
        assert rows[f'{2*m}_match_4']!=list(x)
    return True
