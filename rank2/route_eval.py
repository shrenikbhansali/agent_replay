"""Decompose routing grade into targeting value and the change in system mix."""
import numpy as np
from rank2.route import predict
from rank2.mt_inference import interval
from rank2.mt_eval import top,choose

def targeting(P,y,w):
    """n x m x t, n x t, n. All policies evaluated with common grade weights."""
    assert P.ndim==3 and y.shape==(P.shape[0],P.shape[2])
    q=np.einsum('n,nmt->mt',w,P)
    mean=w@y
    grade=np.einsum('n,nmt,nt->m',w,P,y)
    signal=np.einsum('n,nmt,nt->m',w,P-q,y-mean)
    mix=q@mean
    assert abs(grade-signal-mix).max()<1.e-10
    return grade,mix,signal,q

def analyze(out,B,y,view,models):
    """Sample and multiplier-weighted component summaries. Retain oracle strata."""
    h=top(B).transpose(0,2,1)
    names=list(out)+['Judge/'+m for m in models]
    M=np.concatenate([np.stack(list(out.values()),axis=1),h],axis=1)
    n,m,t=M.shape
    grade,mix,signal,q=targeting(M,y,view.w)
    idx=np.arange(len(out),m)
    v=idx[int(choose(grade[idx]))]
    ids=[names.index('Fixed'),names.index('Pair'),names.index('Full')]
    anchor=ids[0]
    assert np.allclose(M[:,anchor],M[0,anchor]) and abs(signal[anchor])<1.e-11
    fixed=int(q[anchor].argmax())
    p=np.einsum('nmt,nt->nm',M,y)
    est=view.reduce(p)
    assert np.allclose(est.value,grade)
    # Independent randomization preserving each policy's marginal system shares.
    # The resampled shares and the resampled system means must both change.
    z=view.reduce(y).draw
    g=len(view.ids)
    r=np.zeros((g,m,t))
    np.add.at(r,view.ix,M*view.w[:,None,None])
    r/=view.mass[:,None,None]
    baseline=np.empty(est.draw.shape)
    for i in range(0,len(z),256):
        sl=slice(i,i+256)
        share=view.bootstrap[sl]@r.reshape(g,-1)
        baseline[sl]=np.einsum('bmt,bt->bm',share.reshape(-1,m,t),z[sl])
    assert abs(baseline[:,anchor]-est.draw[:,anchor]).max()<1.e-9
    assert abs(baseline[:,names.index('Uniform')]-est.draw[:,names.index('Uniform')]).max()<1.e-9
    cost=grade[anchor]-mix
    assert abs(signal-cost-(grade-grade[anchor])).max()<1.e-9
    # Human win and loss under uniform priority among exact maximizing systems.
    better=y>y[:,fixed,None]
    worse=y<y[:,fixed,None]
    changed=1-q[:,fixed]
    improved=np.einsum('n,nmt,nt->m',view.w,M,better)
    harmed=np.einsum('n,nmt,nt->m',view.w,M,worse)
    assert np.max(improved+harmed-changed)<1.e-9
    value=np.column_stack([grade,grade-grade[anchor],mix,signal,cost,changed,improved,harmed,
        q.max(1),np.sum(q*q,1)])
    labels=['grade','overFixed','mix','targeting','mix_cost','change','up','down','max_share','concentration']
    judges=est.draw[:,idx]
    # For an asymptotic one-sided lower confidence bound on Fixed minus the best
    # population assignment, each resampled min is <= the corresponding fixed
    # assignment. This percentile is deliberately conservative at ties.
    draws=np.stack([est.draw,est.draw-est.draw[:,anchor,None],baseline,
                    est.draw-baseline,est.draw[:,anchor,None]-baseline],axis=-1)
    fixedpoint=grade[anchor]
    shortfall=fixedpoint-grade[v]
    record=dict(names=names,systems=t,raw_best=names[v],anchor=fixed,
        empirical_gap=float(shortfall),gap_lower=float(np.quantile(est.draw[:,anchor]-judges.max(1),.05)),
        ratings=labels,mean=value.tolist(),ci=interval(draws),system_grade=(view.w@y).tolist(),
        mix_probabilities=q.tolist(),oracle=float(view.w@y.max(1)))
    # Prespecify only the deployed actions in subsequent analyses. Treat the choice
    # of the maximizing empirical judge as a descriptive ceiling.
    at=list(range(len(out)))+[v]
    result=dict(values=value[at],draws=draws[:,at],gap=est.draw[:,anchor]-judges.max(1),
        oracle=view.reduce(y.max(1)),names=list(out)+['SampleBestJudge'])
    return record,result

def groups(items):
    """Combine heterogeneous portfolios on the policy names they share."""
    keys=[k for k in items[0]['names'] if all(k in u['names'] for u in items)]
    values=np.zeros((len(keys),10))
    draws=np.zeros((len(items[0]['gap']),len(keys),5))
    for a in items:
        k=[a['names'].index(u) for u in keys]
        values+=a['values'][k]/len(items)
        draws+=a['draws'][:,k]/len(items)
    gap=np.mean([z['gap'] for z in items],axis=0)
    sample=-np.array([z['values'][-1,1] for z in items])
    delete=(sample.sum()-sample)/(len(sample)-1) if len(items)>1 else sample
    result=dict(n=len(items),wins=int((sample>1.e-10).sum()),losses=int((sample< -1.e-10).sum()),
              gap=float(sample.mean()),delete=[float(delete.min()),float(delete.max())],
              gap_lower=float(np.quantile(gap,.05)),gap_median=float(np.median(gap)),
              human_oracle=float(np.mean([z['oracle'].value for z in items])),policies={})
    for i,k in enumerate(keys):
        d=draws[:,i]
        result['policies'][k]=dict(means=values[i].tolist(),overPair=float(values[i,0]-values[keys.index('Pair'),0]))
        if k!='SampleBestJudge':
            result['policies'][k].update(ci=interval(d),pair_ci=interval(d[:,0]-draws[:,keys.index('Pair'),0]),
                lower_best=float(np.quantile(gap+d[:,1],.05)))
    return result
