"""Study 448 CPU replay. Verify the archived training retrieval against exact cosine maxima.
No grader access. Only the tie order comes from the frozen, hashed training inputs.
"""
import board448 as b, refresh as r, replay448 as replay
from collections import Counter
import numpy as np, sys
def audit(s,k):
    obj=b.load(s,k)
    saved={}
    for arm in b.ARMS:
        p=replay.doc(b.opts(s,arm,k))
        file=p.parent/'examples.json'
        assert b.sha(file)==b.read(p)['bank']
        saved[arm]=b.sha(file)
        data=b.read(file)
    assert len(set(saved.values()))==1 and data['A']==obj.A
    m=data['m']
    assert set(m)==set(obj.ids)
    current,_=b.retrieve(obj.v,obj.A,obj.ids)
    diff=[u for u in obj.ids if current[u]!=m[u]]
    w=obj.v['work']
    words={u:r.text(w[u]['q']) for u in obj.ids}
    freq=Counter(t for u in obj.A for t in words[u])
    idx={a:j for j,a in enumerate(sorted(t for t in freq if freq[t]>=6))}
    X=np.zeros((len(obj.ids),len(idx)),dtype=float)
    row={u:i for i,u in enumerate(obj.ids)}
    for u in obj.ids:
        for t in words[u]:
            if t in idx:X[row[u],idx[t]]=10+3*t.count(' ')
    Y=X[[row[u] for u in obj.A]]
    # Max(1,norm) in refresh.py before rescaling by ten. Query norm cancels.
    norm=np.maximum(100,(Y*Y).sum(1)).astype(np.int64)
    assert int(max(norm.max(),(X*X).sum(1).max()))**3 < 2**53
    cross=(X@Y.T).astype(np.int64)**2
    ix={u:i for i,u in enumerate(obj.A)}
    db={u:w[u]['db'] for u in obj.ids}
    names={u:r.normalize(w[u]['q']) for u in obj.ids}
    ids=np.array([db[u] for u in obj.A],object)
    qs=np.array([names[u] for u in obj.A],object)
    ties=0
    for i,u in enumerate(obj.ids):
        valid=(ids!=db[u])&(qs!=names[u])
        assert len(m[u])==3
        for cand in m[u]:
            a=ix[cand]
            assert valid[a]
            gap=cross[i,a]*norm-cross[i]*norm[a]
            assert (gap[valid]>=0).all(), (u,cand)
            ties+=int(((gap==0)&valid).sum()>1)
            valid &= ids!=db[cand]
    proof=dict(banks=saved,seed=k,solver=s,rows=len(m),ties=ties,changed=diff,script=b.sha(b.ROOT/'src'/'ties457.py'))
    side=b.OUT/f'replay_ties_{s}_{k}.json'
    if side.exists():assert b.read(side)==proof
    else:b.write(side,proof)
    print('certified',s,k,len(m),ties,len(diff),b.sha(side),flush=True)
    def certified(v,source,targets):
        assert source==obj.A and targets==obj.ids and v['work']==w
        return m,None
    return certified
if __name__=='__main__':
    s,k=sys.argv[1:3]
    # Use the exact, certified bank in the original prompt builder and all replay checks.
    b.retrieve=audit(s,int(k))
    for a in b.ARMS:replay.run(s,a,k)

