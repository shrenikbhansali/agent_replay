"""Exact policy integration at fixed ranker and first-request hit. No payoff information."""
import numpy as np
from functools import lru_cache
from lesson_flow import topology,flat,margins
from lesson_twin import terminal
from lesson_pair_limit import lift
from api_plan import organize
N=8
ARMS=('together','apart','uniform','first','next','split','full')
@lru_cache(None)
def controllers():
    a,b=[lift(N,True,s)for s in (True,False)]
    assert np.allclose(margins(a),margins(b))
    return [a,b,flat(N)]
@lru_cache(None)
def logs(h):
    m=topology(N)[2]
    out=[]
    for f in controllers():
        s,a,k,v=terminal(f,1<<h)
        assert np.all(a==h)
        bits=m[s|(1<<h)]
        assert np.allclose(np.bincount(k,v,minlength=N+1)[1:],1/N)
        out.append((bits,v))
    assert all(np.allclose((v*(u.sum(1)==k))@u,(w*(z.sum(1)==k))@z)
               for k in range(1,N+1)for (u,v),(z,w)in [out[:2]])
    return out
def point(order,hit):
    selected=set(order[:order.index(hit)+1])
    return np.array([i in selected for i in range(N)])
def policies(order,hit):
    first,second=order
    perm=organize(order);inverse=np.argsort(perm)
    idx=perm.index(hit)
    for name,(bits,mass)in zip(ARMS,logs(idx)):
        yield name,bits[:,inverse],mass
    for name,front in [('first',[]),('next',second[:2]),('split',second[:1])]:
        sequence=front+[k for k in first if k not in front]
        yield name,point(sequence,hit)[None,:],np.array([1.])
    yield 'full',np.ones((1,N),bool),np.array([1.])
@lru_cache(maxsize=2048)
def patterns(hit,i,j): # positions relative to permuted alphabet
    w=[]
    for bits,mass in logs(hit):
        w.append(np.bincount(bits[:,i]*1+2*bits[:,j],mass,minlength=4))
    delta=w[0][3]-w[1][3]
    assert np.allclose(w[0]-w[1],delta*np.array([1,-1,-1,1]))
    if hit==0 and {i,j}=={1,2}:assert abs(delta-.25)<1e-10
    return np.array(w)
def compact(order,hit,i,j):
    first,second=order
    perm=organize(order)
    y=patterns(*[perm.index(k)for k in (hit,i,j)])
    other=[]
    for front in [[],second[:2],second[:1]]:
        s=front+[k for k in first if k not in front]
        other.append(int(s.index(i)<=s.index(hit))+2*int(s.index(j)<=s.index(hit)))
    return np.vstack([y,np.eye(4)[other+[3]]])
def transform(patterns,known,policy):
    # State convention for the two expected calls is i,j. An exposure to i adds one, to j adds two.
    z=np.arange(4)|int(known)
    if policy=='one': # use first missing predicted page, with i the first choice
        z=np.array([1,3,3,3])[z]
    elif policy=='second':z=np.array([2,3,3,3])[z]
    elif policy!='none':raise ValueError(policy)
    return patterns@np.eye(4)[z]
def test():
    r=np.random.default_rng(266)
    for _ in range(512):
        order=[r.permutation(N).tolist(),r.permutation(N).tolist()]
        hit=r.integers(N);i,j=r.permutation(N)[:2]
        y=compact(order,hit,i,j)
        for k,(arm,bits,w)in enumerate(policies(order,hit)):
            expected=np.bincount(bits[:,i]*1+2*bits[:,j],w,minlength=4)
            assert np.allclose(y[k],expected)
    print('512 integrations checked including names guessed incorrectly')
if __name__=='__main__':
    print('controls',patterns(0,1,2))
    test()
