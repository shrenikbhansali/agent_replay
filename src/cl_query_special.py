"""Construct auxiliary balanced tables. Exact finite certificate for the exceptional six-call case."""
from cl_offsetcode import *
from scipy.optimize import milp,Bounds,LinearConstraint
from functools import lru_cache

PAIRS=list(combinations(range(4),2))
def balanced_search(q,distinct=False):
    # At most one missed separation beyond the unavoidable floor for q=11, none for q=12 and 18.
    deck=np.array([row for row in product(range(3),repeat=4)if max(Counter(row).values())<=2])
    command=[np.ones(len(deck))];lo=[q];hi=[q]
    for i in range(4):
        for a in range(3):
            command.append((deck[:,i]==a).astype(int))
            lo.append(q//3+(a<q%3));hi.append(lo[-1])
    for i,j in PAIRS:
        command.append((deck[:,i]!=deck[:,j]).astype(int))
        lo.append(q*5//6);hi.append(q)
    # Consider each table as a multiset of queries. One arbitrary row can repeat.
    r=milp(np.zeros(len(deck)),integrality=1,bounds=Bounds(0,1 if distinct else q),
            constraints=LinearConstraint(np.stack(command),np.array(lo),np.array(hi)),options=dict(time_limit=75.))
    print('balanced search',q,r.message,flush=True)
    if not r.success:return None
    y=np.rint(r.x).astype(int)
    code=np.repeat(deck,y,axis=0)
    assert len(code)==q and distance(code)[np.triu_indices(4,1)].min()==5*q//6
    assert np.all(np.sort(code,axis=0)==np.sort(code[:,:1],axis=0))
    print('code',q,histogram(code),flush=True)
    return code
@lru_cache(None)
def cert(arcs):
    edges=np.array(arcs,dtype=int)
    x,r=potential(np.eye(3)[edges[:,0]]-np.eye(3)[edges[:,1]])
    # Rational primal/dual recheck. No dependence on a tolerance or LP status.
    x=[Fraction(float(t)).limit_denominator(100000)for t in x]
    y=[max(Fraction(0),1-x[a]+x[b])for a,b in arcs]
    assert all(sum(t*((a==h)-(b==h))for t,(a,b)in zip(y,arcs))==0 for h in range(3))
    assert sum(y)==sum(t*t for t in y)
    return sum(y),tuple(x),tuple(y)
def six():
    # d>=5 forces all six rows to have a distinct colliding pair, with other labels all different.
    # Fix row order by that pair. The first row can be 0012 by a global renaming of the alphabet.
    choices=[]
    for a,b in PAIRS:
        r=[]
        for x,y,z in permutations(range(3)):
            t=[x]*4
            i,j=[v for v in range(4)if v not in (a,b)]
            t[i]=y;t[j]=z
            r.append(t)
        choices.append(r)
    scores=Counter();codes=[];best=Fraction(0);used=set();bestw=None
    for c in product(choices[0][:1],*choices[1:]):
        pairs=[tuple(sorted((r[i],r[j])for r in c if r[i]!=r[j]))for i,j in PAIRS]
        used.update(pairs)
        vals=[cert(p)[0]for p in pairs]
        v=min(vals)
        if v>best:
            best=v;bestw=c
        scores[v]+=1
        codes.append(dict(code=histogram(c),minimum=str(v),**{'c'+str(x)+str(y):str(d)for (x,y),d in zip(PAIRS,vals)}))
    assert sum(scores.values())==6**5
    print('optimal',best,histogram(bestw),scores,flush=True)
    out=DEST/'offsetcode'
    save(out/'six.csv',codes)
    save(out/'certificates.csv',[dict(arcs=histogram(p),squared=str(cert(p)[0]),potential=' '.join(map(str,cert(p)[1])),flow=' '.join(map(str,cert(p)[2])))for p in sorted(used)])
    for i,j in PAIRS:
        w=np.array(bestw)
        assert verify_pair(w[:,i],w[:,j])>=float(best)-1e-7
if __name__=='__main__':
    import sys
    if 'distinct'not in sys.argv:six()
    for q in (11,12,18):balanced_search(q,'distinct'in sys.argv)
