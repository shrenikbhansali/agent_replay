"""386. Independent LP over adaptive actions, order, and the entire final transcript.
Constraints do not impose early admission rules, state transitions or specific action probabilities."""
from rescuebound import expected_cap,minimax,distance,simple
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import itertools,collections,math,numpy as np
def oracle(world,a,B,M,nest):
    valid=[i for i,c in enumerate(world)if c]
    out=collections.Counter()
    for bits in itertools.product([0,1],repeat=len(valid)):
        offered=[(i,world[i])for i,b in zip(valid,bits)if b]
        q=a**len(offered)*(1-a)**(len(valid)-len(offered))/math.factorial(len(offered))
        for p in itertools.permutations(offered):
            practice=p[:B]
            demo=tuple(v for v in (practice if nest else p)if v[1]!=1)[:M]
            out[practice,demo]+=q
    assert abs(sum(out.values())-1)<1.e-10
    return out
def tree(T,k,a,B,M,nested):
    worlds=list(itertools.product(range(k+1),repeat=T))
    W=np.asarray(worlds)
    targets=[oracle(w,a,B,M,nested)for w in worlds]
    # Variable 0 is the largest expected number of service losses across complete worlds.
    # Prefix realization weight is the policy probability of that action history on any compatible reply sequence.
    V=1
    def var():
        nonlocal V
        j=V;V+=1
        return j
    rows=[];rhs=[];terms=[collections.defaultdict(list)for w in worlds]
    costs=[{0:-1}for w in worlds]
    def expand(remaining,ix,parent=None):
        assert len(ix)>0
        r={}if parent is None else {parent:-1}
        if remaining:
            for t in sorted(remaining):
                for j in range(1,k+1):
                    h=var();r[h]=1
                    if j!=1:
                        for w in ix[W[ix,t]==1]:costs[w][h]=1
                    hit=W[ix,t]==j
                    for b in [False,True]:expand(remaining-{t},ix[hit==b],h)
        else:
            # Any terminal record given positive mass must be supported under each still possible world.
            feasible=set.intersection(*(set(targets[w])for w in ix))
            for label in sorted(feasible):
                h=var();r[h]=1
                for w in ix:terms[w][label].append(h)
        rows.append(r);rhs.append(float(parent is None))
    expand(set(range(T)),np.arange(len(W)))
    for w,K in enumerate(targets):
        for label,q in K.items():
            rows.append({x:1 for x in terms[w][label]});rhs.append(q)
    def sparse(r):
        ijv=[(i,j,v)for i,expr in enumerate(r)for j,v in expr.items()]
        ii,jj,vv=zip(*ijv)
        return coo_matrix((vv,(ii,jj)),shape=(len(r),V)).tocsr()
    sol=linprog(np.r_[1.,np.zeros(V-1)],A_eq=sparse(rows),b_eq=rhs,A_ub=sparse(costs),
        b_ub=np.zeros(len(W)),bounds=(0,None),method='highs')
    assert sol.success,(T,k,a,B,M,nested,sol.message)
    val=minimax(T,k,a,B,nested)
    assert abs(val-sol.fun)<1.e-7,(val,sol.fun)
    print('LP',T,k,round(a,3),B,M,nested,V,len(rows),round(sol.fun,6),abs(val-sol.fun),flush=True)
    return abs(val-sol.fun)
def check():
    count=0;err=0.;cases=0;delta=0.
    for T,k in [(1,2),(2,2),(2,3),(3,2)]:
        for a in (1/k,.2):
            for B in range(1,T+1):
                for M in range(1,min(T,2)+1):
                    for n in [False,True]:
                        err=max(err,tree(T,k,a,B,M,n));count+=1
    print('optimal',count,err,flush=True)
    rng=np.random.default_rng(386)
    for C in range(1,25):
        for _ in range(35):
            B=int(rng.integers(0,C+2));M=int(rng.integers(0,C+2));E=int(rng.integers(0,C+1))
            a=rng.choice([0.,.18,1/3,.67,1.,rng.uniform()])
            y=distance(C,E,a,B,M)
            alt=simple(C,E,a,B,M)
            gap=np.max(abs(np.subtract(y,alt)));assert gap<1.e-7,(C,E,a,B,M,y,alt)
            delta=max(delta,gap);cases+=1
    for C in range(1,6):
        for E in range(C+1):
            for B in range(1,C+1):
                w=[2]*E+[1]*(C-E)
                p,q=[oracle(w,1/3,B,2,n)for n in (True,False)]
                tv=sum(abs(p[k]-q[k])for k in set(p)|set(q))*.5
                v=distance(C,E,1/3,B,2)[0]
                assert abs(v-tv)<1.e-8
                cases+=1;delta=max(delta,abs(v-tv))
    print('verified',count,err,cases,delta,flush=True)
if __name__=='__main__':check()
