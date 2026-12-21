"""Independent tests of the linear space, static witness, feasible execution and log feedback."""
from lesson_adaptive import *
from lesson_flow import margins,flat,price,order_flow,optimize,expected,rotations,pl,probs
from lesson_twin import match,verify,terminal,couple_order
from skill_nouns import DST
from itertools import permutations
from scipy.optimize import linprog
import hashlib,json

def adaptive(n):
    rng=np.random.default_rng(251+n)
    memo={}
    def arbitrary(core,menu):
        if core not in memo:
            memo[core]=rng.normal(size=(len(menu),len(menu)))
        return memo[core]
    error=0.;illegal=0.
    allf=[]
    # Fix potential outputs. Verify actual path probabilities; do not assume the capacity of each row.
    for y in product((0,1),repeat=n):
        mats=[all_rows(y,arbitrary,.91,kind)for kind in ('sign','center','linear')]
        F=mats[0]
        allf.append(F)
        for f in mats:error=max(error,verify(f,flat(n)))
        M=np.zeros(1<<n);M[0]=1.
        u=np.zeros(1<<n);u[0]=1.
        for s in range((1<<n)-1):
            log={j:v for j,v in enumerate(y)if (s>>j)&1}
            q=mutate(n,log,arbitrary,.91,'sign')
            assert np.max(abs(q*M[s]-F[s]))<1.e-10
            for a in np.flatnonzero(q):
                M[s|1<<a]+=M[s]*q[a]
                # Incorrect edit: multiply by a factor chosen from the entire current log.
                p=1./(n-len(log))
                strength=1 if sum(log.values())%2 else -1
                u[s|1<<a]+=u[s]*(p+strength*(q[a]-p))
        error=max(error,float(np.max(abs(M-margins(flat(n))))))
        illegal=max(illegal,float(np.max(abs(u-margins(flat(n))))))
    assert error<1e-9 and illegal>1e-3
    return dict(n=n,worlds=len(allf),max_violation=error,unmasked_violation=illegal,
                adaptive=max(float(np.abs(f-allf[0]).sum())for f in allf))
def witness():
    laws=[order_flow([(0,)+r for r in rotations(cy)])for cy in [(1,3,2),(1,2,3)]]
    verify(*laws)
    from lesson_flow import topology
    m,b,member,depth,*_=topology(4)
    y=[price(member[:,1],member[:,j].astype(float))for j in (2,3)]
    val=np.array([[expected(f,c)for c in y]for f in laws])
    shared=(laws[0]+laws[1])/2
    best=expected(optimize((y[0]+y[1])/2,shared),(y[0]+y[1])/2)
    assert abs(best-.5)<1e-9 and np.max(abs(val-np.array([[2,1],[1,2]])/3))<1.e-9
    return dict(adaptive=float(val.diagonal().mean()),static=best,anti=float(val[::-1].diagonal().mean()))
def lp(n):
    rng=np.random.default_rng(25135+n)
    perms=np.array(list(permutations(range(n))))
    z=np.cumsum(1<<perms,axis=1)
    y=np.c_[np.zeros(len(z),int),z[:,:-1]]
    ids=np.arange(1<<n)
    X=(z[:,None,:]==ids[None,:,None]).any(2).T.astype(float)
    eq=np.vstack((np.c_[np.ones((1,len(z))),np.zeros((1,len(z)))],np.c_[X,-X]))
    target=np.r_[1.,np.zeros(len(X))]
    err=0.
    for trial in range(6):
        c=rng.normal(size=(1<<n,n))
        pay=c[y,perms].sum(1)
        res=linprog(np.r_[-pay,pay],A_eq=eq,b_eq=target,method='highs')
        assert res.success
        f,g=match(c)
        err=max(err,abs(expected(f-g,c)+res.fun),verify(f,g))
    assert err<1e-7
    return dict(n=n,tests=6,error=err)
def feedback(n):
    from lesson_flow import topology
    rng=np.random.default_rng(251+n)
    mask,bit,member,depth,s,a,t=topology(n)
    laws=np.stack([optimize(rng.normal(size=(1<<n,n)))for _ in range(12)])
    w=rng.dirichlet(np.ones(len(laws)))
    log=np.einsum('m,msa->sa',w,laws)
    bound=0.;error=0.;max_use=0.
    for hit in mask:
        for cap in range(1,n+1):
            u,j,d,p=terminal(log,hit,cap)
            yes=p>0
            f=laws[:,u,j]
            L=rng.random(len(p))
            truth=f@L
            phi=f[:,yes]/p[None,yes]
            guess=(phi*L[None,yes])@p[yes]
            error=max(error,float(max(abs(guess-truth))))
            moment=w@((phi*L[None,yes])**2@p[yes])
            upper=terminal(flat(n),hit,cap)[-1]@np.minimum(d,n+1-d)
            assert moment<=upper+1.e-8 and upper<=(n+1)//2+1.e-9
            bound=max(bound,float(upper))
            max_use=max(max_use,float(moment))
    # Enumerate actual full paths to validate the experimental coupling, including truncation.
    for f in list(laws[:2])+[log]:
        Q=probs(f)
        incoming=margins(f)
        for hit in range(1<<n):
            u,j,d,p=terminal(f,hit)
            for row in permutations(range(n)):
                prob=1.;trace=[];state=0
                for a1 in row:
                    prob*=Q[state,a1];trace.append(a1);state|=1<<a1
                    if state&hit:break
                last=trace.pop();prev=state^(1<<last)
                mass=float(p[(u==prev)&(j==last)].sum())
                for item in trace[::-1]:
                    mass*=f[prev^(1<<item),item]/incoming[prev]
                    prev^=1<<item
                error=max(error,abs(mass-prob))
    assert error<1e-9
    return dict(n=n,comparisons=n*(1<<n),max_second_moment=max_use,worst_bound=bound,max_error=error)
if __name__=='__main__':
    out=dict(dim=[],example=witness(),adaptive=[],lp=[],feedback=[])
    for alph in [(1,1,1),(2,2,2),(2,3,2,2),(1,2,3,1,2),(2,)*5,(2,)*6]:
        for k in range(len(alph)):
            out['dim'].append(constraint_test(alph,k))
        print('ranks',alph,[d['rank']for d in out['dim'][-len(alph):]],flush=True)
    for n in range(3,7):
        for t,fn in [('adaptive',adaptive),('lp',lp),('feedback',feedback)]:
            if t=='lp'and n>5:continue
            v=fn(n);out[t].append(v);print(t,v,flush=True)
    (DST/'adaptive_check.json').write_text(json.dumps(out,indent=2,default=float)+'\n')

