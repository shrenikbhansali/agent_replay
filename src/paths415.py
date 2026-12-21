"""415. Independent conic program over the ENTIRE two-task decision tree.
The observation matrix is L[state,action,outcome]. Both task orders are allowed."""
from cone415 import Program,np,NS,binary,variance,certificate
import sys,itertools
def setting(L,F,low):
    n,m,l=L.shape
    assert F.shape[0]==n and F.ndim==2 and low.shape==(m,)
    assert np.allclose(L.sum(2),1)and L.min()>=0
    return NS(L=L,goal=F,low=low,n=n,m=m,y=l)
def local(t):
    A=Program();d=t.goal.shape[1]
    p=A.vars(t.m);x=A.vars(t.m,t.y,d);h=A.vars(t.m,t.y)
    v=A.vars(1)[0];A.cost[v]=1.
    A.eq([(j,1)for j in p],1.)
    fixed=t.low.sum()>1-1.e-12
    factors=np.ones(t.m)
    if fixed:
        one=A.vars(1)[0];A.eq([(one,1)],1.)
        assert min(t.low)>0
        factors=np.sqrt(t.low)
    for a in range(t.m):
        if fixed:
            if a<t.m-1:A.eq([(p[a],1)],t.low[a])
        else:A.le([(p[a],-1)],-t.low[a])
        for o in range(t.y):A.epi(one if fixed else p[a],x[a,o],h[a,o])
    # Remove redundant linear moment equalities only, keep every statewise risk bound.
    basis=np.zeros((0,t.m*t.y))
    for s,w in enumerate(t.L):
        candidate=np.vstack([basis,w.ravel()])
        if np.linalg.matrix_rank(candidate)>len(basis):
            basis=candidate
            for j in range(d):
                A.eq([(x[a,o,j],w[a,o]*factors[a])for a,o in np.ndindex(w.shape)],t.goal[s,j])
        A.le([(v,-1)]+[(h[a,o],w[a,o])for a,o in np.ndindex(w.shape)],np.sum(t.goal[s]**2))
    return A.solve(tol=3.e-8)
def adaptive(t,u):
    T=[t,u]
    A=Program();d=t.goal.shape[1];assert u.goal.shape[1]==d
    v=A.vars(1)[0];A.cost[v]=1.
    first=[];paths=[]
    for i in range(2):
        a=T[i];b=T[1-i]
        p=A.vars(a.m,a.y,b.m)
        for j in range(a.m):
            first.extend((r,1)for r in p[j,0])
            for o in range(1,a.y):A.eq([(r,1)for r in p[j,0]]+[(r,-1)for r in p[j,o]])
        for j,o,k in np.ndindex(p.shape):
            prob=p[j,o,k]
            for z in range(b.y):
                cost=A.vars(1)[0];x=A.vars(d)
                A.epi(prob,x,cost)
                c=[None,None]
                c[i]=(j,o);c[1-i]=(k,z)
                paths.append((prob,cost,x,c))
    A.eq(first,1.)
    for s0,s1 in itertools.product(range(t.n),range(u.n)):
        goal=t.goal[s0]+u.goal[s1]
        used=[[[]for j in range(h.m)]for h in T]
        exp=[[]for _ in range(d)];sq=[(v,-1)]
        for p,cost,x,((a,o),(b,z))in paths:
            w=t.L[s0,a,o]*u.L[s1,b,z]
            if not w:continue
            for j in range(d):exp[j].append((x[j],w))
            sq.append((cost,w));used[0][a].append((p,-w));used[1][b].append((p,-w))
        for j in range(d):A.eq(exp[j],goal[j])
        A.le(sq,np.sum(goal**2))
        for i in range(2):
            # P(A_t=a) cannot depend on the state of t, so enforce just once per other state.
            if (s0,s1)[i]:continue
            fixed=T[i].low.sum()>1-1.e-12
            for j,low in enumerate(T[i].low):
                if fixed:
                    if j<T[i].m-1:A.eq(used[i][j],-low)
                elif low:A.le(used[i][j],-low)
    return A.solve(tol=3.e-8)
def binarytask(Y,C,floor):
    L=np.stack([1-Y,Y],2)
    return setting(L,Y@C,floor)
def arith():
    for same in (True,False):
        Y=np.array([[0,0],[1,0],[0,1]]+([[1,1]]if same else []))
        c=np.array([[1.],[-1.]])
        for p in (.1,.25,.33,.5,.75,.9):
            ans=binary(Y,c,[p,1-p])
            target=.25/(p*(1-p))if same else .25*max(p/(1-p),(1-p)/p)
            assert abs(ans.upper-target)<1.e-6 and ans.gap<1.e-6,(target,ans)
            f=binary(Y,c,[p,0])
            assert abs(f.p[0]-max(p,.5))<2.e-5
    print('analytic',24,flush=True)
def worlds(r,m):
    y=np.vstack([np.zeros((1,m),int),np.eye(m,dtype=int)])
    g=r.integers(max(1,m//2+1),size=m)
    return np.vstack([y]+[(g==j).astype(int)for j in set(g)if (g==j).sum()>1])
def trials(n):
    rng=np.random.default_rng(415);gap=[];errors=[];ad=[]
    arith()
    for i in range(n):
        d=i%3+1
        tasks=[]
        for h in range(2):
            m=int(rng.integers(2,4)) if i<60 else int(rng.integers(2,9))
            Y=worlds(rng,m)
            C=rng.integers(-2,3,(m,d)).astype(float)/2
            if i%6==0:C[0]=0
            floor=rng.dirichlet(np.ones(m))*[0,.2,.75,1,.95][(i+h)%5]
            b=binary(Y,C,floor)
            gap.append(b.gap/(1+b.upper))
            assert gap[-1]<3.e-5,(i,h,gap[-1],b,C,floor)
            tt=binarytask(Y,C,floor)
            val=local(tt).val
            errors.append(abs(val-b.upper)/(1+abs(val)))
            assert errors[-1]<1.e-5,(i,h,errors[-1],val,b)
            if i<60:
                if i%3==0:
                    # Fresh stochastic flags with more than two possible responses.
                    L=rng.dirichlet([1,1,1],size=(m+1,m))
                    F=rng.uniform(-1,1,size=(m+1,d))
                    tt=setting(L,F,floor)
                tasks.append(tt)
        if tasks:
            print('tree',i,flush=True)
            v=sum(local(t).val for t in tasks);a=adaptive(*tasks)
            diff=abs(a.val-v)/(1+abs(v))
            assert diff<1.e-5,(i,diff,v,a.val)
            ad.append(diff)
        if i%40==0:print('trial',i,max(gap),max(errors),max(ad),flush=True)
    print('checked',len(gap),'certificates',max(gap),'local',max(errors),'adaptive',len(ad),max(ad))
if __name__=='__main__':trials(int(sys.argv[1]))

