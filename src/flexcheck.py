"""391. Exact adaptive tree LP with only a marginal practice law and a lower bound on expected rescue count.
Memory can take all confirmed rescues up to capacity. Thus a terminal path's maximum possible number
of retained rescues is sufficient and necessary for these constraints, independently of teaching order."""
from rescuebound import distance,expected_cap
from rescuecheck import oracle,linprog,coo_matrix
import itertools,numpy as np,collections,math,sys
from functools import lru_cache
@lru_cache(None)
def law(T,k,a,B,M,rho,C,E):
    def u(c,e):
        if not 1<=e<=c<=T:return 0.
        return expected_cap(c,a,B)/c+rho*distance(c,e,a,B,M)[1]/e
    loss=(C-E)*(k-1)*u(C,E+1)
    rescue=E*u(C,E)
    other=(T-C)*(k-1)*u(C+1,E+1)
    return np.array([loss,loss+(k-1)*rescue+other,rescue])
def system(T,k,a,B,M):
    worlds=list(itertools.product(range(k+1),repeat=T));W=np.asarray(worlds)
    count=0
    def var():
        nonlocal count
        count+=1
        return count-1
    eq=[];rhs=[]
    measures=[[{}for _ in range(3)]for v in worlds]
    practice=[collections.defaultdict(list)for v in worlds]
    memory=[{}for v in worlds]
    assignments=[(np.count_nonzero(x),np.count_nonzero(x>1))for x in W]
    def play(remaining,idx,h=-1,success=()):
        track={}if h<0 else{h:-1}
        if remaining:
            for t in sorted(remaining):
                for j in range(1,k+1):
                    p=var();track[p]=1
                    hit=W[idx,t]==j
                    if j!=1:
                        for i in idx:measures[i][1][p]=1
                        for i in idx[W[idx,t]==1]:measures[i][0][p]=1
                        for i in idx[hit]:measures[i][2][p]=1
                    play(remaining-{t},idx[~hit],p,success)
                    play(remaining-{t},idx[hit],p,(*success,(t,j)))
        else:
            confirmed=min(M,sum(j!=1 for t,j in success))
            for i in idx:
                if confirmed:memory[i][h]=-confirmed
            # Can independently select any valid ordered W among observed approvals.
            for n in range(min(B,len(success))+1):
                for z in itertools.permutations(success,n):
                    p=var();track[p]=1
                    for i in idx:practice[i][z].append(p)
        eq.append(track);rhs.append(float(h<0))
    play(set(range(T)),np.arange(len(W)))
    target=[]
    for i,v in enumerate(worlds):
        weights=collections.Counter();nested=full=0.
        for (w,m),p in oracle(v,a,B,M,False).items():
            weights[w]+=p;full+=len(m)*p
            nested+=min(M,sum(j!=1 for t,j in w))*p
        assert set(practice[i])==set(weights)
        for z,q in weights.items():
            eq.append({p:1 for p in practice[i][z]});rhs.append(q)
        target.append([nested,full])
    def sparse(table):
        ii=[];jj=[];vv=[]
        for i,w in enumerate(table):
            for j,value in w.items():ii.append(i);jj.append(j);vv.append(value)
        return coo_matrix((vv,(ii,jj)),shape=(len(table),count)).tocsr()
    return sparse(eq),np.array(rhs),sparse(memory),np.array(target),assignments,[sparse([z[t]for z in measures])for t in range(3)]
def check(T,k,a,B,M):
    eq,b,mem,goals,world,cost=system(T,k,a,B,M)
    err=0.;n=0
    print('tree',T,k,a,B,M,eq.shape,eq.nnz,flush=True)
    for rho in [0.,.4,1.]:
        goal=-(goals@np.array([1-rho,rho]))
        for c,e in sorted(set(world)):
            v=law(T,k,a,B,M,rho,c,e)
            idx=[t for t,z in enumerate(world)if z==(c,e)]
            for j in range(3):
                f=np.array(cost[j][idx].mean(0)).ravel()
                if f.max()==0:assert v[j]==0;continue
                sol=linprog(f,A_ub=mem,b_ub=goal,A_eq=eq,b_eq=b,bounds=(0,None),method='highs')
                assert sol.success,(rho,c,e,j,sol.message)
                new=abs(sol.fun-v[j]);err=max(err,new);n+=1
                assert new<1.e-7,(T,k,a,B,M,rho,c,e,j,v[j],sol.fun)
        print('checked',T,k,a,B,M,rho,n,err,flush=True)
    return n,err
if __name__=='__main__':
    z=0;err=0.
    for v in [(2,2,.5,1,1),(2,3,.3,1,2),(3,2,.5,2,1),(3,2,.31,1,2),(3,3,1/3,2,1)]:
        m,q=check(*v);z+=m;err=max(err,q)
    print('verified',z,err,flush=True)
