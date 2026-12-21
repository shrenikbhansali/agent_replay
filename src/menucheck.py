"""393. Exact adaptive tree LP with only a marginal practice law and a lower bound on expected rescue count.
Memory can take all confirmed rescues up to capacity. Thus a terminal path's maximum possible number
of retained rescues is sufficient and necessary for these constraints, independently of teaching order."""
from rescuebound import distance,expected_cap
from rescuecheck import oracle,linprog,coo_matrix
import itertools,numpy as np,collections,math,sys
from functools import lru_cache
def system(menu,weights,a,B,M):
    T=len(menu)
    worlds=list(itertools.product(*(range(k+1)for k in menu)));W=np.asarray(worlds)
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
                for j in range(1,menu[t]+1):
                    p=var();track[p]=1
                    hit=W[idx,t]==j
                    if j!=1:
                        for i in idx:measures[i][1][p]=1
                        for i in idx[W[idx,t]==1]:measures[i][0][p]=weights[t][j-2]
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
    return sparse(eq),np.array(rhs),sparse(memory),np.array(target),worlds,[sparse([z[t]for z in measures])for t in range(3)]
def cost_at(S,menu,weights,w):
    return math.prod(weights[t][w[t]-2]for t in S if w[t]>1)
def check(menu,weights,a,B,M):
    eq,b,mem,goals,world,cost=system(menu,weights,a,B,M)
    T=len(menu);err=0.;n=0
    print('tree',menu,weights,a,B,M,eq.shape,eq.nnz,flush=True)
    for rho in (0.,.4,1.):
        goal=-(goals@np.array([1-rho,rho]))
        top=0.
        for C in range(1,T+1):
            for S in itertools.combinations(range(T),C):
                ids=[i for i,w in enumerate(world)if tuple(j for j,y in enumerate(w)if y)==S]
                d=[sum(weights[t])for t in S]
                coefficients=np.array([1.])
                for x in d:coefficients=np.convolve(coefficients,[1.,x])
                idx=[np.array([i for i in ids if sum(y>1 for y in world[i])==e],int)for e in range(C+1)]
                for e,I in enumerate(idx):
                    p=np.array([cost_at(S,menu,weights,world[i])for i in I])
                    assert abs(sum(p)-coefficients[e])<1.e-7
                    if e==C or coefficients[e+1]==0:continue
                    v=(e+1)*coefficients[e+1]/coefficients[e]*(expected_cap(C,a,B)/C+rho*distance(C,e+1,a,B,M)[1]/(e+1))
                    f=np.array((p/p.sum())@cost[0][I]).ravel()
                    sol=linprog(f,A_ub=mem,b_ub=goal,A_eq=eq,b_eq=b,bounds=(0,None),method='highs')
                    assert sol.success,(rho,C,e,sol.message)
                    new=abs(sol.fun-v);err=max(err,new);n+=1
                    assert new<1.e-7,(menu,rho,S,e,v,sol.fun)
                    if e==0:top=max(top,v)
        d=sorted([sum(w)for w in weights],reverse=True)
        maxval=max(sum(d[:C])*((1-rho)*expected_cap(C,a,B)/C+rho*a) for C in range(1,T+1))
        assert abs(maxval-top)<1.e-7
        from scipy.sparse import hstack,vstack,csr_matrix
        m=eq.shape[1];pad=lambda x:hstack([x,csr_matrix((x.shape[0],1))])
        sol=linprog(np.r_[np.zeros(m),1.],A_ub=vstack([pad(mem),hstack([cost[0],-np.ones((len(world),1))])]),
            b_ub=np.r_[goal,np.zeros(len(world))],A_eq=pad(eq),b_eq=b,bounds=(0,None),method='highs')
        assert sol.success and abs(sol.fun-maxval)<1.e-7
        err=max(err,abs(sol.fun-maxval));n+=1
        print('checked',menu,rho,n,top,err,flush=True)
    return n,err
if __name__=='__main__':
    z=0;err=0.
    for v in [([1,2,3],[[],[1],[1,1]],1/3,1,1),([2,2,3],[[1.5],[2.5],[.25,1.25]],.3,2,1),
              ([1,1,3],[[],[],[2.5,1.]],1/3,2,2),([2,3,3],[[1],[1,1],[1,1]],1/3,1,1)]:
        m,q=check(*v);z+=m;err=max(err,q)
    print('verified',z,err,flush=True)
