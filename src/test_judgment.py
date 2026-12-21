"""381. Independent feasibility and approximation tests in the raw action-outcome variables."""
import agent_signals
from scipy.optimize import linprog
import numpy as np
from judgment import channels,compile_one,sample,joint_oracle,ideal_write,balanced,two_records
from onebit import layout
import itertools,collections
def design(Y,h):
    n,m=Y.shape
    # T[t,j,b] says whether query j in world t can give answer b.
    T=np.stack((1-Y,Y),axis=2)
    M=np.kron(T.reshape(n,-1),np.eye(h))
    prob=np.kron(np.eye(m),np.ones((1,h*2))*.5)
    check=np.kron(np.eye(m),np.r_[np.ones(h),-np.ones(h)])
    return M,prob,check
def trial(Y,K,p=None,approx=False):
    n,m=Y.shape;h=K.shape[1];w=n*h
    M,prob,C=design(Y,h)
    C=np.vstack([C,prob.sum(0)])
    d=np.r_[np.zeros(m),1.]
    if p is not None:C=np.vstack([C,prob]);d=np.r_[d,p]
    if not approx:
        return linprog(np.zeros(2*m*h),A_eq=np.vstack([C,M]),b_eq=np.r_[d,K.ravel()],bounds=(0,None),
            method='highs').success
    # Additional variables for the pointwise deficit max(K_i - Mx,0) in each world and one scalar epigraph.
    assert h==m+1
    F=M[np.column_stack([np.zeros(n),1-Y]).ravel()==1]
    C=np.vstack([C,F]);d=np.r_[d,np.zeros(len(F))]
    B=np.column_stack([C,np.zeros((len(C),w+1))])
    A=np.block([[-M,-np.eye(w),np.zeros((w,1))],
        [np.zeros((n,M.shape[1])),np.kron(np.eye(n),np.ones((1,h))),-np.ones((n,1))]])
    res=linprog(np.r_[np.zeros(A.shape[1]-1),1.],A_ub=A,b_ub=np.r_[-K.ravel(),np.zeros(n)],A_eq=B,
        b_eq=d,bounds=(0,None),method='highs')
    assert res.success
    return res.fun
def marginal(Y,s,alpha,beta,p=None):
    n,m=Y.shape;h=3*(m+1)
    M,prob,C=design(Y,h)
    # LP imposes only the marginal oracle rates. The joint distribution is completely free.
    L=np.vstack([np.kron(np.eye(m+1),np.ones((1,3))),np.tile(np.eye(3),(1,m+1))])
    H=np.column_stack([np.full(n,1-beta),beta*(1-Y[:,s]),beta*Y[:,s]])
    rhs=np.column_stack([ideal_write(Y,alpha),H])
    C=np.vstack([C,np.kron(np.eye(n),L)@M])
    d=np.r_[np.zeros(m),rhs.ravel()]
    if p is not None:C=np.vstack([C,prob]);d=np.r_[d,p]
    return linprog(np.zeros(2*m*h),A_eq=C,b_eq=d,bounds=(0,None),method='highs').success
def frequency(m,s,alpha,beta):
    p=1-(m-1)*alpha;zz=np.clip(np.array([0,alpha/p,beta/p,1]),0,1)
    xx=np.r_[0,p+alpha*np.arange(m)];xx[-1]=1.
    K=np.zeros((m+1,m+1,3))
    for i in range(m+1):
        for xs,xe in zip(xx[:-1],xx[1:]):
            for zs,ze in zip(np.sort(zz)[:-1],np.sort(zz)[1:]):
                # Breakpoints of coincident events can differ by one ulp.
                if xe-xs<2.e-14 or ze-zs<2.e-14:continue
                visits=[]
                def send(j):
                    assert 0<=j<m and not visits
                    visits.append(j)
                    return i==j+1
                r,h=two_records(m,s,alpha,beta,send,[(xs+xe)/2,(zs+ze)/2])
                assert len(visits)==1
                K[i,0 if r is None else r+1,0 if h is None else h+1]+=(xe-xs)*(ze-zs)
    assert np.max(abs(K.reshape((m+1,-1))-joint_oracle(m,s,alpha,beta)))<1.e-10
def check():
    rng=np.random.default_rng(381)
    c=collections.Counter();e=0.
    bad=np.array([[.1,.9],[0.,1.],[0.,1.]])
    assert compile_one(layout([0,1],[0,1]).worlds,bad)is None
    for m in range(1,7):
        W=layout(range(m),range(m)).worlds
        for i in range(100):
            b=layout(range(m),rng.integers(0,m,m))
            Y=b.worlds
            h=int(rng.integers(2,7));p=rng.dirichlet(np.ones(m))
            if i%11==0 and m>1:p[0]=0.;p/=p.sum()
            T=rng.dirichlet(np.ones(h),size=(m,2))
            K=((1-Y)*p)@T[:,0]+(Y*p)@T[:,1]
            intentional=(i%4==0)
            if i%4==1:K=rng.dirichlet(np.ones(h),size=len(Y))
            if i%4==2:p=rng.dirichlet(np.ones(m))
            if i%4==3 and len(Y)>m+1:K[-1]=K[0]
            if i%3==0:p=None
            z=compile_one(Y,K,p)
            valid=trial(Y,K,p)
            assert valid==(z is not None)and (not intentional or valid)
            c['exact '+str(valid)]+=1
            tau=rng.uniform()
            delta,rate,t,K=balanced(Y,tau,p)
            gap=abs(delta-trial(Y,ideal_write(Y,tau),p,True))
            assert gap<1.e-7
            e=max(e,gap);c['tv']+=1
            s=int(rng.integers(m))
            a=rng.uniform(0,min(1.,1.45/m));h=rng.uniform()
            if i%7==0:a=1/m;h=.7/m
            if i%9==1:a=0.
            if i%11==2:h=0.
            ok=(m-1)*a+max(a,h)<=1+1.e-10 if p is None else p.min()>=a-1.e-10 and p[s]>=h-1.e-10
            assert ok==marginal(W,s,a,h,p)
            c['marginal '+str(ok)]+=1
            if (m-1)*a+max(a,h)<=1+1.e-10:frequency(m,s,a,h);c['actions']+=1
            K=joint_oracle(m,s,a,h,independent=True)
            yes=ok and (m==1 or h*a==0)
            assert trial(W,K,p)==yes and (compile_one(W,K,p)is not None)==yes
            c['independent '+str(yes)]+=1
        print('checked',m,c,e,flush=True)
    print('verified',c,e)
if __name__=='__main__':check()
