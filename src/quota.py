"""361. Change practice schedules without changing verified workflow support or updates per student."""
from discrete import archive,factors,adjoint,sums,source,scripts as parent,MASS
from listgrade import proof
from practice import ROOT,OUT,sha,read,write,numpy
import sys,numpy as np,torch,time
from collections import Counter
def path(a):return OUT/f'roles361_7_{a}.json'
def files():return parent()+[ROOT/'src'/q for q in ('listgrade.py','pupil.py','quota.py')]+[ROOT/'notes'/'361_quota_pre.md']
def original(a):
    src,d,r,c=proof('7',a)
    assert read(d/'verified.json')['inputs']==sha(d/'complete.json')
    with np.load(src/'lists.npz')as z:
        b1=z['1536_B_common'].astype(int);b2=z['1536_request'].astype(int)
    return src,r,b1,b2
def constrained(A,t,role,which):
    """Maintain the same order of role labels as the receiving list, even at replacement."""
    m=len(which)
    step=MASS/m
    # CPU double precision Gram, contiguous rows
    G=np.ascontiguousarray(numpy(A))
    val=numpy(t).copy()-G.diagonal()*(step/2)
    seq=np.empty(m,int)
    choices={d:np.where(role==d)[0]for d in (1,2)}
    costs=[]
    for cycle in range(3):
        for j,r in enumerate(which):
            if cycle:val+=G[seq[j]]*step
            ok=choices[r]
            i=ok[np.argmax(val[ok])]
            seq[j]=i;val-=G[i]*step
        y=np.bincount(seq,minlength=len(role))*step
        loss=float(y@(G@y-2*numpy(t)))
        costs.append(loss)
    assert np.max(np.diff(costs))<1.e-6 and np.array_equal(which,role[seq])
    return seq,costs
def schedule(roles,index,q0,u0):
    rng=np.random.default_rng(361)
    n=len(q0)
    assert len(u0)==n==1536
    def mix(old,goal):
        result=np.empty(n,int)
        for k in [1,2]:
            choices=old[roles[old]==k]
            count=int(np.sum(goal==k))
            a=np.concatenate([rng.permutation(choices)for j in range((count+len(choices)-1)//len(choices))])[:count]
            result[goal==k]=rng.permutation(a)
        assert np.array_equal(roles[result],goal)
        return result
    even=rng.permutation(np.array([1,2]*(n//2)))
    q,r=roles[q0],roles[u0]
    courses=dict(BR=mix(q0,r),RB=mix(u0,q),Bhalf=mix(q0,even),Rhalf=mix(u0,even))
    blank=np.zeros(n,int)
    w=1./np.bincount(index)[index]
    for k in (1,2):
        p=np.where(roles==k,w,0.);p/=p.sum()
        blank[r==k]=rng.choice(len(roles),int((r==k).sum()),replace=True,p=p)
    courses['iid']=blank
    return courses
def create(a):
    t0=time.monotonic();torch.manual_seed(361);torch.set_num_threads(3)
    src,r,q,u=original(a)
    g,s,T,e,z,sig=archive('7',a,'cpu');b=g.b
    assert z.n==r['n']and e==read(src/'approved.json')
    role=b.role[z.p]
    acts=schedule(role,z.i,q,u)
    print('inputs',a,z.n,len(e),round(time.monotonic()-t0,1),flush=True)
    A=sums(factors(g,s,z));t=sums(adjoint(g,s,z,T['B'].v))
    acts['opt'],log=constrained(A,t,role,role[u])
    acts.update(B_common=q,request=u)
    counts={}
    for k,j in acts.items():
        x=np.bincount(j,minlength=z.n)*(MASS/len(j))
        loss=float(x@(numpy(A)@x-2*numpy(t)))
        counts[k]=[int(np.sum(role[j]==1)),len(set(j)),len(set(z.i[j])),loss]
        print('quota',a,k,counts[k],flush=True)
    assert abs(log[-1]-counts['opt'][-1])<1.e-5
    p=path(a)
    assert not p.exists()
    print('ready',a,write(p,dict(files={p.name:sha(p)for p in files()},B=sig,archive=r['key'],base=r['lists'],
        log=log,counts=counts,plans={k:j.tolist()for k,j in acts.items()})),round(time.monotonic()-t0,1))
if __name__=='__main__':create(*sys.argv[1:])
