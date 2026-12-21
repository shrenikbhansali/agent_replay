"""Synthetic end-to-end test of the decision and evaluation accounting. No archive access."""
from grade448 import *
import random
def check(n,tag):
    rng=random.Random(448*1000+n*41+tag)
    b=NS(U=[str(i)for i in range(n)],T=[str(i+100000)for i in range(37)])
    b.ids=b.U+b.T
    old={};raw={};t={};J={};z={}
    for u in b.ids:
        f=lambda i:None if i<0 else [str(i),str(i)]
        old[u]=f(rng.choice([-1,0,1,2]))
        raw[u]=f(rng.choice([-1,0,1,2])if tag else int(old[u][0])if old[u]else -1)
        t[u]=[rng.randrange(2),str(rng.randrange(4))]
        J[u]=rng.randrange(3)
        z[u]=round(rng.uniform(-1,1),1)
    b.t=dict(choice={u:0 if old[u]else -1 for u in b.ids},fp={u:[old[u]]for u in b.ids})
    b.A=[u for u in b.U if J[u]==0 and correct(t,u,old[u])]
    r=dict(policies={'M':dict(choose={'S':[0 if raw[u]else -1 for u in b.ids]})},
        body=dict(fp={v:raw for v in 'DGM'},data={v:{u:dict(inp=3,out=7)for u in b.ids}for v in 'DGM'}))
    W=stage(b,J,t,r,'M','S')
    types,ans=choose(b,r,'M','S')
    l=[u for u in b.U if types[u]=='disagree']
    a={u:z[u]for u in l if u not in b.A+W}
    tests={u:z[u]for u in b.T if types[u]=='disagree'}
    rnk=dict(a=len(set(l)&set(b.A)),b=len(set(l)&set(W)),margin=a,order=fixed(a),tests=tests)
    S=predict(rnk,J,sum(types[u]=='free'for u in W))
    import json
    assert S==json.loads(json.dumps(S))
    R,C=evalone(b,J,t,{},W,rnk,S,r,'D','M','S')
    for row in R:
        m=row['rule'];u=S[m]
        def send(i):
            if types[i]=='free'or J[i]==1:return ans[i]
            if J[i]==0:return old[i]
            if i in rnk['order'][:u['count']]:return ans[i]
            return old[i]
        assert row['service']==sum(correct(t,i,send(i))for i in b.U)
        assert row['teacher']==sum(correct(t,i,old[i])for i in b.U)
    return len(R)
if __name__=='__main__':
    q=sum(check(n,k)for n in (0,1,2,7,37,200,570,5747)for k in range(4))
    print('verified',q,flush=True)
