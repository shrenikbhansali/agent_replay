"""Agent-independent pipeline checks. All outcomes and assignments here are artificial."""
from trial437 import *
from program436 import (bootstrap,exposures,prior,pool,busy,model_state,examples,compile_program,verify)
from choose437 import check,decisions
def mock():
    q,z=bootstrap()
    b=exposures(q,z)
    mem=pool(b);new=prior('olmo7')
    m=model_state('7',new)
    model,loss=compile_program(*examples(b,m,mem))
    order={}
    for u in q['trial']+q['dev']:
        t=Task.parse(q['text'][u])
        v=table(m,mem,query(mem,t),t.ix)
        order[u]=sort(t,evaluate(model,v))
    return NS(q=q,new=new,dense=busy(mem),original=new,mem=mem,
              m=m,model=model,order=order,s='7')
def run():
    p=mock();info=build(p);q=p.q
    rng=np.random.default_rng(437)
    idx=np.arange(info.nt)
    A=rng.integers(0,4,len(idx))
    y=(rng.random((len(idx),3))<[.46,.62,.47]).astype(int)
    # If two programs take identical actions, they have the same outcome.
    for i in range(3):
        for j in range(i):
            y[:,i]=np.where(info.same[:info.nt,i,j],y[:,j],y[:,i])
    keep=(A<3)&(y[idx,np.minimum(2,A)]>0)
    wins={info.ids[i]:dict(agent=LABEL[A[i]])for i in np.flatnonzero(keep)}
    z=plan(info,wins)
    for m in z['choices']:check(info.ids,m,q['trial'],wins)
    r=decisions(q,dict(ids=info.ids,ranking=[z]),[A])
    for x,m in zip(r,z['choices']):
        for entry in x['records']:
            cols=m['trial'][:entry['k']];ref=x['ref']
            assert all(i<info.nt and not keep[i]for i in cols)
            assert entry['votes']==sum(int(A[i]==ref)-int(A[i]==m['alt'][i])for i in cols)
            assert entry['proposed']==int(sum(A[i]==POST for i in cols))
            assert entry['family']<=entry['affirm']==int(entry['lower']>0)
    from grade437 import stats,summarize
    T=len(info.ids)
    Y=rng.integers(0,2,(T,3));Y[idx]=y
    cost=rng.integers(1,11,(T,3))
    for j in range(3):
        for i in range(j):
            k=info.same[:,i,j]
            Y[k,j]=Y[k,i];cost[k,j]=cost[k,i]
    test=NS(Y=Y,cost=cost,A=np.array([A]),n=info.nt,ids=info.ids,rooms=np.arange(T)%22)
    R=[];H={}
    for d,m in zip(r,z['choices']):
        rows,dev=stats(test,0,m,d)
        R.extend(rows)
        for key,value in dev.items():H[LABEL[m['ref']],key]=[value for _ in REPS]
    brief=summarize(test,R*len(REPS),H)
    assert len(brief)==22
    print('passed synthetic test',len(info.ids),info.F.shape,info.groups,len(wins),len(r),flush=True)
if __name__=='__main__':run()
