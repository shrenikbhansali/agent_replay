"""Doses of real changes in a new cohort. Nested random allocations among live unrelated records."""
from cl_delta import *
from cl_address import inspect_prompt
DOSES=[4,16,64,256,1024,2304,-64,-256]
def book(ds,seed):
    ref=stream(ds,seed,'other',B)
    pool={x[0]:x for x in data(ds,seed,'new','train')}
    rng=roll(ds,seed,'new','worlds')
    new={}
    for i,q in enumerate(ref):
        if i%(2*B)>=B:continue
        original,b,uid,role,view=q
        x=pool[uid]
        assert b==default(x)
        w=worlds(x,rng)
        assert original==prompt(x,role,w[view])
        if role=='live'and view=='other':
            z=x[3]
            assert w['listed']!=w['other']
            new[i]=dict(change=prompt(x,role,w['change']),value=act(x,role,w['change']),
                        listed=prompt(x,role,w['listed']),topic=x[2]['labels'][z],service=x[2]['group'])
    priority=list(new)
    assert len(new)==N*6
    roll(ds,seed,'sparse').shuffle(priority)
    return ref,new,priority
def assign(ds,seed,dose,prepared=None):
    assert dose in DOSES+[0]
    ref,new,priority=prepared or book(ds,seed)
    table=ref.copy();rows=priority[:abs(dose)];cnt=Counter();levels=Counter()
    view='change' if dose>0 else 'listed'
    for i in rows:
        original,b,uid,role,old=ref[i]
        record=new[i]
        y=record['value']if dose>0 else b
        assert (b!=y)==(dose>0)
        table[i]=(record[view],y,uid,role,view)
        cnt[record['topic']]+=1;levels[record['service']]+=1
    return table,dict(priority=fp(priority),selected=rows,used=dict(cnt),received=dict(levels),dose=dose)
def check(ds,seed):
    ref,new,order=prepared=book(ds,seed)
    for dose in DOSES:
        rows,info=assign(ds,seed,dose,prepared)
        n=0
        for x,y in zip(rows,ref):
            if x==y:continue
            assert x[2:4]==y[2:4] and x[3]=='live'
            assert (x[1]!=y[1])==(dose>0)
            p,k,a,s=inspect_prompt(x[0]);p0,k0,a0,s0=inspect_prompt(y[0])
            assert p==p0 and s==s0 and len(set(k)&set(k0))==3
            assert sum(i!=j for i,j in zip(k,k0))==1
            j=next(t for t in range(4) if k[t]!=k0[t])
            assert a[j]==x[1] and all(a[t]==a0[t]for t in range(4)if j!=t)
            n+=1
        assert n==abs(dose) and info['selected']==order[:n]
        if dose<0:
            correct,check=assign(ds,seed,-dose,prepared)
            assert info['selected']==check['selected']
            assert all(sum(a!=b for a,b in zip(x[0],y[0]))==int(x!=y)for x,y in zip(rows,correct))
        print(ds,seed,dose,len(info['used']),len(info['received']),fp(rows))
if __name__=='__main__':
    for ds in DSETS:
        for seed in SEEDS:check(ds,seed)
    print('checked sparse allocations 48')

