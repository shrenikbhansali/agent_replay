"""Fit the memory using only the registry, public questions and current full-call log likelihoods."""
import numpy as np
from cl_calls import *
from profile_memory import Memory,compile_policy,combinations_for,METHODS

def extract(schema,probes,x):
    service={v['fields'][0]:k for k,v in schema.items()if k in BASE}
    observations=[];off=0
    for q in probes:
        k=service[q['key']]
        assert q['tool']==k and not q['override']
        n=len(combinations_for(schema[k]))
        piece=x[off:off+n];off+=n
        assert np.all(piece[:,1]==np.round(piece[:,1]))
        observations.append(dict(customer=q['name'],menu=q['item'],service=k,logp=piece[:,0].astype(float).tolist(),
                                 length=piece[:,1].astype(int).tolist()))
    assert off==len(x)
    public={k:schema[k]for k in BASE}
    rules={m:compile_policy(public,observations,m)for m in METHODS}
    return rules,observations

def episodes(rows,target,rankings,indices,uniform):
    """Vectorized across presentation orders. The policy sees only its own proposals and acceptance bits."""
    nturns=len(rows)
    times=np.arange(nturns)
    assert indices.shape[1]==nturns
    for ix in indices:assert np.array_equal(np.sort(ix),times)
    reps=len(indices)
    choices=np.asarray(target['options'])
    # eq[j,i,k] tests whether i and k induce the same visible setting after these overrides
    eq=[]
    for q in rows:
        keep=[k for k,field in enumerate(target['fields'])if field not in q['override']]
        eq.append(np.all(choices[:,None,keep]==choices[None,:,keep],axis=-1))
    eq=np.array(eq);configs=eq.shape[1]
    draws=np.arange(reps)
    summary={}
    for method in ('center','fixed','raw','uniform','stored'):
        if method=='uniform':perms=uniform
        elif method=='stored':perms=np.full((reps,1),target['idx'])
        else:perms=np.tile(rankings['center'if method=='fixed'else method],(reps,1))
        live=np.ones((reps,configs),bool)
        first=[];mistakes=[];edits=[];identified=np.full(reps,nturns+1)
        chosen=perms[:,0]
        for t in times:
            # target['idx'] appears only on the environment side of the one-bit interface
            agree=eq[indices[:,t],chosen]
            ok=agree[:,target['idx']]
            if t==0:first=ok
            mistakes.append(~ok)
            if method not in ('fixed','stored'):
                live&=agree==ok[:,None]
                identified=np.where((live.sum(1)==1)&(identified>nturns),t+1,identified)
                assert live[draws,target['idx']].all()
            best=perms[draws,live[draws[:,None],perms].argmax(1)]
            edits.append(best!=chosen)
            chosen=best
        if method=='stored':identified[:]=0
        total=np.sum(mistakes,0);nleft=live.sum(1)
        if method=='stored':nleft[:]=1
        if method not in ('fixed','stored'):
            assert np.array_equal(total,np.sum(edits,0))and total.max()<=configs-1
        summary[method]=dict(mistakes=total.mean(),first=first.mean(),edits=np.sum(edits,0).mean(),
                remaining=nleft.mean(),identified=(identified<=nturns).mean(),turns=identified.mean())
    return summary

def unit_test():
    s=SEEDS[0]
    schema=fetch(s,'schema');probes=fetch(s,'probes')
    names=sorted({v['name']for v in probes})
    candidates_by_name={(name,k):u%len(combinations_for(schema[k]))for u,name in enumerate(names)for k in BASE}
    demo=[]
    for q in probes:
        for j,a in enumerate(candidates(q,schema)):
            demo.append([(-1000 if j else -2)+(1 if candidates_by_name[q['name'],q['tool']]==j else 0),len(a)])
    rules,_=extract(schema,probes,np.array(demo))
    assert all(rules['center']['order'][k][name][0]==y for (name,k),y in candidates_by_name.items())
    assert all(rules['raw']['order'][k][name][0]==0 for name,k in candidates_by_name)
    test=fetch(s,'test');rng=np.random.default_rng(198);count=0
    for k in BASE:
        settings=combinations_for(schema[k]);width=len(settings)
        user=names[0]
        items=[q for q in test if q['cohort']=='primary'and q['tool']==k and q['name']==user]
        assert len(items)==16
        order=np.vstack([rng.permutation(16)for _ in range(4)])
        uniform=np.vstack([rng.permutation(width)for _ in range(4)])
        for truth in range(width):
            target=dict(options=settings,fields=schema[k]['fields'][1:],idx=truth)
            ranking={v:r['order'][k][user]for v,r in rules.items()}
            fast=episodes(items,target,ranking,order,uniform)
            for method in ('raw','center','uniform','fixed','stored'):
                checks=[]
                for j,ind in enumerate(order):
                    r=json.loads(compact(rules['center'if method not in ('center','raw')else method]))
                    if method=='uniform':r['order'][k][user]=uniform[j].tolist()
                    if method=='stored':r['order'][k][user]=[truth]+[i for i in range(width)if i!=truth]
                    mem=Memory(r);old=mem.live[user,k][0]
                    mistakes=0;edits=0;first=False;found=0 if method=='stored'else 17
                    for t,item in enumerate(ind):
                        q=items[item];args=(user,q['key'],q['item'],q['override'])
                        ans=mem.draft(*args);gold=call(q,schema,settings[truth])
                        assert mem.patch(ans,*args)==ans
                        ok=ans==gold
                        if not t:first=ok
                        mistakes+=int(not ok)
                        if method not in ('fixed','stored'):
                            n=mem.observe(*args,ans,ok)
                            if n==1:found=min(found,t+1)
                            edits+=int(mem.live[user,k][0]!=old)
                            old=mem.live[user,k][0]
                        if t==7:
                            state=json.loads(compact(mem.snapshot()))
                            mem=Memory(r);mem.resume(state)
                    checks.append([mistakes,first,edits,1 if method=='stored'else len(mem.live[user,k]),found<=16,found])
                    count+=1
                assert np.allclose(list(fast[method].values()),np.mean(checks,0)),(k,truth,method,fast[method],checks)
    print('compared',count,'streams with persistent implementation and all possible profiles',flush=True)
if __name__=='__main__':unit_test()
