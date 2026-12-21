"""Decisions over nested constraints on the same 81 or 1,944 inputs."""
import argparse,itertools
from functools import lru_cache
import numpy as np
from cl_interface_report import audit,oldread,PERMS,score,expected,public,truth,which,H,V,HIST,TABLE,SEEDS,save,DEST,position
from cl_offset_oracle import optimum
POLICY=('direct','count','per_orbit','rotate','display','permutation','entry')
CYC=[(np.arange(3)+r)%3 for r in range(3)]
ALL=list(itertools.permutations(range(3)))
@lru_cache(None)
def partition(name):
    # Each block permits a finite list of distinct answer strings, given below.
    found=[];seen=set()
    for idx,row in enumerate(TABLE):
        if idx in seen:continue
        if name=='entry':ix=np.arange(81)
        else:
            group=ALL if name=='permutation'else CYC
            ix=np.unique(position(np.asarray(group)[:,row]))
        assert not seen.intersection(ix)
        seen.update(ix)
        choices=TABLE[ix].T
        if name=='per_orbit':
            assert len(ix)==3
            choices=np.array(ALL)
        elif name=='rotate':
            assert len(ix)==3
            choices=(TABLE[ix,0][None,:]+np.arange(3)[:,None])%3
        choices=np.unique(choices,axis=0)
        assert np.all((TABLE[ix].T[:,None,:]==choices[None,:,:]).all(-1).sum(1)==1)
        found.append((ix,choices))
    assert len(seen)==81
    return found
def check(z,col):
    n=len(z)
    y=TABLE.T[col]
    true=np.take_along_axis(z,y[:,:,None],axis=2)
    win=true-np.where(y[:,:,None]==np.arange(3),-np.inf,z)
    gap=dict(direct=win.min((1,2)),count=optimum(z,y)[0])
    for name in POLICY[2:]:
        margin=np.full(n,np.inf)
        for ix,t in partition(name):
            vals=z[:,ix[None,:],t].sum(-1)
            selected=(y[:,ix,None]==t.T[None,:,:]).all(1)
            match=vals[selected]
            assert len(match)==n
            best=np.where(selected,-np.inf,vals).max(1)
            margin=np.minimum(margin,match-best)
        gap[name]=margin
    assert set(gap)==set(POLICY)
    for j,k in zip(POLICY,POLICY[1:]):
        assert np.all((gap[j]<=0)|(gap[k]>0)),(j,k)
        assert np.all((gap[j]<0)|(gap[k]>=0)),(j,k,'tie')
    return np.stack([gap[k]for k in POLICY],1)
def verify():
    from scipy.optimize import linear_sum_assignment
    r=np.random.default_rng(192)
    z=r.normal(size=(100,81,3))
    col=r.integers(4,size=len(z))
    goal=TABLE.T[col]
    z[0]=0;z[1]=np.eye(3)[goal[1]]+np.array([400.,0.,-120.])
    z[2]=np.eye(3)[goal[2]]
    # Stronger check of the assignment identity against an independent solver.
    gaps=check(z,col)
    assert (gaps[0]==0).all()and gaps[1,0]<0 and (gaps[1,1:]>0).all()and (gaps[2]>0).all()
    for x,y,g in zip(z,goal,gaps[:,1]):
        right=(y[:,None]==np.arange(3))
        base=x[np.arange(V),y].sum()
        for v in [g-.01,g,g+.01]:
            test=np.repeat(x+v*(~right),27,axis=1)
            ii,jj=linear_sum_assignment(-test)
            value=test[ii,jj].sum()
            assert (value>base+1e-6)==(v>g)
            assert abs(value-base)<1e-6 or v>g
    print('passed 300 balanced assignment comparisons',flush=True)

def audit_one(m,s,h):
    obs,meta,cost,prior=audit(m,s,h)
    q=public(s,'test');original=prior['B_active']
    a=oldread(m,s,h,'warm')[0]['B_active']
    assert cost['changed']==0 and cost['max_reload']==0
    col,y=expected(s,h,'B','other')
    assert np.array_equal(which(q)[np.arange(H),col],truth(s,h,'test'))
    init=(a.argmax(2)==TABLE.T[col]).all(1)
    logs=[];gold=[];gaps=[];scores=[]
    for j,p in enumerate(PERMS):
        z=obs['test_'+str(j)].reshape(H,V,3).astype(float)
        choice=np.argsort(p)[col]
        goals=TABLE.T[choice]
        assert np.array_equal(TABLE[:,np.argsort(p)].T[col],goals)
        if j==0:assert np.array_equal(original,z)
        logs.append(z);gold.append(goals)
        gaps.append(check(z,choice))
        # raw scores mapped into the first menu's order
        vals=np.stack([z[:,np.arange(V),TABLE[:,k]].sum(-1)for k in range(4)],1)[:,np.argsort(p)]
        scores.append(vals)
    one=score(original)
    assert np.array_equal(scores[0].argmax(1),one['fit81'].argmax(1))
    few={k:one[k].argmax(1)==col for k in ['inv3','one_at_a_time','corr3','fit81']}
    out={}
    for n in (1,24):
        reps=np.concatenate(logs[:n],axis=1);target=np.concatenate(gold[:n],axis=1)
        first=np.stack(gaps[:n]).min(0)
        offset=optimum(reps,target)[0]
        vals=np.sum(scores[:n],0)
        margin=vals[np.arange(H),col]-np.where(col[:,None]==np.arange(4),-np.inf,vals).max(1)
        assert np.all((offset<=0)|(first[:,1]>0))
        assert np.all((first[:,-1]<=0)|(margin>0))
        if n==1:assert np.allclose(margin,first[:,-1])and np.allclose(offset,first[:,1])
        stale=(reps.argmax(2)==y[:,None]).all(1)
        stats={k:first[:,i]for i,k in enumerate(POLICY)}
        stats.update(shared=offset,same_entry=margin)
        rates={k:v>0 for k,v in stats.items()}
        rates.update({k+'_ties':v==0 for k,v in stats.items()})
        rates.update(few)
        rates['stale']=stale
        rates['initial']=init
        rates['entry_adv']=rates['same_entry']&~rates['per_orbit']
        rates['fits_adv']=few['inv3']&~rates['per_orbit']
        rates['decoded']=vals.argmax(1)==col
        rates['greedy']=(reps.argmax(2)==target).all(1)
        out[n]=rates
    return out
def run(m):
    results=[];raw=[]
    for s in SEEDS:
        group=[audit_one(m,s,h)for h in HIST]
        for n in (1,24):
            items=[r[n]for r in group]
            strict=np.stack([v['initial']&v['stale']for v in items]).all(0)
            print(m,s,n,'strict',strict.sum(),flush=True)
            for h,r in enumerate(items):
                row=dict(model=m,orders=n,seed=s,h=h)
                for j in range(H):raw.append(dict(**row,idx=j,strict=int(strict[j]),**{k:int(t[j])for k,t in r.items()}))
                for key,mask in [('all',np.ones(H,bool)),('strict',strict)]:
                    if mask.any():results.append(dict(**row,subset=key,n=int(mask.sum()),**{k:v[mask].mean()for k,v in r.items()}))
    dest=DEST/('nested_'+m)
    save(dest/'requests.csv',raw)
    save(dest/'agents.csv',results)
    columns=list(results[0])[6:]
    def summarize(keys):
        pick=lambda row:tuple(row[k]for k in keys)
        for names,lines in itertools.groupby(sorted(results,key=pick),pick):
            rows=list(lines);n=sum(r['n']for r in rows)
            yield dict(**dict(zip(keys,names)),n=n,**{k:sum(r['n']*r[k]for r in rows)/n for k in columns})
    save(dest/'split.csv',list(summarize(('model','orders','seed','subset'))))
    rows=list(summarize(('model','orders','subset')))
    save(dest/'pooled.csv',rows)
    for r in rows:print(m,r['orders'],r['subset'],*[round(r[k]*100,2)for k in (*POLICY,'same_entry','shared','inv3','entry_adv')],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('models',nargs='*')
    args=p.parse_args()
    verify()
    for m in args.models:run(m)
