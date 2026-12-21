"""Experiments 234+. Policy and evaluator kept separate. All flow arrays are unconditional."""
import numpy as np
from lesson_flow import topology,flat,additive,price,order_flow,optimize,survival,margins,expected,exposure
from skill_folds import ROOT,DST,SEEDS,read_traces,source,rooms,partition,rank,memory,table,prior,T,L,dumpcsv,new_target,names
import sys

def sigmoid(x):return 1./(1.+np.exp(-x))
def demand(t):
    return (np.arange(T)!=t.ix)*1./(T-1)
def actionset(t,z,seed,n=5):return rank(t,z,seed)[:n]

def plan(t,z,p,seed,n=5):
    """Compute prices without access to game replies, future requests, scene, or episode id."""
    actions=actionset(t,z,seed,n)
    n=len(actions)
    masks,bit,member,d,s,a,tt=topology(n)
    g=t.ix
    q=p[:,[t.types[v]for v in actions]]
    # miss[h,S] is probability of no observation of h in S under an independent prior.
    miss=np.prod(np.where(member[None,:,:],1-q[:,None,:],1.),axis=2)
    w=demand(t)
    v1=1.-w@miss
    # Probability of success for a second request with a single try after using recorded evidence.
    full=p[:,t.types]
    rest=sorted(set(range(len(t.types)))-set(actions))
    outside=full[:,rest].max(1,initial=0.)
    best=np.maximum(outside[:,None],np.where(~member[None,:,:],q[:,None,:],0.).max(2))
    v2=1.-w@(miss*(1.-best))
    def reward(v):
        u=np.zeros_like(flat(n))
        u[s,a]=miss[g,s]*(v[tt]-v[s])
        return u
    return actions,dict(recall=reward(v1),success=reward(v2),density=additive(q[g],w@q))
def compile_prices(n,prices):
    plans=dict(uniform=flat(n),greedy=order_flow([range(n)]),reverse=order_flow([range(n-1,-1,-1)]))
    for a,p in prices.items():
        plans[a]=optimize(p)
        if a!='density':plans['anti_'+a]=optimize(-p)
    return plans

def evaluate(room,actions,z,seed):
    """Values for all possible stopping sets. No values passed to the policy."""
    t=room.task
    masks,bit,member,depth,s,a,tt=topology(len(actions))
    x=np.zeros((T,len(t.types)),bool)
    for i,o in enumerate(room._answers):x[list(o),i]=True
    useful=x.any(1)&(np.arange(T)!=t.ix)
    assert np.sum(useful)>0
    mask=x[:,actions].astype(int)@bit
    covered=(mask[:,None]&masks)!=0
    hit=int(mask[t.ix])
    solved=covered[t.ix]
    # Every estimated unseen-location tie is resolved once by the same public shuffling rule.
    from skill_search import shuffled
    perm=list(shuffled(t,seed))
    sel=np.zeros((len(masks),len(perm)),bool)
    sel[:,actions]=member
    best_actions=z[:,t.types][:,perm]
    cand=np.where(~sel[:,perm],best_actions[:,None,:],-np.inf)
    j=np.array(perm)[np.argmax(cand,axis=2)]
    fallback=x[np.arange(T)[:,None],j]
    succ=covered|fallback
    def count(sel):
        return covered[sel].mean(0),succ[sel].mean(0)
    c,h=count(useful)
    held=useful&np.array([new_target(w,seed)for w in names])
    stats=dict(recall=c,success=h,distinct=covered[useful].sum(0))
    if held.any():
        r2,h2=count(held)
        stats.update(heldrec=r2,heldsuccess=h2)
    values={k:(float(v[0]),price(solved,v))for k,v in stats.items()}
    return hit,values,int(useful.sum()),int(held.sum())
def gain(f,u):return u[0]+expected(f,u[1])
def one(room,z,p,seed,n=5):
    t=room.task
    actions,ps=plan(t,z,p,seed,n)
    n=len(actions)
    plans=compile_prices(n,ps)
    hit,values,demandsize,held=evaluate(room,actions,z,seed)
    plans.update({'oracle_'+k:optimize(values[k][1])for k in ('recall','success')})
    surv=survival(flat(n),hit)
    out=[]
    for algo,f in plans.items():
        prob=survival(f,hit)
        if algo not in ('greedy','reverse'):
            assert np.allclose(prob,surv,atol=1e-11,rtol=0)
            assert np.max(abs(margins(f)-margins(flat(n))))<1e-10
        reward={k:gain(f,v)for k,v in values.items()}
        out.append(dict(seed=seed,index=room.index,scene=room.scene,arm=algo,n=n,heldn=held,demand=demandsize,
             win=1.-prob[-1],first=1.-prob[1],calls=prob[:-1].sum(),err=np.max(abs(prob-surv)),recall=reward['recall'],
             success=reward['success'],distinct=reward['distinct'],heldrec=reward.get('heldrec',np.nan),
             heldsuccess=reward.get('heldsuccess',np.nan)))
    rr={r['arm']:r for r in out}
    for k in ['success','recall']:
        assert abs(rr['oracle_'+k][k]-max(v[k]for v in out if v['arm']not in ('greedy','reverse')))<1e-10
    return out

METRICS=['win','first','calls','recall','success','distinct','heldrec','heldsuccess']
def summarize(out,prefix,metrics=METRICS):
    from skill_fits_report import avg
    cells={}
    for row in out:
        code=row['arm'],row['scene']
        cells.setdefault(code,[]).append([row[k]for k in metrics])
    scenes=sorted({a[1]for a in cells})
    folds={r['scene']:r['seed']for r in out}
    ids=np.array([folds[s]for s in scenes])
    data={a:np.stack([avg(cells[a,b])for b in scenes])for a in dict.fromkeys(v[0]for v in cells)}
    w=np.random.default_rng(234).multinomial(len(scenes),[1./len(scenes)]*len(scenes),size=5000)
    base=data['uniform']
    table=[]
    print('scene macro',' '.join(metrics))
    for a,x in data.items():
        print(a,' '.join(f'{v:.5f}'for v in avg(x)))
        ci=np.nanquantile(avg(x-base,w),[.025,.975],axis=0)
        for i,k in enumerate(metrics):
            entry=dict(arm=a,metric=k,n=int(np.isfinite(x[:,i]).sum()),mean=avg(x)[i],
                delta=avg(x-base)[i],lo=ci[0,i],hi=ci[1,i])
            for f in np.unique(ids):
                entry[f'fold{f}']=avg((x-base)[ids==f])[i]
            table.append(entry)
    dumpcsv(DST/(prefix+'_summary.csv'),table)
    dumpcsv(DST/(prefix+'_games.csv'),out)
def run(n=5):
    U=rooms()[512:]
    out=[]
    for s in SEEDS:
        tr,te=partition(U,s)
        source_ep=read_traces(source(s,'olmo7'))
        z=table(*memory(source_ep))
        assert len(tr)==len(source_ep)
        for room in te:
            out.extend(one(room,z,sigmoid(z),s,n))
        print('fold',s,len(te),'total',len(out),flush=True)
    print('max deviation',max(r['err']for r in out if r['arm']not in ('greedy','reverse')))
    summarize(out,f'rooms234_{n}')
if __name__=='__main__':run(int(sys.argv[1])if len(sys.argv)>1 else 5)
