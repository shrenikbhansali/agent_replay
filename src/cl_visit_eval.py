"""Blind agent policies with and without the public multiset of possible customer profiles."""
from cl_visit import *
from cl_calls_memory import extract
from roster_policy import Roster,scores,by_cycles,force,optimum
from scipy.optimize import linear_sum_assignment
import argparse,csv,time
ALL=(1<<B)-1
def load_score(m,s,h,k,pub):
    src=folder(m,s,h,k)
    d=loads(src/'complete.json')
    assert d['scores']==sha(src/'scores.npy') and d['probes']==sha(pick(s,'probes'))
    assert (m,s,h,k)==tuple(d[z]for z in ('model','seed','h','stage'))
    raw=np.load(src/'scores.npy',allow_pickle=False)
    programs,obs=extract(pub['schema'],fetch(s,'probes'),raw)
    w,parts=scores({t:pub['schema'][t]for t in BASE},pub['roster'],pub['names'],obs)
    assert w.shape==(20,20) and np.isfinite(w).all()
    assert np.allclose(by_cycles(w)[0],force(w),rtol=0,atol=1e-8)
    return w,parts,obs,programs

def replan(w,people,left):
    """One forced assignment per remaining profile. Parallelize independent service records."""
    # Conditional on earlier successful visits. For any earlier feedback transcript the current
    # state is exactly the templates still unassigned. No feedback about this caller is used here.
    n,b=people.shape
    assert (n,b)==left.shape and w.shape==(b,b)
    planned=np.full((n,b,b),-np.inf)
    bit=1<<np.arange(b,dtype=np.int32)
    ii=np.arange(n)
    for v in range(b):
        i=people[:,v:]
        j=np.nonzero(left[:,v,None]&bit[None])[1].reshape(n,-1)
        g=w[i[:,:,None],j[:,None,:]]
        k=g.shape[1]
        # Maximum-weight bipartite matching gives the best decision conditional on available evidence.
        p=np.stack([linear_sum_assignment(sub,maximize=True)[1]for sub in g])
        mx=g[ii[:,None],np.arange(k),p]
        edge=mx[:,:,None]-g[ii[:,None,None],np.arange(k)[None,:,None],p[:,None,:]]
        dist=edge.copy()
        for t in range(k):
            dist=np.minimum(dist,dist[:,:,t,None]+dist[:,None,t,:])
        assert dist.min()>-np.inf and dist[:,np.arange(k),np.arange(k)].min()>-1e-8
        forced=mx.sum(1)[:,None]-edge[:,0,:]-dist[:,:,0]
        planned[ii[:,None],v,j[ii[:,None],p]]=forced
        assert np.allclose(planned[:,v].max(1),mx.sum(1),rtol=0,atol=1e-8)
        # Cross-check against a second, directly constrained assignment solver on one arrival.
        assert np.allclose(planned[0,v,j[0]],force(g[0]),rtol=0,atol=1e-8)
    return planned

def sequences(s,h,pub):
    sched=list(schedules(s))
    people=np.vstack([p for _,_,p in sched])
    queries=np.repeat(np.array([i for _,i,_ in sched]),REPEATS,0)
    gold=assignment(s,h)[people]
    # Oracle-equivalent state only after each completed visit. Independently verify removal
    # using the first unresolved person and 64 bits in the sequential agent below.
    left=[np.full(len(people),ALL,dtype=np.int32)]
    masks=np.array(pub['equiv'],dtype=np.int32)
    for actual in gold.T:
        w=left[-1]&masks[actual]
        assert np.all(w>0)
        left.append(left[-1]^(w&-w))
    assert np.all(left[-1]==0)
    return people,queries,gold,np.stack(left[:-1],1)
def stats(err,first,turns,full,fields,decrease):
    assert np.all((turns>=0)&(turns<=64))
    return dict(mistakes=err,first=first,flawless=(err==0),turns=turns,exact=full,services=fields,
              drop=decrease)
def linked(pub,seq,rating=None,modal=False,frozen=False):
    """Simulate all visits simultaneously, using the state each would have upon arrival."""
    people,queries,actual,masks=seq
    answer=enc(pub['parts'],B)
    ix=pub['index']
    all_bits=(1<<np.arange(B,dtype=np.int32))
    expected=actual.reshape(-1);keep=masks.reshape(-1).copy()
    if frozen:keep[:]=ALL
    qids=np.repeat(queries,B,0)
    n=len(keep);aa=np.arange(n)
    true_set=np.array(pub['equiv'],dtype=np.int32)[expected]
    turn=np.where((keep&~true_set)==0,0,65)
    errors=np.zeros(n,np.int32);regret=np.zeros(n)
    if modal:
        def select(ex):
            z=ex&keep[:,None]
            # At most 20 bits in any profile set. Smaller tables stay in cache.
            count=LOOK[z&1023]+LOOK[z>>10]
            assert count.max()<=B
            return (count-32*((keep[:,None]&all_bits)==0)).argmax(1)
        # The modal comparator has no estimate before seeing a particular request.
        top=np.zeros(n,dtype=int)
    else:
        values=rating.reshape(n,B)
        def select(ex):
            return np.where((keep[:,None]&all_bits)!=0,values,-np.inf).argmax(1)
        top=select(None)
        bound=values[aa,top]
    if modal:
        exact=np.full(n,-1.)
        services=np.full(n,-1.)
    else:
        exact=(all_bits[top]&true_set)>0
        services=(ix[top]==ix[expected]).mean(1)
    picks=[];receipts=[]
    for t in range(64):
        ex=answer[qids[:,t]]
        if modal:top=select(ex)
        proposed=ex[aa,top]
        good=(proposed&all_bits[expected])!=0
        if not t:first=good
        # The runner receives only 'good'. The possible set is policy-internal.
        keep&=np.where(good,proposed,~proposed)
        errors+=~good
        assert np.all((keep&true_set)!=0)
        turn=np.where(((keep&~true_set)==0)&(turn==65),t+1,turn)
        picks.append(top.copy());receipts.append(good)
        if not modal:
            changed=np.flatnonzero(~good)
            if len(changed):
                z=np.where((keep[changed,None]&all_bits)!=0,values[changed],-np.inf)
                top=top.copy()
                top[changed]=z.argmax(1)
                new=values[changed,top[changed]]
                assert np.all(new<=bound[changed]+1e-9)
                regret[changed]+=bound[changed]-new
                bound[changed]=new
    assert np.all(keep==(true_set&(ALL if frozen else masks.reshape(-1))))
    assert np.array_equal(errors,64-np.array(receipts).sum(0))
    out=stats(errors,first,turn,exact,services,regret)
    return {k:t.reshape(actual.shape)for k,t in out.items()},np.stack(picks[:],1)[:B]

LOOK=np.array([i.bit_count()for i in range(1024)],dtype=np.int16)

def local(pub,seq,program=None,s=0):
    people,queries,actual,masks=seq
    ids=people.reshape(-1);qids=np.repeat(queries,B,0)
    n=len(ids);aa=np.arange(n)
    errors=np.zeros(n,np.int32);turn=np.zeros(n,np.int32)
    first=np.zeros(n,bool)
    hits=np.zeros(n,int)
    y=pub['index'][actual.reshape(-1)]
    rng=np.random.default_rng(s+20800)
    for a,kind in enumerate(BASE):
        ix=np.flatnonzero(pub['key']==a)
        positions=np.nonzero(pub['key'][qids]==a)[1].reshape(n,16)
        order=np.searchsorted(ix,np.take_along_axis(qids,positions,1))
        assert np.all(ix[order]==np.take_along_axis(qids,positions,1))
        count=len(pub['grid'][a]);bits=(1<<np.arange(count,dtype=np.int32))
        expected=bits[y[:,a]]
        parts0=[pub['local'][i]for i in ix]
        answer=enc(parts0,count)
        if program is None:rank=rng.random((n,count)).argsort(1)
        else:rank=np.array([program['order'][kind][name]for name in pub['names']])[ids]
        assert np.all(np.sort(rank,axis=1)==np.arange(count))
        keep=np.ones(n,np.int32)*(2**count-1)
        top=rank[:,0]
        hits+=top==y[:,a]
        flag=np.full(n,65)
        for j in range(16):
            pred=answer[order[:,j],top]
            seen=(pred&expected)!=0
            if j==0:first|=seen&(positions[:,0]==0)
            keep&=np.where(seen,pred,~pred)
            errors+=~seen
            flag=np.where((keep==expected)&(flag==65),positions[:,j]+1,flag)
            top=rank[aa,((bits[rank]&keep[:,None])>0).argmax(1)]
        assert np.all(keep==expected)
        turn=np.maximum(turn,flag)
    out=stats(errors,first,turn,hits==4,hits/4,np.zeros(n))
    return {k:t.reshape(actual.shape)for k,t in out.items()}

def runtime(pub,seq,obs,chosen,comparison):
    """Independent sequential execution. No current or future profile is passed to the agent."""
    people,queries,actual,masks=seq
    sim=Roster({k:pub['schema'][k]for k in BASE},pub['roster'],pub['names'],obs)
    for u,order in enumerate(people[0]):
        name=pub['names'][order]
        sim.begin(name)
        correct=pub['roster'][actual[0,u]]
        errs=0
        turn=0 if sim.resolved()else 65
        for t,j in enumerate(queries[0]):
            q=pub['queries'][j]
            proposed=sim.propose(q)
            reference=call(q,pub['schema'],pub['roster'][chosen[u,t]][q['tool']])
            assert proposed==reference and execute(q,pub['schema'],compact(proposed))==proposed
            target=call(q,pub['schema'],correct[q['tool']])
            ok=proposed==target
            sim.observe(ok)
            errs+=int(not ok)
            if sim.resolved():turn=min(turn,t+1)
        sim.close()
        assert sim.bindings[name]==correct and errs==comparison['mistakes'][0,u]and turn==comparison['turns'][0,u]
        for q in pub['queries']:
            assert sim.recall(name,q)==call(q,pub['schema'],correct[q['tool']])
    assert not sim.people and len(sim.bindings)==B
    assert abs(sum(sim.losses)-comparison['drop'][0].sum())<1e-7

def common(s,h,pub,seq):
    prior=PANEL/'prior'
    checks=loads(prior/'manifest.json')
    assert checks['output']['runs']==sha(prior/'runs.csv')
    assert checks['sources']['cl_visit.py']==sha(ROOT/'src/cl_visit.py')
    with (prior/'runs.csv').open()as f:rows=[r for r in csv.DictReader(f)if int(r['seed'])==s and int(r['h'])==h]
    assert np.array_equal(np.array([int(v['user'])for v in rows]).reshape(-1,B),seq[0])
    def base(k):
        return np.array([int(r[k])for r in rows]).reshape(-1,B)
    with (prior/'prior.csv').open()as f:anon=[float(r['optimum'])for r in csv.DictReader(f)if int(r['seed'])==s]
    assert len(anon)==ORDERS
    ref=np.full_like(seq[0],-1)
    opt=stats(base('mistakes'),base('first'),base('turns'),ref,ref,ref*0)
    population=linked(pub,seq,modal=True)[0]
    random=local(pub,seq,s=s)
    return np.mean(anon),dict(oracle_policy=opt,modal=population,uniform=random)

def analyze(m,s,h,k,pub,seq):
    w,parts,obs,programs=load_score(m,s,h,k,pub)
    users,queries,actual,masks=seq
    n=len(users)
    before=by_cycles(w)
    initial=before.max()
    truth=assignment(s,h)
    gap=initial-w[np.arange(B),truth].sum()
    if gap<0:assert gap>=-1e-9
    ranking=replan(w,users,masks)
    # Summed decreases include only rejected proposals. Accepted proposals preserve the best score.
    result,picks=linked(pub,seq,rating=ranking)
    assert np.allclose(result['drop'].sum(1),gap,atol=1e-7,rtol=0)
    runtime(pub,seq,obs,picks,result)
    out={'matching':result}
    for method,rating,frozen in [('fixed_match',before,True),('joint_raw',w,False),
              ('joint_center',w-w.mean(0),False),('fixed_center',w-w.mean(0),True)]:
        out[method]=linked(pub,seq,rating=rating[users],frozen=frozen)[0]
    for method in ('raw','center'):out[method]=local(pub,seq,programs[method])
    for key in ('mistakes','turns','exact','services','first'):
        assert np.all(out['matching'][key][:,0]==out['fixed_match'][key][:,0])
    refs=stats(np.zeros_like(actual),np.ones_like(actual),np.zeros_like(actual),np.ones_like(actual),
               np.ones_like(actual),np.zeros_like(actual))
    out['stored']=refs
    return out

def tests():
    r=np.random.default_rng(208)
    for n in (2,3,4,7,9,18,20):
        w=r.integers(-300,300,(n,n))
        if n>5:w[:,1]=w[:,0]
        base=by_cycles(w)
        u=r.integers(-50,50,(n,1));v=r.integers(-50,50,(1,n))
        assert np.array_equal(base+u.sum()+v.sum(),by_cycles(w+u+v))
        for i in range(n):
            assert np.array_equal(base[i],force(np.roll(w,-i,axis=0)))
        if n<=5:
            from itertools import permutations
            for i in range(n):
                for j in range(n):
                    assert max(sum(w[t,z]for t,z in enumerate(p))for p in permutations(range(n))if p[i]==j)==base[i,j]
    print('verified matching, offsets and ties for seven panel sizes',flush=True)

def collect(m,seeds,stages,label):
    started=time.monotonic()
    dest=PANEL/(m+label);dest.mkdir(parents=True,exist_ok=True)
    logs=defaultdict(list);manifest={}
    for s in seeds:
        pub=public(s)
        for h in (0,1):
            seq=sequences(s,h,pub)
            prior,reference=common(s,h,pub,seq)
            for k in stages:
                av=analyze(m,s,h,k,pub,seq)
                run=folder(m,s,h,k)
                manifest[run.name]=sha(run/'complete.json')
                info=dict(model=m,seed=s,h=h,stage=k)
                # Compare updating vs keeping the joint score table fixed for every visit.
                for selected,anchor in [('matching','fixed_match'),('joint_center','fixed_center')]:
                    a,b=av[selected],av[anchor]
                    for order in range(B):
                        delta=a['mistakes'][:,order]-b['mistakes'][:,order]
                        xp=a['exact'][:,order].astype(int)-b['exact'][:,order].astype(int)
                        logs['cascades'].append(dict(**info,method=selected,visit=order,
                            change=delta.mean(),worse=(delta>0).mean(),better=(delta<0).mean(),
                            broken=(xp<0).mean(),repaired=(xp>0).mean()))
                for method,d in {**av,**reference}.items():
                    t={a:np.mean(v)for a,v in d.items()}
                    mistake=t['mistakes']
                    extra=dict(prior=prior,saved=prior-mistake,sampled=reference['oracle_policy']['mistakes'].mean()-mistake,
                            vs_center=av['center']['mistakes'].mean()-mistake,
                            vs_raw=av['joint_raw']['mistakes'].mean()-mistake,vs_local=av['joint_center']['mistakes'].mean()-mistake)
                    logs['agents'].append(dict(**info,method=method,**t,**extra))
                    for a in range(B):
                        by_person={key:v[:,a].mean()for key,v in d.items()}
                        logs['chronology'].append(dict(**info,method=method,visit=a,**by_person))
                    for a in range(ORDERS):
                        idx=slice(a*REPEATS,(a+1)*REPEATS)
                        item={key:v[idx].mean()for key,v in d.items()}
                        logs['schedules'].append(dict(**info,method=method,layout=a,**item))
                print('verified',s,h,k,round(time.monotonic()-started,2),flush=True)
    terms='mistakes first flawless turns exact services drop'.split()
    for key,table,group,measures in [
       ('total','agents',['model','stage','method'],[*terms,'prior','saved','sampled','vs_center','vs_raw','vs_local']),
       ('order','chronology',['model','stage','method','visit'],terms),
       ('effects','cascades',['model','stage','method'],['change','worse','better','broken','repaired'])]:
        rows=list(grouped(logs[table],group+['seed'],measures))
        logs[key+'_splits']=rows
        logs[key+'_mean']=list(grouped(rows,group,measures,True))
        if table=='agents':
            for r in logs[key+'_mean']:
                matches=[v for v in rows if all(v[name]==r[name]for name in group)]
                assert len(matches)==len(seeds)
                for term in ('saved','sampled','vs_center','vs_raw','vs_local'):
                    r[term+'_positive']=sum(v[term]>1e-8 for v in matches)
    for key,z in logs.items():save(dest/(key+'.csv'),z)
    sources={p.name:sha(p)for p in [ROOT/'src'/v for v in ['cl_visit.py','roster_policy.py','cl_visit_eval.py',
      'cl_calls_memory.py','cl_calls.py','cl_blind.py','cl_visit_dp.cpp','cl_visit_prior.py']]}
    record=dict(runs=manifest,sources=sources,outputs={k:sha(dest/(k+'.csv'))for k in logs},plan=sha(ROOT/'notes/208_joint_pre.md'),
                prior=sha(PANEL/'prior/manifest.json'))
    (dest/'manifest.json').write_text(json.dumps(record,indent=2))
    for r in logs['total_mean']:
        if r['stage']=='shuffle' or r['method']=='matching':
            print(r['stage'],r['method'],*(round(r[t],4)for t in 'mistakes saved exact services flawless'.split()))
    print('verified episodes',m,len(manifest),ORDERS*REPEATS*B*len(logs['agents']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=('olmo1','olmo7','olmo1full','olmo7full'))
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--stages',nargs='+',choices=MEASURE,default=MEASURE)
    p.add_argument('--label',default='')
    a=p.parse_args()
    assert a.label or (tuple(a.seeds)==SEEDS and tuple(a.stages)==MEASURE)
    tests()
    collect(a.model,a.seeds,a.stages,a.label)

