"""Finite horizon benchmarks for restoring default arguments from binary receipts.

A policy observes a service, item, explicit fields and its own acceptance history.
The population optimum also knows the histogram and the entire future schedule.
All its customer streams start in the same state. No identifiers enter the solver.
"""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import permutations,product
import argparse,random,csv
import numpy as np
from cl_calls import *
from cl_calls_memory import extract
from cl_delta import roll
from cl_delta_report import DEST,save,grouped
from profile_memory import combinations_for

def pop_dp(counts,partitions,trace=False):
    """Minimize summed errors, including the actual multiplicities, no simulation."""
    n=len(counts)
    assert n>0 and len(partitions) and min(counts)>=0 and sum(counts)>0
    weights=[0]*(1<<n)
    for z in range(1,1<<n):
        b=z&-z
        weights[z]=weights[z^b]+counts[b.bit_length()-1]
    root=sum(1<<i for i,c in enumerate(counts)if c)
    for p in partitions:
        assert all(a>0 and a<1<<n for a in p)
        assert sum(p)==(1<<n)-1 and all(not a&b for i,a in enumerate(p)for b in p[:i])
    actions={}
    @lru_cache(None)
    def best(t,state):
        if not state&(state-1)or t==len(partitions):return 0
        choices=(a&state for a in partitions[t]if a&state)
        val,decision=min((weights[state^a]+best(t+1,a)+best(t+1,state^a),a)for a in choices)
        if trace:actions[t,state]=decision
        return val
    loss=best(0,root)
    if trace:
        trials=[]
        for y in range(n):
            if not counts[y]:continue
            state=root
            mistakes=0
            for t,p in enumerate(partitions):
                if not state&(state-1):break
                decision=actions[t,state]
                assert decision in [a&state for a in p]
                success=bool(decision&(1<<y))
                mistakes+=int(not success)
                state=decision if success else state^decision
                assert state&(1<<y)
            trials.append(mistakes*counts[y])
        assert sum(trials)==loss
    best.cache_clear()
    return loss

def simulate(order,answers,choices,truth):
    """Distinct implementation from cl_calls_memory. Vectorize streams and panels."""
    reps=len(order)
    n=len(truth)
    rank=np.array(choices,dtype=np.int16)
    if rank.ndim==2:
        assert rank.shape[0]==n
        rank=np.broadcast_to(rank,(reps,*rank.shape))
    assert rank.ndim==3 and rank.shape[:2]==(reps,n)
    k=rank.shape[2]
    assert (np.sort(rank,axis=2)==np.arange(k)).all()
    truth=np.array(truth).reshape(1,n,1)
    orig=(rank==truth).argmax(2)
    keep=np.ones_like(rank,dtype=bool)
    errors=np.zeros_like(orig);first=None
    for q in order.T:
        # answers[j,i] is a bit mask of settings that would emit the same proposal as i
        pick=np.take_along_axis(rank,keep.argmax(2)[:,:,None],2)
        signals=answers[q[:,None,None],pick]
        receipt=(signals&(1<<truth))!=0
        if first is None:first=receipt[:,:,0]
        errors+=~receipt[:,:,0]
        keep&=((signals&(1<<rank))!=0)==receipt
        assert np.take_along_axis(keep,orig[:,:,None],2).all()
        assert (errors<=orig).all()
    return dict(mistakes=errors.mean(),first=first.mean(),exact=(orig==0).mean(),
                rankloss=orig.mean(),identified=(keep.sum(2)==1).mean(),worst=int(errors.max()))

def partition(answers):
    bins=defaultdict(int)
    for j,a in enumerate(answers):bins[a]|=1<<j
    return tuple(bins.values())
def enc(partitions,n):
    return np.array([[next(a for a in p if a&(1<<j))for j in range(n)]for p in partitions],np.int32)
def bruteforce(counts,ids):
    """Enumerate all strategies for small horizons, including off-support actions."""
    n=len(counts)
    people=[j for j,c in enumerate(counts)for _ in range(c)]
    stack=[(t,h)for t in range(len(ids))for h in product((0,1),repeat=t)]
    actions=[sorted(set(ids[t]))+[-1]for t,h in stack]
    best=sum(counts)*len(ids)
    for choices in product(*actions):
        policy=dict(zip(stack,choices))
        losses=0
        for y in people:
            h=()
            for t,k in enumerate(ids):
                right=int(policy[t,h]==k[y]);losses+=1-right
                h+=right,
        best=min(best,losses)
    return best
def selftest():
    rng=random.Random(200)
    for j in range(16):
        n=3;counts=[rng.randrange(4)for _ in range(n)]
        if sum(counts)==0:counts[-1]=1
        queries=[(0,0,1),(0,1,1),(0,1,2)]
        rng.shuffle(queries)
        grid=[partition(z)for z in queries]
        assert pop_dp(counts,grid,True)==bruteforce(counts,queries)
    for n in range(2,10):
        counts=[rng.randrange(1,10)for _ in range(n)]
        implicit=[partition(range(n))]*(n-1)
        assert pop_dp(counts,implicit,True)==sum(j*w for j,w in enumerate(sorted(counts,reverse=True)))
        order=np.array([list(range(n-1))])
        truth=list(range(n))
        out=simulate(order,enc(implicit,n),[rng.sample(truth,n)for _ in truth],truth)
        assert out['mistakes']==out['rankloss']and out['identified']==1
        full=[partition([0]*n)]*3
        assert pop_dp(counts,full,True)==0
        out=simulate(np.array([[0,1,2]]),enc(full,n),[truth]*n,truth)
        assert out['mistakes']==0 and out['first']==1 and out['identified']==0
    print('checked 16 exhaustive decision trees, 8 analytic and 8 uninformative panels',flush=True)

def batch(s,k,schema,test,z):
    common=[q for q in test if q['cohort']=='primary'and q['tool']==k]
    by_user=[[q for q in common if q['user']==i]for i in range(B)]
    rules=combinations_for(schema[k])
    opt=len(rules);quest=by_user[0]
    assert len(quest)==16 and 9>=opt and sum(not q['override']for q in quest)==8
    for customer in by_user:
        assert len(customer)==16 and len({r['name']for r in customer})==1
        assert [tuple(q[t]for t in ('item','text','override','kind','key'))for q in customer]==[
              tuple(q[t]for t in ('item','text','override','kind','key'))for q in quest]
    names=[c[0]['name']for c in by_user]
    targets=[[rules.index(tuple(person[k]))for person in clients]for clients in z]
    assert len(set(names))==B and all(t!=u for t,u in zip(*targets))
    assert sorted(targets[0])==sorted(targets[1])
    counts=[targets[0].count(i)for i in range(opt)]
    answers=[partition([compact(call(q,schema,choice))for choice in rules])for q in quest]
    for q,p in zip(quest,answers):
        if not q['override']:assert len(p)==opt
        if q['kind']=='explicit':assert len(p)==1
    rng=roll('200 common order',s,k)
    order=np.array([rng.sample(range(16),16)for _ in range(32)])
    uniform=np.array([[rng.sample(range(opt),opt)for _ in range(B)]for _ in range(32)])
    fav=sorted(range(opt),key=lambda j:-counts[j])
    total=[pop_dp(counts,[answers[j]for j in ix],True)for ix in order]
    lower=sum(total)/B/len(order)
    codes=enc(answers,opt)
    common=dict(seed=s,tool=k)
    for h,truth in enumerate(targets):
        rank=simulate(order,codes,[fav]*B,truth)
        assert rank['mistakes']>=lower-1e-12
        assert rank['rankloss']==sum(j*counts[i]for j,i in enumerate(fav))/B
        assert rank['exact']==max(counts)/B
        assert lower>=.5
    stats=dict(**common,mode=rank['exact'],freqloss=rank['mistakes'],rankloss=rank['rankloss'],best=lower,
               uniform_rankloss=(opt-1)/2)
    def run(h,prog):
        named={t:[v['order'][k][name]for name in names]for t,v in prog.items()}
        exp={**{m:named[m]for m in ('raw','center','length','length_center','one','anonymous','first')},
             'popular':[fav]*B,'uniform':uniform,
             'stored':[[y,*[a for a in range(opt)if a!=y]]for y in targets[h]]}
        for method,policy in exp.items():
            score=simulate(order,codes,policy,targets[h])
            assert score['identified']==1
            yield dict(**common,h=h,method=method,**score,pop_saving=lower-score['mistakes'],
                       pair_saving=.5-score['mistakes'],over_mode=score['exact']-stats['mode'])
    return stats,run


def collect(model,seeds,stages,label):
    target=DEST/('blind_'+model+label)
    aud=DEST/('calls_'+model+label)
    logs=defaultdict(list)
    if model!='prior':
        checks={(int(r['seed']),int(r['h']),r['stage']):r for r in csv.DictReader((aud/'cost.csv').open())}
    for s in seeds:
        schema=fetch(s,'schema');test=fetch(s,'test');probes=fetch(s,'probes')
        drawings=fetch(s,'truth')['initial']
        panels={}
        for k in BASE:
            stats,panels[k]=batch(s,k,schema,test,drawings)
            logs['public'].append(stats)
        if model!='prior':
            for stage,h in product(stages,(0,1)):
                check=checks[s,h,stage]
                f=folder(model,s,h,stage)
                assert f.name==check['run']
                assert sha(f/'scores.npy')==loads(f/'complete.json')['scores']
                rules,_=extract(schema,probes,np.load(f/'scores.npy',allow_pickle=False))
                policy=aud/f'policy_{s}_{h}_{stage}.json'
                assert sha(policy)==check['policy'] and loads(policy)==rules['center']
                for run in panels.values():
                    for row in run(h,rules):logs['agents'].append(dict(model=model,stage=stage,**row))
        print('verified histories',model,s,flush=True)
    public=['mode','freqloss','rankloss','best','uniform_rankloss']
    logs['public_summary']=list(grouped(logs['public'],['tool'],public,True))
    print('public',[(t,round(np.mean([r[t]for r in logs['public']]),5))for t in public],flush=True)
    if model!='prior':
        cols=['mistakes','first','exact','rankloss','identified','worst','pop_saving','pair_saving','over_mode']
        keys=['model','stage','method']
        logs['split']=list(grouped(logs['agents'],keys+['seed'],cols))
        logs['mean']=list(grouped(logs['split'],keys,cols,True))
        logs['bytool']=list(grouped(logs['agents'],keys+['tool'],cols,True))
        for r in logs['mean']:
            if r['method']in ('raw','center'):
                print(r['stage'],r['method'],*(round(r[t],4)for t in ('exact','rankloss','mistakes','pop_saving','pair_saving')))
            z=[w for w in logs['split']if all(w[x]==r[x]for x in keys)]
            assert len(z)==len(seeds)
            for t in ('pop_saving','pair_saving','over_mode'):
                r[t+'_positive']=sum(w[t]>1e-9 for w in z)
                r[t+'_tie']=sum(abs(w[t])<1e-9 for w in z)
    for name,t in logs.items():
        if t:save(target/(name+'.csv'),t)
    print('verified',model,len(logs['public']),'histograms,',len(logs['agents']),'agent panels',flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('model',choices=['prior','olmo1','olmo7','olmo1full','olmo7full'])
    cli.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    cli.add_argument('--stages',choices=STAGES,nargs='+',default=('initial','shuffle','familiar','fresh'))
    cli.add_argument('--label',default='')
    a=cli.parse_args()
    assert a.label or tuple(a.seeds)==SEEDS
    selftest()
    collect(a.model,a.seeds,a.stages,a.label)
