"""Independent program replay, checked menu scoring and memory baselines. Every query is held out."""
from pathlib import Path
from collections import defaultdict,Counter
from functools import lru_cache
import argparse,sys,json
import numpy as np
from solver_data import OUT,ROOT,path,read,hashid,sha,write
from solver_report import csvout
from solver_bank import Index
from judge_game import World,Compiler,data,example,stats,compact,N,TEXT,TOOL,PAIRS,ROLES
from lesson_flow import flat,margins,optimize
from lesson_twin import verify

def acc(x):
    return float(np.mean(x)) if len(x) else None
def characteristics(samples,local=None):
    succ=np.ones(N)*1.5;fails=succ.copy()
    for u in samples:
        for z in u['trace']:
            if z['pred']is None:continue
            r=ROLES.index(z['role'])
            (succ if z['pass']else fails)[r]+=1.
    if local is not None:
        prior=1./(1.+np.exp(-local))
        succ+=10.*prior
        fails+=10.*(1.-prior)
    return np.log(succ/fails)

def memory(bank,questions):
    global_score=characteristics(bank)
    idx=Index(bank)
    # Mean over parses conditional on role retrieval, smoothed by the observed global rate.
    near=np.stack([characteristics(idx.retrieve(q,32),global_score)for q in questions.values()])
    return np.tile(global_score,(len(questions),1)),near

def menu(qs,g,split):
    targets=read(path('dev' if split=='v0'else split,'keys'))
    parsed=np.zeros((len(qs),N),bool)
    gold=np.zeros_like(parsed)
    freq=np.zeros_like(gold,float)
    inp=np.zeros_like(freq);gen=np.zeros_like(freq)
    for i,k in enumerate(qs):
        tally=Counter(t['pred'] for t in g[k]if t['pred']is not None)
        for t in g[k]:
            j=ROLES.index(t['role'])
            parsed[i,j]=t['pred']is not None
            gold[i,j]=t['pred']==targets[k]
            freq[i,j]=tally[t['pred']]
            inp[i,j]=t['inp'];gen[i,j]=t['generated']
    return parsed,gold,freq,inp,gen
def paired(z,parsed,gold):
    rows=[]
    for i,j in PAIRS:
        good=parsed[:,i]&parsed[:,j]&(gold[:,i]!=gold[:,j])
        for true,false in [(i,j),(j,i)]:
            idx=np.where(good&gold[:,true])[0]
            d=z[idx,true]-z[idx,false]
            y=(d>0)*1.+(d==0)*.5
            rows.append((true,false,idx,y))
    return rows
def select(z,parsed,gold,indices):
    # Tie-break in priority order, no tie information derived from targets.
    p=parsed[:,indices];s=np.where(p,z[:,indices],-np.inf)
    pick=np.array(indices)[s.argmax(1)]
    return gold[np.arange(len(pick)),pick]*p.any(1)
def measure(state,z,dep,details,case):
    parsed,gold,freq,inp,gen=dep
    assert np.isfinite(z[parsed]).all()
    hits={};count=[]
    for i,j,k,r in paired(z,parsed,gold):
        details.append(dict(**state,winner=ROLES[i],failure=ROLES[j],n=len(r),accuracy=acc(r)))
        if len(r):
            hits[i,j]=r;count+=list(r)
    either=select(z,parsed,gold,[2,5])
    full=select(z,parsed,gold,[2,3,1,5,4])
    group=np.stack([select(z,parsed,gold,[i,j])for i,j in PAIRS]).mean(0)
    if case is not None:
        case.append(dict(**state,**{k:v.tolist()for k,v in dict(either=either,full=full,group=group).items()}))
    return dict(**state,conditions=len(hits),corrections=len(count),raw=acc(count),balanced=acc([acc(r)for r in hits.values()]),
             two=acc(either),five=acc(full),pair=acc(group))

@lru_cache(None)
def environment(m,stream,split):
    pq,pilot,h1=data(m,'pilot')
    vq,valid,h2=data(m,split)
    p=Compiler(pilot)
    deployment=menu(vq,valid,split)
    episodes=[dict(uid=k,q=pq[k],trace=t)for k,t in pilot.items()]
    global_score,local=memory(episodes,vq)
    return dict(p=p,pq=pq,h1=h1,h2=h2,vq=vq,valid=valid,dep=deployment,pbase=global_score,plocal=local)
@lru_cache(None)
def world(m,stream):return World(m,stream)
def audit(d,a,e):
    done=read(d/'complete.json')
    assert all(sha(d/r)==h for r,h in done['hashes'].items())
    assert all(sha(d/'code'/r)==h for r,h in read(d/'hashes.json').items())
    assert e['h1']==done['inputs']['pilot']and e['h2']==done['inputs']['valid']
    p=e['p'];m=a['source'];mode=a['mode']
    x=np.load(d/'states.npz')
    blocks=read(d/'blocks.json')
    scores=x['dev']
    assert len(blocks)==a['rounds'] and len(scores)==len(blocks)+1
    assert np.all(np.isfinite(scores)==e['dep'][0][None,:,:])
    curves=x['curves']
    assert np.isfinite(curves).all()
    assert len(curves)==len([1 for b in blocks if not b.get('skipped')])
    assert done['counts']['steps']==a['steps']*len(curves)
    rng=np.random.default_rng(a['seed']);mem=[];logs=[]
    if mode!='pilot':
        w=world(m,a['stream'])
        assert w.digest==done['inputs']['stream'] and not(set(e['pq'])|set(e['vq']))&set(w.keys)
        parts=np.array_split(w.keys,a['rounds'])
    variation=[]
    for step,b in enumerate(blocks):
        if mode=='pilot':
            pairs=p.pos
        else:
            judge=x['pilot'][step] if mode in ('weights','adaptive')else None
            ideal,c=p.compile(mode,mem,judge)
            f=x['programs'][step]
            assert np.allclose(x['prices'][step],c)
            if mode not in ('best','tool','text'):verify(f,flat(N))
            else:assert np.allclose(f,ideal)
            assert abs(np.sum(c*(ideal-f)))<1e-8
            if step:variation.append(.5*np.abs(f-x['programs'][step-1]).sum()/N)
            episodes=list(w.episodes(parts[step],f,a['sampling']))
            logs+=episodes
            pairs=[z for u in episodes if (z:=example(u))]
            assert b['log']==compact(episodes) and b['totals']==stats(episodes)
            mem+=pairs
        assert b['pairs']==[list(y)for y in pairs]
        if b.get('skipped'):
            assert not mem
            continue
        if pairs:last=pairs
        k=a['bs']*a['steps']
        n=len(last)
        take=np.concatenate([rng.permutation(n) for _ in range((k+n-1)//n)])[:k]
        assert b['order']==[list(last[i])for i in take]
    return scores,logs,variation,done
def evaluate(d,summary,detail,cases,acq,matched):
    a=read(d/'args.json')
    source,mode,stream,split=[a[k]for k in ('source','mode','stream','split')]
    e=environment(source,stream,split)
    y,bank,delta,done=audit(d,a,e)
    state=dict(source=source,student=a['student'],mode=mode,tag=a['tag'],seed=a['seed'],sampling=a['sampling'])
    ct=done['counts']
    if mode!='pilot':
        totals=stats(bank)
        uid=hashid(str([(x['uid'],x['trace'][-1]['pass'])for x in bank]))
        digest=hashid(str([len(x['trace'])for x in bank]))
        if mode not in ('best','tool','text'):matched[source,stream,a['sampling']].add((uid,digest))
        global_score,local=memory(bank,e['vq'])
    else:
        totals=dict(subjects=len(e['pq']),calls=N*len(e['pq']),pairs=len(e['p'].pos),wins_tool=sum(i in TOOL for _,i,j in e['p'].pos))
        digest=None;uid=None
        global_score=e['pbase'];local=e['plocal']
    acq.append(dict(**state,job=d.name.rsplit('_',1)[-1],train=ct['train'],steps=ct['steps'],score=ct['eval'],
         wall=done['wall'],vram=done['vram'],**{k:totals.get(k,None)for k in ('subjects','calls','first','solved','input','decoded','pairs','wins_tool')},
         changes=acc(delta),taskHash=uid,callsHash=digest))
    parsed,gold,freq,inp,gen=e['dep']
    z=np.where(parsed,y[-1],0.)
    fixed=np.tile(np.arange(N,0,-1,dtype=float),(len(parsed),1))
    priority=e['pbase']
    # Votes use the full menu, including when looking at the two-answer diagnostic. Never call this a two-call policy.
    functions={'pilot':priority,'pilotLocal':e['plocal'],'memory':global_score,'nearest':local,'vote':freq+1e-4*priority,
               'oracle':gold.astype(float),'combo':z+local,'voteJudge':freq+1.e-4*z,'voteCombo':freq+1e-4*(z+local)}
    for h,s in enumerate(y):functions['judge'+str(h)]=s
    for key,a0 in functions.items():
        summary.append(measure(dict(**state,score=key),a0,e['dep'],detail,cases))
    log=[round(float(x),4)if x is not None else None for x in list(summary[-1].values())[-5:]]
    print('verified',source,mode,totals['pairs'],totals['calls'],ct['train'],*log,flush=True)
def run(tag,partial=False,suffix=''):
    rows=[];details=[];cases=[];acq=[];matched=defaultdict(set)
    for d in sorted((ROOT/'runs').glob(f'judge257_*_{tag}_*')):
        if not (d/'complete.json').is_file():continue
        evaluate(d,rows,details,cases,acq,matched)
    assert len(acq)>0 and all(len(v)==1 for v in matched.values())
    assert len(set((r['source'],r['mode'],r['seed'],r['sampling'])for r in acq))==len(acq)
    dest='judge257_'+tag+suffix+('_partial'if partial else '')
    for name,data1 in [('summary',rows),('conditions',details),('train',acq)]:csvout(OUT/f'{dest}_{name}.csv',data1)
    if not partial:write(OUT/f'{dest}_cases.json',cases)
    print('verified',len(acq),'jobs',len(rows),'scores')
if __name__=='__main__':run(sys.argv[1],'partial'in sys.argv,'_all'if 'all'in sys.argv else '')
