"""Randomized swaps of successful programs under a fixed marginal target distribution."""
import sqlite3,os,sys,random,collections
from pathlib import Path
import student1194 as s
from student1194 import a,b,ROOT,hx,sha,load,l,put,adapter_digest
import repro1197 as strict
from bxproof import freeze
PLAN=ROOT/'notes/1200_pre.md'
OUT=ROOT/'results/program/1200'
DOSES=(0,8,32,128,298,595)
MODELS=b.MODELS
VIEWS=('none',*MODELS)
def pins(m):
    return {**s.pins(m),**{str(p.relative_to(ROOT)):sha(p)for p in
               (Path(__file__),PLAN,Path(strict.__file__),b.OUT/'checked.json')}}
def condition(data,seed):
    catalog,pool,_,advice,lessons=data
    xs=lessons['both'];assert len(xs)==768 and len({x['id']for x in xs})==768
    eq=[];diff=[];ids=[]
    for x in xs:
        k=x['id'];ids.append(k)
        assert k in pool and all(x['target'][m]==advice[m][k]for m in MODELS)
        (eq if advice['o37'][k]==advice['qwen3'][k]else diff).append(k)
    assert (len(eq),len(diff))==(173,595)
    selector={};rank={}
    for t,chunk in enumerate((diff,eq)):
        for i,k in enumerate(sorted(chunk,key=lambda k:hx([1200,'order',seed,k]))):
            selector[k]=(i+t)%2
            if not t:rank[k]=i
    assert sum(selector.values())==384
    show=sorted(ids,key=lambda k:hx([1200,'view',seed,k]))
    random.Random(seed).shuffle(ids)
    return ids,selector,rank,show
def schedule(data,seed,side,dose,mode):
    catalog,pool,_,advice,lessons=data
    assert side in ('L','R')and dose in DOSES and mode in ('cue','none','mix')
    ids,selector,rank,show=condition(data,seed)
    shown=set(show[:{'none':0,'cue':768,'mix':384}[mode]])
    inputs={};labels={};actions={};sources=[];counts=collections.Counter()
    for k in ids:
        who=selector[k]^int(side=='R');target=who^int(rank.get(k,768)<dose)
        src=MODELS[who];out=MODELS[target]
        prop=advice[src][k];label=advice[out][k]
        msg=a.prompt(catalog,pool[k],prop if k in shown else None)
        inputs[k]=msg;labels[k]=label;actions[k]=prop
        counts[src+'_proposal']+=1;counts[out+'_target']+=1
        if k in shown:counts['shown_'+src]+=1
        if k in shown and label==prop:counts['visible_copies']+=1
        sources.append((k,src,out))
    assert sum(labels[k]!=actions[k]for k in ids)==dose
    assert all(counts[m+'_proposal']==384 and abs(counts[m+'_target']-384)<=1 for m in MODELS)
    examples=[(k,inputs[k],labels[k],1.)for k in ids]
    return examples,dict(n=len(ids),altered=dose,shown=len(shown),counts=dict(counts),order=hx(ids),
           sources=hx(sources),visibility=hx(sorted(shown)),prompts=hx([(k,inputs[k])for k in ids]),
           labels=hx([(k,labels[k])for k in ids]),advice=hx([(k,actions[k])for k in ids]))
def pair(data,seed,dose,mode):
    z={side:schedule(data,seed,side,dose,mode)for side in ('L','R')}
    left,right=z['L'],z['R']
    assert left[1]['order']==right[1]['order']and left[1]['visibility']==right[1]['visibility']
    for (k,x,y,w),(j,u,v,mass)in zip(left[0],right[0],strict=True):
        assert k==j and mass==w==1
        assert sorted((y,v))==sorted(data[3][model][k]for model in MODELS)
    return z
def training(tk,data,seed,side,dose,mode):
    z=pair(data,seed,dose,mode)
    xs,summary=z[side]
    seqs=l.tokenize(tk,[xs[j:j+8]for j in range(0,len(xs),8)])
    stats=l.summarize(seqs);assert stats['n']==768 and stats['steps']==96
    ys=[y for batch in seqs for _,p,y,_ in batch]
    return seqs,dict(summary,stats=stats,inputs=hx(seqs),max_answer=max(map(len,ys)),
                     over=sum(len(y)>a.CAP for y in ys),complement=z['R'if side=='L'else'L'][1])
def queries(tk,data):
    catalog,pool,test,advice,lessons=data
    r={v:l.inputs(tk,[a.prompt(catalog,x,advice[v][x['id']]if v!='none'else None)for x in test])for v in VIEWS}
    assert all(len(z)==len(test)==1063 for z in r.values())
    assert max(len(x)for z in r.values()for x in z)+a.CAP<=4096
    return r
def args_for(args):
    m,seed,side,n,mode=args
    seed=int(seed);n=int(n)
    assert m in (*MODELS,'phi14')and seed in (119301,119302,119303)
    assert side in ('L','R')and n in DOSES and mode in ('none','mix','cue')
    return m,seed,side,n,mode
def run(args,job,check):
    model,seed,side,dose,mode=args_for(args)
    if not check:strict.setup('strict')
    a.setup(model);lock=pins(model);data=b.resources()
    node=OUT/job
    budget={'qwen3':4096,'phi14':3072}.get(model,5120)
    if check:
        prev=load(node/'complete.json')
        assert prev['args']==args and prev['pins']==lock and prev['job']==job
        assert all(sha(node/k)==v for k,v in prev['digests'].items())
        tk=l.c.get_tokenizer(model);r=None;state=prev['state']
    else:
        node.mkdir(parents=True)
        r=l.init(model,seed,node);tk=r.tok;r.budget=budget
        state={'before':adapter_digest(r)}
    env=load(node/'environment.json')
    assert env['model']==model and env['base']==load(ROOT/'env'/(model+'.json'))and env['seed']==seed
    seqs,ds=training(tk,data,seed,side,dose,mode)
    if check:
        assert prev['training']==ds
        bill=load(node/'bill.json')
    else:
        print('fit',args,ds['counts'],ds['stats'],flush=True)
        bill=l.train(r,seqs);put(node/'bill.json',bill);state['after']=adapter_digest(r)
    assert bill['lr']==.0001 and state['before']!=state['after']
    l.checkbill(bill,seqs)
    texts={};metrics={}
    for view,ids in queries(tk,data).items():
        texts[view],metrics[view]=a.generate(node,view,tk,ids,r)
        if not check:assert state['after']==adapter_digest(r)
    assert lock==pins(model)
    files=['environment.json','bill.json']+[v+'.jsonl.gz'for v in VIEWS]
    rec=dict(job=job,args=args,pins=lock,training=ds,state=state,metrics=metrics,device=env['device'],
             budget=budget,digests={f:sha(node/f)for f in files})
    a.proof(node,rec,data[2],texts,check)
def audit():
    data=b.resources();info={}
    for seed in (119301,119302,119303):
        masks={};labels={};raw={};counter={}
        for n in DOSES:
            for mode in ('cue','none','mix'):
                z=pair(data,seed,n,mode)
                for side,(ex,ds) in z.items():
                    assert masks.setdefault((side,mode),ds['prompts'])==ds['prompts']
                    assert labels.setdefault((side,n),ds['labels'])==ds['labels']
                    assert raw.setdefault(side,ds['advice'])==ds['advice']
                    counter['/'.join([side,mode,str(n)])]=ds
        info[seed]=counter;print('verified',seed,len(counter),flush=True)
    freeze(OUT/'audit.json',dict(job=os.environ['SLURM_JOB_ID'],sources=pins('o37'),pairs=info))
if __name__=='__main__':
    os.umask(0o077);op=sys.argv[1]
    if op=='audit':audit()
    elif op=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif op=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(op)
