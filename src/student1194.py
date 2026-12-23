"""Imitate a program verified by execution, varying proposal exposure and target identity."""
import sqlite3,os,sys,random
from pathlib import Path
import sqlbank1194 as b
from sqlbank1194 import ROOT,hx,put,OUT,a
from bxproof import load,sha
from draft1193 import l,adapter_digest
def pins(model):
    return {**a.pins(model),**b.pins(),**{str(f.relative_to(ROOT)):sha(f)for f in
                (Path(__file__),Path(b.__file__),b.INDEX,b.ADVICE,b.BANK)}}
def training(tk,data,group,target,adviser,mode,seed):
    catalog,pool,_,advice,lessons=data
    if target=='base':
        assert mode=='none'and seed==119301
        return [],None
    group_rows=lessons[group]
    n=len(group_rows);assert n%8==0 and 0<n<=768
    ranks=sorted(range(n),key=lambda i:hx([1194,seed,group_rows[i]['id']]))
    visible=set(ranks[:{'mix':n//2,'none':0,'cue':n}[mode]])
    order=list(range(n));random.Random(seed).shuffle(order)
    examples=[];match=0
    for i in order:
        x=group_rows[i];key=x['id'];t=x['target'][target]
        sug=advice[adviser][key]
        match+=int(t==sug)
        examples.append((key,a.prompt(catalog,pool[key],sug if i in visible else None),t,1.))
    seqs=l.tokenize(tk,[examples[j:j+8]for j in range(0,n,8)])
    sizes=[len(y)for batch in seqs for _,_,y,_ in batch]
    rec=dict(order=hx([k for k,_,_,_ in examples]),labels=hx([(k,t)for k,_,t,_ in examples]),
             prompts=hx([(k,x)for k,x,_,_ in examples]),inputs=hx(seqs),stats=l.summarize(seqs),
             matching=match,shown=len(visible),max_answer=max(sizes),above_cap=sum(v>a.CAP for v in sizes))
    assert rec['stats']['n']==n
    return seqs,rec
def queries(tk,data,adviser):
    catalog,_,test,advice,_=data
    queries={v:l.inputs(tk,[a.prompt(catalog,x,advice[adviser][x['id']]if v=='cue'else None)for x in test])
                  for v in ('none','cue')}
    assert max(len(q)for seq in queries.values()for q in seq)+a.CAP<=4096
    return queries
def preflight(model):
    a.setup(model);data=b.resources();tk=l.c.get_tokenizer(model)
    for adviser in b.MODELS:
        q=queries(tk,data,adviser)
        print(adviser,{k:(len(x),max(map(len,x)))for k,x in q.items()},flush=True)
    prompts={};labels={}
    for group in ('o37','both'):
        for target in ('ref',group)if group!='both'else ('o37','qwen3'):
            for mode in ('none','cue'):
                seq,ds=training(tk,data,group,target,'o37',mode,119301)
                assert ds['prompts']==prompts.setdefault((mode,group),ds['prompts'])
                assert ds['labels']==labels.setdefault((target,group),ds['labels'])
                print(model,group,target,mode,ds['stats'],ds['matching'],ds['max_answer'],flush=True)
def run(args,job,check):
    model,seed,group,target,adviser,mode=args
    seed=int(seed);assert seed in (119301,119302,119303)and adviser in b.MODELS
    a.setup(model);data=b.resources()
    assert group in data[-1] and mode in ('none','cue','mix')
    assert target in ('base','ref',*b.MODELS)
    node=OUT/job;lock=pins(model)
    files=['none.jsonl.gz','cue.jsonl.gz','environment.json']
    if check:
        prev=load(node/'complete.json')
        assert prev['args']==args and prev['job']==job and prev['pins']==lock
        assert all(sha(node/f)==v for f,v in prev['digests'].items())
        r=None;tk=l.c.get_tokenizer(model);state=prev['state']
    else:
        node.mkdir(parents=True)
        r=l.init(model,seed,node);tk=r.tok
        r.budget={'qwen3':4096,'phi14':3072}.get(model,5120)
        state={'before':adapter_digest(r)}
    env=load(node/'environment.json')
    assert env['model']==model and env['base']==load(ROOT/'env'/(model+'.json'))and env['seed']==seed
    seqs,ds=training(tk,data,group,target,adviser,mode,seed)
    if check:assert prev['training']==ds
    if seqs:
        files.append('bill.json')
        if not check:
            print('fit',args,ds,flush=True)
            bill=l.train(r,seqs);put(node/'bill.json',bill)
        else:bill=load(node/'bill.json')
        assert bill['lr']==.0001
        l.checkbill(bill,seqs)
    if not check:state['after']=adapter_digest(r)
    assert (state['before']==state['after'])==(not seqs)
    texts={};metrics={}
    for view,ids in queries(tk,data,adviser).items():
        texts[view],metrics[view]=a.generate(node,view,tk,ids,r)
        if not check:assert state['after']==adapter_digest(r)
    assert lock==pins(model)
    rec=dict(job=job,args=args,pins=lock,training=ds,state=state,metrics=metrics,device=env['device'],
             digests={f:sha(node/f)for f in files})
    a.proof(node,rec,data[2],texts,check)
if __name__=='__main__':
    os.umask(0o077);op=sys.argv[1]
    if op=='preflight':preflight(sys.argv[2])
    elif op=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif op=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(op)
