"""Fixed-capacity TRACE rehearsal. Reuse the entire validation path and decoding of study 500."""
import sqlite3
from read500 import (ROOT,STUDY,Path,tok,os,sys,sha,hx,put,load,NS,MODELS,TASKS,ORDERS,reader,board,generate,CAPS)
from train500 import corpus,learn,check
import read500 as previous
import train500 as learner
import collections,json
OUT=ROOT/'results/program/513'
NAMES=('R','B','L','C')
def pins():
    return [Path(__file__),ROOT/'notes/513_pre.md',*previous.files()]
def opts(m,v,o):
    assert v in NAMES and m in MODELS and o in ORDERS
    a=previous.opts(m,'S',o);a.v=v
    return a
def name(a):return f'fixed513_{a.m}_{a.v}_{a.o}'
def schedule(a,rows):
    base=learner.schedule(previous.opts(a.m,'S',a.o),rows)
    key=lambda k:hx([a.k,'retain',k])
    active=[];seen=[];plans=[];banks=[]
    for i,(t,new,zero) in enumerate(base):
        assert not zero
        present=sum(new,[]);assert len(present)==200
        options=sorted(present,key=key)
        assert not set(active)&set(present)
        if not i:extra=[]
        elif a.v=='C':extra=sorted(present,key=lambda k:hx([a.k,'repeat',k]))[:80]
        else:extra=list(active)
        assert len(extra)==len(set(extra))==80*int(i>0)
        pieces=sorted(extra,key=lambda k:hx([a.k,'block'+t,k]))
        plans.append((t,new,[pieces[j:j+16]for j in range(0,len(pieces),16)]))
        history=set(active);seen.append(t)
        if a.v=='L':active=present[-80:]
        elif a.v=='C':active=[]
        elif a.v=='R':active=sorted(active+options,key=key)[:80]
        else:
            assert a.v=='B'
            source=active+options;active=[]
            for j,q in enumerate(seen):
                n,r=divmod(80,len(seen))
                subset=[k for k in source if k.startswith(q+':')]
                active.extend(sorted(subset,key=key)[:n+int(j<r)])
        assert set(active)<=history|set(present) and len(set(active))==len(active)==(0 if a.v=='C'else 80)
        banks.append(list(active))
    assert sum(len(x)for t,l,v in plans for x in v)==560
    return plans,banks
def run(m,v,o):
    import torch
    from lmcore import now,make_run,meta
    from schoollm import verify,save,loadweights
    torch.set_num_threads(3);torch.backends.cuda.enable_cudnn_sdp(False)
    a=opts(m,v,o);start=now();d=make_run(name(a),a,pins())
    r=reader(a,d)
    rows=corpus(a,r.tok);plan,bank=schedule(a,rows)
    first=verify(r,[rows[k]for k in plan[0][1][0]])
    trace=[]
    for i,(t,l,b)in enumerate(plan):
        t0=now();left=learn(r,rows,l,a);right=learn(r,rows,b,a)
        weights=save(r,d/f'stage{i+1}.safetensors')
        trace.append(dict(task=t,new=left,extra=right,weights=weights,active=bank[i],train_s=now()-t0))
        print('trained',t,len(right),weights[:14],round(now()-start,1),flush=True)
    check(rows,plan,trace,a)
    receipt=put(d/'training.json',dict(panel=sha(STUDY),sched=hx(plan),trace=put(d/'trace.json',trace),first=first,
                           wall=now()-start,peak=torch.cuda.max_memory_allocated()/2**20))
    r.reset();r.net.eval();prompts=board(a.m,r.tok)
    dest=d/'generations.jsonl';log=[]
    with torch.inference_mode(),dest.open('x')as stream:
        for s in range(9):
            if s:loadweights(r,d/f'stage{s}.safetensors')
            for t in TASKS:log.append(generate(r,prompts[t],s,t,stream))
            print('read',s,sum(x['output']for x in log[-8:]),round(now()-start,1),flush=True)
    doc=dict(job=os.environ['SLURM_JOB_ID'],training=receipt,outputs=sha(dest),log=log,wall=now()-start,
             peak=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',doc);print('done',doc['wall'])
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
