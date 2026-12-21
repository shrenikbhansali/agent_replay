"""Practice on all released successes, score the same public drafts for all timing conditions."""
from model423 import FOLDS,learnset,proposals,score,files as earlier,tokenize,teach,verify,save
from split432 import ROOT,OUT,read,write,sha,study,load,contexts,package,SEEDS,WAYS
import os,sys,math
def files(s):
    return list(dict.fromkeys(earlier(s)+package()+[ROOT/'src'/'model432.py']))
def name(a):return f'pending432_{a.s}_{a.arm}_{a.seed}_{a.way}'
def run(s,arm,seed,way):
    import torch
    from skill_prior import get_reader
    from lmcore import make_run,now
    a=study(s,arm,seed,way)
    t0=now();torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3)
    b=load(a.seed,way)
    d=make_run(name(a),a,files(s));r=get_reader('olmo'+s,a.seed,d,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    stages={}
    for tag in FOLDS:
        f=d/tag;f.mkdir()
        t=contexts(b,tag)
        rel=write(f/'ids.json',dict(bank=t.A,test=t.V,demos=t.demos))
        print('fold',s,arm,a.seed,tag,len(t.A),len(t.V),round(now()-t0,1),flush=True)
        r.reset();tr={}
        if arm!='B':
            data,steps=learnset(a,b,t,tag)
            rows=tokenize(r.tok,data)
            before=verify(r,rows)
            trace=teach(r,rows,steps,a.peak)
            after=verify(r,rows)
            tr=dict(train=write(f/'train.json',dict(steps=steps,trace=trace)),
                adapter=save(r,f/'adapter.safetensors'),before=before,after=after,
                inputs=sum(q['input']for q in trace),outputs=sum(q['output']for q in trace))
        scored={}
        for k in 'DMX':
            data=proposals(b,t,k)
            z,info=score(r,tokenize(r.tok,data))
            scored[k]=dict(info=info,hash=write(f/(k+'.json'),z))
            print('context',s,arm,a.seed,tag,k,info,round(now()-t0,1),flush=True)
        peak=round(torch.cuda.max_memory_allocated()/2**20,1)
        stages[tag]=dict(bank=rel,**tr,scores=scored,peak=peak,elapsed=round(now()-t0,2))
        write(f/'done.json',stages[tag])
    doc=dict(public=b.pub,release=b.release,stages=stages,job=os.environ['SLURM_JOB_ID'])
    print('done',s,arm,a.seed,round(now()-t0,1),write(d/'complete.json',doc),flush=True)
if __name__=='__main__':run(*sys.argv[1:])

