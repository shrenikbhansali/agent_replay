"""Create a new generative solver after the first stage, without other private assignments."""
from board448 import *
from schoollm import scripts,tokenize,teach,verify,save,decode
from exercisecheck import records
import os
def files(s):
    return list(dict.fromkeys(scripts(s)+[ROOT/'notes'/'448_inside_pre.md']+
        [ROOT/'src'/f'{v}.py'for v in ('train448','board448','streams','draftcheck','draftexec','agent_signals',
         'querybasis','refresh','exercisecheck','retune','versiontests','sql_guard')]))
def name(a):return f'inside448_{a.size}_{a.arm}_{a.seed}'
def run(s,v,k):
    from lmcore import make_run,now
    from skill_prior import get_reader
    import torch
    a=opts(s,v,k);t0=now()
    torch.set_num_threads(3);torch.backends.cuda.enable_cudnn_sdp(False)
    d=make_run(name(a),a,files(s))
    b=load(s,a.seed)
    m,x=contexts(b);bank=write(d/'examples.json',dict(A=b.A,m=m))
    W,steps=examples(a,b,x)
    print('start',s,v,k,len(b.A),len(steps),round(now()-t0,2),flush=True)
    r=get_reader('olmo'+s,a.seed,d,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    r.reset();state={}
    if W:
        t=tokenize(r.tok,W)
        before=verify(r,t);trace=teach(r,t,steps,a.peak);after=verify(r,t)
        state=dict(before=before,after=after,trace=write(d/'train.json',dict(steps=steps,stats=trace)),
             adapter=save(r,d/'adapter.safetensors'),prompt=sum(h['input']for h in trace),completion=sum(h['output']for h in trace))
        print('trained',s,v,k,state['prompt'],state['completion'],round(now()-t0,2),flush=True)
    c={}
    for p,req in tasks(a,b,x).items():
        f=d/(p+'.jsonl')
        q=decode(r,req,f,limit=a.limit)
        c[p]=dict(cost=q,sha=sha(f))
        print('decoded',s,v,k,p,q,round(now()-t0,2),flush=True)
        write(d/(p+'.json'),c[p])
    time=round(now()-t0,2)
    record=dict(proof=b.proof,bank=bank,state=state,calls=c,seconds=time,job=os.environ['SLURM_JOB_ID'],
        peak=round(torch.cuda.max_memory_allocated()/2**20,1))
    print('complete',s,v,k,time,write(d/'complete.json',record),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
