"""378. Counterfactual teacher-forced likelihoods of known approvals read through different memory prompts."""
from contextlm import ROOT,DATA,records,scripts as previous,SEED,sha,read,write,NS
from refreshlm import complete,loadweights
from schoollm import tokenize,pack,supervise,stepsizes,verify
from contextbank import D
import os,sys,numpy as np
OUT=D/'prob378'
def files(s):return previous(s)+[ROOT/'src'/'approvalprob.py',ROOT/'notes'/'378_assignment_pre.md']
def name(s):return f'approval378_{s}'
def args(s):
    assert s in ('1','7')
    return NS(size=s,seed=SEED,rank=8,peak=1.e-4)
def tokenizeall(tok):
    view={v:tokenize(tok,records(v))for v in 'DMX'}
    check=[(u,t)for u,p,t in view['D']]
    assert len(check)==len(set(u for u,t in check))==2271
    assert all([(u,t)for u,p,t in seq]==check for seq in view.values())
    return view
def probe(r,x):
    import torch
    rows=sorted(x,key=lambda row:len(row[1])+len(row[2]));y={};n=0
    start=verify(r,x)
    with torch.no_grad():
        for k,batch in enumerate(stepsizes(rows,12288)):
            ids,target,i,j=pack(r.tok,batch)
            h=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
            logits=r.net.get_base_model().lm_head(h[i,j])
            loss=torch.nn.functional.cross_entropy(logits.float(),target,reduction='none')
            hit=logits.argmax(1)==target
            if k in (0,1):
                ref,_=supervise(r,batch)
                assert abs(float(loss.sum()-ref))<1.e-4*len(loss)
            vals=loss.tolist(); ok=hit.int().tolist();off=0
            assert np.all(np.isfinite(vals))
            for u,p,t in batch:
                assert u not in y
                y[u]=dict(n=len(t),prompt=len(p),loss=vals[off:off+len(t)],hit=ok[off:off+len(t)])
                off+=len(t);n+=len(p)
            assert off==len(vals)
            del h,logits,loss
    return dict(inputs=n,outputs=sum(q['n']for q in y.values()),check=start,data=y)
def run(s):
    import torch
    from skill_prior import get_reader
    from lmcore import make_run,meta,now
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3);t0=now()
    a=args(s);d=make_run(name(s),a,files(s));r=get_reader('olmo'+s,SEED,d,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    r.reset();r.net.eval()
    base,fit=complete(s,'adapt','fit')
    view=tokenizeall(r.tok)
    out=dict(cudnn=torch.backends.cuda.cudnn_sdp_enabled(),corpus=sha(DATA),model=sha(base/'complete.json'),
        adapter=fit['adapter'],job=os.environ['SLURM_JOB_ID'],evaluation={})
    for k in 'UD':
        if k=='D':loadweights(r,base/'adapter.safetensors')
        r.net.eval()
        for v,z in view.items():
            rec=probe(r,z)
            out['evaluation'][k+v]=write(d/(k+v+'.json'),rec)
            print('teacher',s,k,v,len(rec['data']),rec['inputs'],rec['outputs'],
                round(sum(sum(q['loss'])for q in rec['data'].values())/rec['outputs'],6),
                round(sum(sum(q['hit'])for q in rec['data'].values())/rec['outputs'],6),round(now()-t0,1),flush=True)
    out.update(elapsed=now()-t0,memory=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',out)
    print('complete',s,round(out['elapsed'],1),out['memory'])
if __name__=='__main__':run(sys.argv[1])
