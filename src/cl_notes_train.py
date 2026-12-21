"""One update to a preference writer. No native questions or linked old data in training."""
from cl_notes import *
from cl_open import Packed,check_lm,train_step,causal,decode,now,torch,meta
from cl_full_train import init_lm
from lmcore import make_run
from reload import restore
import argparse
import numpy as np

def packed(r,rows,token):
    x,y=zip(*rows)
    p=Packed(r,list(x),list(y),B)
    assert [p.real,p.scored,p.padded,p.fp]==[token[j]for j in [0,1,3,4]]
    return p
@torch.inference_mode()
def probe(r,rows,token):
    p=packed(r,rows,token)
    vals=[]
    for b in p.data:
        q,_=causal(r,b,part='eval')
        vals.append(torch.stack((-q*b[4],b[4].float()),1))
    a=torch.cat(vals,0).cpu().numpy()
    assert a.shape==(4*B*2*B,2)and np.isfinite(a).all()and a[:,0].max()<1e-4
    return a,dict(**p.describe(),rows_fp=fp(rows))

def fit(a):
    m,s,h,k=a.model,a.seed,a.history,a.stage
    started=now()
    assert sha(PROOF)=='9e0fe349b7a5506cf5fe211e06a8eb792d3ef95f00b9c2e95a9e0ea16830cc57'
    token=path(s,'tokens_'+m)
    t=loads(token);assert t['proof']==sha(PROOF)
    paths=[__file__,token,PROOF,ROOT/'notes/214_note_pre.md',
           *[ROOT/'src'/(name+'.py')for name in ('cl_notes','cl_notes_build','cl_notes_tokens',
              'cl_full_train','cl_calls','cl_open','cl_delta','routes','reload','cl_native_scan','cl_personas')]]
    dst=make_run(trial(m,s,h,k),a,paths)
    rows=fetch(s,k,h);assert len(rows)==B*STEPS
    d=dict(model=m,seed=s,h=h,stage=k,manifest=sha(PROOF),tokens=sha(token),stream=sha(path(s,k,h)))
    r=init_lm(m,s,dst)
    if k in PARENT:
        prev=folder(m,s,h,PARENT[k])
        info=loads(prev/'complete.json')
        assert [m,s,h,PARENT[k]]==[info[t]for t in ('model','seed','h','stage')]
        assert info['manifest']==d['manifest']and info['tokens']==d['tokens']
        assert loads(prev/'hashes.json')==loads(dst/'hashes.json')
        assert sha(prev/'adapter/adapter_model.safetensors')==info['adapter']
        restore(r,prev,as_initial=True)
        d.update(parent=prev.name,parent_sha=sha(prev/'complete.json'))
    r.reset()
    p=packed(r,rows,t['training'][stream(k,h)])
    check=p.data[0];d['check']=check_lm(r,check)
    d['train']=dict(fp=fp(rows),**p.describe())
    print('ready',dst.name,d['train'],now()-started,flush=True)
    trace=[];t0=now()
    for j,b in enumerate(p.data,1):
        trace.append(train_step(r,lambda:causal(r,b)[0].mean()))
        if j%48==0:print(j,torch.stack(trace[-48:]).mean(0).tolist(),now()-t0,flush=True)
    d['train_s']=now()-t0
    assert r.counts['steps']==STEPS and r.counts['train']==p.real and r.counts['train_padded']==p.padded
    curve=torch.stack(trace).cpu().numpy()
    assert curve.shape==(STEPS,2)and np.isfinite(curve).all()
    np.save(dst/'curve.npy',curve)
    del p,rows
    r.net.eval()
    with torch.no_grad():d['saved']=causal(r,check,'eval')[0].cpu().tolist()
    r.save(dst/'adapter')
    d.update(curve=sha(dst/'curve.npy'),adapter=sha(dst/'adapter/adapter_model.safetensors'))
    meta(dst/'trained.json',d)
    print('trained',dst.name,now()-started,flush=True)
    # Generation precedes any access to the unlabeled candidate bank.
    x=fetch(s,'test')
    t0=now()
    pred,cost=decode(r,x,batch=B,limit=48)
    eos=r.tok.eos_token_id
    assert cost['truncated']==sum(eos not in v for v in pred['ids'])
    assert cost['fp']==t['test']and cost['rows']==len(test_index())
    meta(dst/'answers.json',pred)
    d.update(test=sha(path(s,'test')),prompts=fp(x),generated=cost,eos=eos,answers=sha(dst/'answers.json'),decode_s=now()-t0)
    print('decoded',cost,d['decode_s'],flush=True)
    t0=now()
    a,desc=probe(r,pairs(s),t['probe'])
    np.save(dst/'scores.npy',a)
    d.update(probes=sha(path(s,'probes')),bank=sha(path(s,'bank')),scores=sha(dst/'scores.npy'),scoring=desc,
              probe_s=now()-t0,seconds=now()-started,counts=r.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(dst/'complete.json',d)
    print('complete',dst.name,d['seconds'],d['counts'],flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('model',choices=('olmo1','olmo7'))
    cli.add_argument('seed',type=int,choices=SEEDS)
    cli.add_argument('history',type=int,choices=(0,1))
    cli.add_argument('stage',choices=STAGES)
    fit(cli.parse_args())
