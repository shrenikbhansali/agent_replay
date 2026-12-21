"""Role intervention on public, equally predictive identifiers. Evaluate after training."""
from cl_sourcekey import *
from cl_full_train import init_lm
from cl_calls_train import pack,observe
from cl_open import check_lm,train_step,causal,decode,now,torch,meta
from lmcore import make_run
from reload import restore
import argparse
import numpy as np
def run(a):
    start=now()
    m,s,h,b,f,r=a.model,a.seed,a.history,a.branch,a.first,a.role
    name=sample(b,f,r)
    assert sha(STAMP)=='f3a6fa09b41ef77f50c5055ca71f27f5c6771f00551936d8127a58172289d189'
    tokens=inputfile(s,'tokens_'+m)
    audit=loads(tokens)
    assert audit['proof']==sha(STAMP)and audit['old']==sha(PROOF)
    paths=[__file__,STAMP,PROOF,tokens,
        *[ROOT/'notes'/(v+'.md')for v in ('210_source_pre','210_audit','207_projection_pre')],
        *[ROOT/'src'/(v+'.py')for v in ('cl_sourcekey','cl_sourcekey_prep','cl_sourcekey_tokens',
            'cl_calls','cl_calls_build','cl_calls_train','cl_full_train','cl_open','cl_delta','reload','routes')]]
    dst=make_run(tag(m,s,h,b,f,r),a,paths)
    parent=folder(m+'full',s,h,BEFORE[b])
    prior=loads(parent/'complete.json')
    assert prior['adapter']==sha(parent/'adapter/adapter_model.safetensors')
    assert (m+'full',s,h,BEFORE[b])==tuple(prior[k]for k in ('model','seed','h','stage'))
    assert all(sha(parent/'code'/k)==sha(dst/'code'/k)for k in ('lmcore.py','cl_calls.py','cl_full_train.py','reload.py','cl_open.py'))
    reader=init_lm(m,s,dst)
    env=loads(dst/'environment.json');before=loads(parent/'environment.json')
    assert all(env[k]==before[k]for k in ('model','rank','target','tunable','seed','readout'))
    restore(reader,parent,as_initial=True)
    reader.reset()
    train=records(s,name)
    p=pack(reader,train)
    d=dict(model=m,seed=s,h=h,branch=b,first=f,role=r,proof=sha(STAMP),tokens=sha(tokens),
        parent=parent.name,parent_sha=sha(parent/'complete.json'),train=dict(fp=fp(train),**p.describe()))
    tt=audit['audit'][name]
    assert (p.real,p.scored,p.padded)==tuple(tt[k]for k in ('tokens','scored','padded'))
    assert p.size==B*STEPS and len(p.data)==STEPS
    d['check']=check_lm(reader,p.data[0])
    print('ready',name,d['train'],now()-start,flush=True)
    trace=[];t0=now()
    for j,bat in enumerate(p.data,1):
        trace.append(train_step(reader,lambda:causal(reader,bat)[0].mean()))
        if j%128==0:print(j,torch.stack(trace[-128:]).mean(0).tolist(),now()-t0,flush=True)
    d['train_s']=now()-t0
    assert reader.counts['steps']==STEPS and reader.counts['train']==p.real and reader.counts['train_padded']==p.padded
    arr=torch.stack(trace).cpu().numpy()
    assert arr.shape==(STEPS,2)and np.isfinite(arr).all()
    np.save(dst/'curve.npy',arr)
    del p
    reader.net.eval();reader.save(dst/'adapter')
    d.update(curve=sha(dst/'curve.npy'),adapter=sha(dst/'adapter/adapter_model.safetensors'))
    meta(dst/'trained.json',d)
    print('trained',dst.name,now()-start,flush=True)
    original=[q['prompt']for q in fetch(s,'test')]
    new=records(s,testfile(b,f))
    assert len(original)==2240 and len(new)==320
    t0=now()
    pred,cost=decode(reader,original+new,batch=64,limit=56)
    eos=reader.tok.eos_token_id
    assert cost['truncated']==sum(eos not in v for v in pred['ids'])
    meta(dst/'answers.json',pred)
    d.update(test=fp(original+new),generated=cost,eos=eos,answers=sha(dst/'answers.json'),decode_s=now()-t0)
    t0=now()
    scores,q=observe(reader,s)
    np.save(dst/'scores.npy',scores)
    d.update(probes=sha(pick(s,'probes')),scores=sha(dst/'scores.npy'),scoring=q,probe_s=now()-t0,
             seconds=now()-start,counts=reader.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(dst/'complete.json',d)
    print('complete',dst.name,d['seconds'],d['counts'],flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('model',choices=['olmo1','olmo7'])
    cli.add_argument('seed',type=int,choices=SEEDS)
    cli.add_argument('history',type=int,choices=(0,1))
    cli.add_argument('branch',choices=list(BEFORE))
    cli.add_argument('first',choices=KEYS)
    cli.add_argument('role',choices=KEYS)
    run(cli.parse_args())
