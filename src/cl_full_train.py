"""Train on a single stage, save the adapter, then produce blind JSON calls and probe scores."""
from cl_calls import *
from cl_open import Packed,check_lm,train_step,causal,decode,now,torch,meta
from lmcore import Reader,make_run
from reload import restore
import argparse
import numpy as np
def init_lm(model,seed,out,choices=(' N',' D',' E',' F',' G'),**opts):
    r=Reader(model,seed,out,labels=choices,target='full',rank=8,lr=1e-4,**opts)
    r.full_weight=r.net.get_output_embeddings().weight.detach()
    assert not r.full_weight.requires_grad and r.net.get_output_embeddings().bias is None
    assert r.tok.eos_token_id==r.net.config.eos_token_id
    path=out/'environment.json';env=json.loads(path.read_text())
    env['readout']='Unrestricted full frozen output matrix on all response tokens including EOS. Native BF16 unembedding, log-softmax in FP32. Small choice set only for optional index prediction.'
    meta(path,env)
    assert env['target']=='full'
    n=r.net.config
    width=n.hidden_size
    assert n.num_attention_heads==n.num_key_value_heads
    expected=n.num_hidden_layers*8*(8*width+3*(width+n.intermediate_size))
    assert env['tunable']==expected
    return r

def pack(r,records,batch=B):
    prompts,answers=zip(*records)
    return Packed(r,list(prompts),list(answers),batch)

@torch.inference_mode()
def observe(r,s):
    questions=fetch(s,'probes')
    schema=fetch(s,'schema')
    examples=[(q['prompt'],a)for q in questions for a in candidates(q,schema)]
    assert len(examples)==1920
    p=pack(r,examples,32)
    vals=[]
    for b in p.data:
        nll=causal(r,b,part='eval')[0]
        vals.append(torch.stack((-nll*b[4],b[4].float()),1))
    scores=torch.cat(vals,0).cpu().numpy()
    assert scores.shape==(len(examples),2)and np.isfinite(scores).all()and scores[:,0].max()<=1e-5
    return scores,dict(fp=fp(examples),**p.describe())

def run(a):
    start=now()
    m,s,h,k=a.model+'full',a.seed,a.history,a.stage
    assert sha(PROOF)=='f914d5be583a98109ab75aa16c1523cbd8897fa13c95890d4e57e62abafdbfb3'
    tok=FOLDER/str(s)/('tokens_'+a.model+'.json')
    report=loads(tok)
    assert report['proof']==sha(PROOF)
    paths=[__file__,ROOT/'src/cl_calls_train.py',ROOT/'notes/207_projection_pre.md',PROOF,tok,ROOT/'notes/197_calls_pre.md',ROOT/'notes/195_tool_screen.md',
           *[ROOT/'src'/(name+'.py')for name in ('cl_calls','cl_calls_build','cl_calls_check','cl_calls_tokens',
                     'cl_tool_screen','cl_open','cl_delta','routes','reload')]]
    dst=make_run(trial(m,s,h,k),a,paths)
    rows=fetch(s,k,h)
    assert len(rows)==B*STEPS
    d=dict(model=m,seed=s,h=h,stage=k,manifest=sha(PROOF),tokens=sha(tok),
           stream=sha(pick(s,k,h)))
    r=init_lm(a.model,s,dst)
    if k in PRIOR:
        prev=folder(m,s,h,PRIOR[k])
        prior=loads(prev/'complete.json')
        assert (m,s,h,PRIOR[k])==tuple(prior[t]for t in ('model','seed','h','stage'))
        assert prior['manifest']==sha(PROOF)
        assert loads(prev/'hashes.json')==loads(dst/'hashes.json')
        assert sha(prev/'adapter/adapter_model.safetensors')==prior['adapter']
        restore(r,prev,as_initial=True)
        d.update(parent=prev.name,parent_sha=sha(prev/'complete.json'))
    r.reset()
    check=pack(r,rows[:B]).data[0]
    d['check']=check_lm(r,check)
    p=pack(r,rows)
    tt=report['training'][k+str(h)if k=='initial'else k]
    assert [p.real,p.scored,p.padded]==[tt[0],tt[1],tt[-1]]
    d['train']=dict(fp=fp(rows),**p.describe())
    print('ready',dst.name,d['train'],now()-start,flush=True)
    trace=[];t0=now()
    for t,b in enumerate(p.data,1):
        trace.append(train_step(r,lambda:causal(r,b)[0].mean()))
        if t%128==0:print(t,torch.stack(trace[-128:]).mean(0).tolist(),now()-t0,flush=True)
    d['train_s']=now()-t0
    assert r.counts['steps']==STEPS and r.counts['train']==p.real and r.counts['train_padded']==p.padded
    arr=torch.stack(trace).cpu().numpy()
    assert arr.shape==(STEPS,2)and np.isfinite(arr).all()
    np.save(dst/'curve.npy',arr)
    del p
    r.net.eval()
    with torch.no_grad():d['saved']=causal(r,check,'eval')[0].cpu().tolist()
    r.save(dst/'adapter')
    d.update(curve=sha(dst/'curve.npy'),adapter=sha(dst/'adapter/adapter_model.safetensors'))
    meta(dst/'trained.json',d)
    print('trained',dst.name,now()-start,flush=True)
    test=[x['prompt']for x in fetch(s,'test')]
    assert len(test)==2240
    t0=now()
    pred,cost=decode(r,test,batch=64,limit=56)
    eos=r.tok.eos_token_id
    assert cost['truncated']==sum(eos not in v for v in pred['ids'])
    meta(dst/'answers.json',pred)
    d.update(test=sha(pick(s,'test')),prompts=fp(test),generated=cost,eos=eos,answers=sha(dst/'answers.json'),decode_s=now()-t0)
    print('decoded',cost,d['decode_s'],flush=True)
    t0=now()
    scores,q=observe(r,s)
    np.save(dst/'scores.npy',scores)
    d.update(probes=sha(pick(s,'probes')),scores=sha(dst/'scores.npy'),scoring=q,probe_s=now()-t0,
             seconds=now()-start,counts=r.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(dst/'complete.json',d)
    print('complete',dst.name,d['seconds'],d['counts'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=('olmo1','olmo7'))
    p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('history',type=int,choices=(0,1))
    p.add_argument('stage',choices=STAGES)
    run(p.parse_args())
