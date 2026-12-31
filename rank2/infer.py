"""Score frozen input banks without reading their grades. Restartable batches."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
from rank2.acquire import ROOT,sha
from rank2.weights import verify
from rank2.encode import BASE, CAP, sig
from v4 import style_score

BLOCK=64
def hobj(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def save(p,j):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(j,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def inputs(tag,part):
    e=ROOT/f'rank2/evidence/{tag}_bank.json'
    info=json.loads(e.read_text())[part]
    with np.load(BASE/'encoded'/tag/(part+'.npz'),allow_pickle=False) as f:
        x=dict(f)
    assert {k:sig(v) for k,v in x.items()}==info['arrays']
    assert x['ref'].shape==(info['rows'],64)
    assert len(x['offset'])==info['unique_token_inputs']+1
    assert x['offset'][0]==0 and x['offset'][-1]==len(x['tokens'])
    length=np.diff(x['offset'])
    assert (length>0).all()
    assert np.array_equal(np.unique(x['ref']),np.arange(len(length)))
    return x,length

def batches(length,limit):
    ids=np.argsort(-length,kind='stable')
    ids=ids[length[ids]<=CAP]
    start=0
    while start<len(ids):
        take=min(64,int(limit//length[ids[start]]))
        assert take>0
        yield ids[start:start+take].tolist()
        start+=take

def describe(tag,part,limit,length):
    b=list(batches(length,limit))
    plan=dict(tag=tag,part=part,cap=CAP,batch_limit=limit,block=BLOCK,shards=(len(b)+BLOCK-1)//BLOCK,
              n=len(length),n_ok=int((length<=CAP).sum()),schedule=hobj(b),
              program=sha(Path(__file__)),head=sha(Path(style_score.__file__)),
              lock=sha(ROOT/f'rank2/evidence/{tag}_lock.json'),
              source=sha(ROOT/f'rank2/evidence/{tag}_bank.json'),
              protocol=sha(ROOT/'prereg/rank2_scoring.md'))
    return b,plan

def read_part(target,plan,ids):
    with np.load(target,allow_pickle=False) as a:
        assert a['key'].item()==hobj(plan) and np.array_equal(a['ids'],ids)
        s=a['values']
        assert s.shape==(len(ids),) and np.isfinite(s).all() and sig(s)==a['sig'].item()
        return s,str(a['job'].item()),a['seconds'].item()

def load_model(tag):
    import torch, transformers
    from transformers import AutoModelForSequenceClassification
    home=verify(tag)
    model,loading=AutoModelForSequenceClassification.from_pretrained(
        home,local_files_only=True,trust_remote_code=False,attn_implementation='sdpa',
        device_map={'':0},dtype=torch.bfloat16,use_safetensors=True,output_loading_info=True)
    if any(loading.get(k) for k in ['unexpected_keys','missing_keys','mismatched_keys','error_msgs']):
        raise ValueError('unexpected checkpoint keys')
    model.config.use_cache=False
    model.eval()
    assert model.config.num_labels==1 and model.score.weight.dtype==torch.bfloat16
    assert model.config.model_type in ('qwen3','llama')
    print(tag,torch.cuda.get_device_name(0),torch.__version__,transformers.__version__,flush=True)
    return model

def run(model,tag,part,limit):
    import torch,transformers
    current=os.environ['SLURM_JOB_ID']
    start=time.monotonic()
    x,l=inputs(tag,part)
    b,plan=describe(tag,part,limit,l)
    out=BASE/'outputs'/tag/str(limit)/part
    out.mkdir(parents=True,exist_ok=True)
    if (out/'plan.json').is_file():assert json.loads((out/'plan.json').read_text())==plan
    else:save(out/'plan.json',plan)
    assert int(x['tokens'].max())<model.config.vocab_size
    assert (x['tokens'][x['offset'][1:]-1]!=model.config.pad_token_id).all()
    scores=np.full(len(l),np.nan,dtype=np.float32)
    produced=set();hashes=[];secs=0.
    for i in range(0,len(b),BLOCK):
        subset=b[i:i+BLOCK]
        ids=np.concatenate(subset).astype(np.int32)
        target=out/f'part_{i:06d}.npz'
        if not target.exists():
            t=time.monotonic()
            s=np.concatenate([style_score.score(model,x,idx) for idx in subset])
            tmp=target.with_suffix('.tmp.npz')
            np.savez(tmp,ids=ids,values=s,key=hobj(plan),sig=sig(s),job=current,seconds=time.monotonic()-t)
            tmp.replace(target)
        data,job,seconds=read_part(target,plan,ids)
        assert np.isnan(scores[ids]).all()
        scores[ids]=data
        produced.add(job)
        secs+=seconds
        hashes.append(sha(target))
        if i%(BLOCK*4)==0:print(part,i,'of',len(b),'batches','seconds',round(secs,2),flush=True)
    assert np.array_equal(np.isfinite(scores),l<=CAP)
    selection=np.random.default_rng(719302).choice(np.flatnonzero(l<=CAP),size=48,replace=False)
    native=np.concatenate([style_score.score(model,x,[j],native=True) for j in selection])
    parity=style_score.compare(scores[selection],native)
    assert parity['correlation']>.98
    report=dict(plan=plan,sha=hobj(hashes),jobs=sorted(produced),gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),transformers=str(transformers.__version__),batch_seconds=secs,
        tokens=int(l[l<=CAP].sum()),produced=sig(scores),parity=parity,
        role=part,tag=tag,audit_job=current,peak=torch.cuda.max_memory_allocated())
    if not (out/'complete.json').exists():save(out/'complete.json',report)
    else:assert json.loads((out/'complete.json').read_text())['produced']==sig(scores)
    print('VERIFIED',part,plan['n_ok'],round(time.monotonic()-start,2),parity,flush=True)

def collect(tag,part,limit=32768):
    x,l=inputs(tag,part)
    b,plan=describe(tag,part,limit,l)
    out=BASE/'outputs'/tag/str(limit)/part
    meta=json.loads((out/'complete.json').read_text())
    assert meta['plan']==plan and meta['parity']['correlation']>.98
    scores=np.full(len(l),np.nan,np.float32); files=[]; jobs=set()
    for i in range(0,len(b),BLOCK):
        p=out/f'part_{i:06d}.npz'
        ids=np.concatenate(b[i:i+BLOCK]).astype(np.int32)
        s,j,_=read_part(p,plan,ids)
        assert np.isnan(scores[ids]).all()
        scores[ids]=s;files.append(sha(p));jobs.add(j)
    assert np.array_equal(np.isfinite(scores),l<=CAP)
    assert sorted(jobs)==meta['jobs'] and hobj(files)==meta['sha'] and sig(scores)==meta['produced']
    return scores[x['ref']],l[x['ref']],meta

def main():
    import torch
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('parts',nargs='+')
    ap.add_argument('--limit',type=int,default=32768)
    a=ap.parse_args()
    with torch.inference_mode():
        model=load_model(a.tag)
        for part in a.parts:run(model,a.tag,part,a.limit)
    print('COMPLETE',os.environ['SLURM_JOB_ID'])
if __name__=='__main__':main()
