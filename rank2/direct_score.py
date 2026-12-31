"""Frozen instruction-model verdicts, with restart by immutable blocks."""
from pathlib import Path
import os,time,json,sys
import numpy as np
from rank2.direct_encode import OUT,load,verify,manifest,MODELS,ROOT,sha,sig,atomic
from rank2.infer import hobj,batches

TOKEN_LIMIT={'q314':32768,'ms24':24576,'o332':16384}
BLOCK=24
SEED=2026123174
RESULT=OUT/'scores'

def model_for(tag,z):
    import torch,transformers
    home=verify(tag,z)
    model=transformers.AutoModelForCausalLM.from_pretrained(home,local_files_only=True,
        trust_remote_code=False,use_safetensors=True,dtype=torch.bfloat16,device_map={'':0},
        attn_implementation='sdpa')
    assert model.config.model_type==MODELS[tag][1] and next(model.parameters()).is_cuda
    assert getattr(model.config,'logits_scaling',1) in (None,1.)
    model.eval()
    model.config.use_cache=False
    print('loaded',tag,torch.cuda.get_device_name(),torch.__version__,transformers.__version__,flush=True)
    return model

def score(model,x,config,ids,native=False):
    import torch
    lo=x['offset'][ids]
    length=x['offset'][np.asarray(ids)+1]-lo
    batch=np.full((len(ids),max(length)),config['pad'],dtype=np.int64)
    for i,(a,b) in enumerate(zip(lo,length)):
        batch[i,:b]=x['tokens'][a:a+b]
    device=next(model.parameters()).device
    v=torch.as_tensor(batch,device=device)
    if native:
        assert len(ids)==1
        logits=model(input_ids=v,attention_mask=torch.ones_like(v),
                     use_cache=False,logits_to_keep=1).logits[:,-1].float()
    else:
        # Causal right-padded batches. Future pads cannot affect the real end.
        h=model.model(input_ids=v,use_cache=False).last_hidden_state
        end=h[torch.arange(len(ids),device=device),torch.as_tensor(length-1,device=device)]
        logits=model.lm_head(end).float()
    assert logits.shape==(len(ids),model.config.vocab_size)
    pos,neg=config['labels']
    y=logits[:,pos].logsumexp(1);n=logits[:,neg].logsumexp(1)
    mass=(torch.logaddexp(y,n)-logits.logsumexp(1)).exp()
    z=torch.stack([y-n,mass],dim=1).cpu().numpy()
    assert np.isfinite(z).all() and z[:,1].min()>=0 and z[:,1].max()<1.0001
    return z

def setup(tag,task):
    x,z=load(tag,task)
    length=np.diff(x['offset'])
    sched=list(batches(length,TOKEN_LIMIT[tag]))
    assert np.array_equal(np.sort(np.concatenate(sched)),np.arange(len(length)))
    plan=dict(manifest=sha(manifest(tag)),code=sha(Path(__file__)),infer=sha(ROOT/'rank2/infer.py'),
              tag=tag,task=task,tokens=len(x['tokens']),rows=len(length),seed=SEED,
              limit=TOKEN_LIMIT[tag],block=BLOCK,batches=len(sched),schedule=hobj(sched),
              blocks=(len(sched)+BLOCK-1)//BLOCK)
    return plan,x,z,sched

def stored(path,ids,key):
    with np.load(path,allow_pickle=False) as part:
        y=part['value'];job=str(part['job'].item());seconds=float(part['seconds'].item())
        assert key==part['key'].item() and np.array_equal(part['ids'],ids)
        assert y.shape==(len(ids),2) and np.isfinite(y).all() and sig(y)==part['sig'].item()
        assert min(y[:,1])>=0 and max(y[:,1])<1.0001
        return y,job,seconds

def checkpoint(path,ids,value,key,elapsed):
    temp=path.with_suffix('.part.npz')
    np.savez(temp,ids=ids,value=value,sig=sig(value),key=key,
             job=os.environ['SLURM_JOB_ID'],seconds=elapsed)
    temp.replace(path)

def check(x,batch,single):
    assert len(batch)==len(single)==48
    a=batch[:,0];b=single[:,0]
    r=float(np.corrcoef(a,b)[0,1])
    assert r>=.98,(r,'native parity')
    u,v=np.triu_indices(len(batch),1)
    i=a[u]-a[v];j=b[u]-b[v]
    change=np.sign(i)!=np.sign(j)
    near=abs(j)<=.5
    return dict(pearson=r,mean_abs=float(abs(a-b).mean()),max_abs=float(abs(a-b).max()),
           pairs=len(i),changed=int(change.sum()),near=int(near.sum()),near_changed=int((change&near).sum()))

def process(tag,task,model=None,first=0,stop=None):
    plan,x,z,sched=setup(tag,task)
    return cached(tag,task,model,first,stop,plan,x,z,sched,RESULT/tag/task)

def cached(tag,task,model,first,stop,plan,x,z,sched,folder):
    writing=model is not None
    if stop is None:stop=plan['blocks']
    assert 0<=first<stop<=plan['blocks']
    if writing:
        folder.mkdir(exist_ok=True,parents=True)
        assert x['tokens'].max()<model.config.vocab_size
        if not (folder/'plan.json').exists():atomic(folder/'plan.json',plan)
    assert plan==json.loads((folder/'plan.json').read_text())
    key=hobj(plan)
    complete=(first==0 and stop==plan['blocks'])
    out=np.full((plan['rows'],2),np.nan,dtype=np.float32)
    hashes={};jobs=set();elapsed=0.
    conf=z['tokenizer']
    for i in range(first,stop):
        chunk=sched[i*BLOCK:(i+1)*BLOCK]
        ids=np.concatenate(chunk).astype('<i4')
        target=folder/f'part{i:04d}.npz'
        if not target.exists():
            assert writing
            start=time.monotonic()
            v=np.concatenate([score(model,x,conf,b) for b in chunk])
            checkpoint(target,ids,v,key,time.monotonic()-start)
        arr,job,seconds=stored(target,ids,key)
        assert np.isnan(out[ids]).all()
        out[ids]=arr;hashes[target.name]=sha(target);jobs.add(job);elapsed+=seconds
        if writing:print('block',tag,task,i,stop,plan['blocks'],round(elapsed,2),flush=True)
    # A disjoint worker that starts at zero also produces the singleton file.
    rng=np.random.default_rng(SEED)
    ids=np.sort(rng.choice(len(out),48,replace=False)).astype('<i4')
    native=folder/'native.npz'
    if first==0 and not native.exists():
        assert writing
        start=time.monotonic()
        v=np.concatenate([score(model,x,conf,[i],True) for i in ids])
        checkpoint(native,ids,v,key,time.monotonic()-start)
    if first==0:
        val,j,seconds=stored(native,ids,key)
        hashes[native.name]=sha(native);jobs.add(j);elapsed+=seconds
    if not complete:
        rec=dict(first=first,stop=stop,plan=plan,files=hashes,seconds=elapsed,jobs=sorted(jobs))
        mark=folder/f'portion{first:04d}-{stop:04d}.json'
        if not mark.exists():atomic(mark,rec)
        assert json.loads(mark.read_text())==rec
        print('PASS slice',tag,task,first,stop,plan['blocks'])
        return
    assert np.isfinite(out).all()
    parity=check(x,out[ids],val)
    mass=out[x['ref'],1]
    report=dict(plan=plan,files=hashes,seconds=elapsed,parity=parity,jobs=sorted(jobs),
                signal=sig(out),mean_mass=float(mass.mean()),median_mass=float(np.median(mass)),
                below_half=int((mass<.5).sum()),repeated=int(mass.size-len(out)))
    mark=folder/'complete.json'
    if not mark.exists():atomic(mark,report)
    else:
        prev=json.loads(mark.read_text())
        other=prev.pop('parity');here=report.pop('parity')
        assert prev==report and all(abs(other[k]-v)<1.e-9 for k,v in here.items())
        report['parity']=other
    print('PASS full',tag,task,plan['blocks'],parity)
    return out[x['ref']],report

def main(tag,task,*args):
    if args==('verify',):
        _,r=process(tag,task)
        path=ROOT/'.bench/rank2'/os.environ['SLURM_JOB_ID']
        atomic(path/f'direct_{tag}_{task}.json',r)
    else:
        import torch
        torch.manual_seed(SEED)
        with torch.inference_mode():
            z=json.loads(manifest(tag).read_text())
            model=model_for(tag,z)
            process(tag,task,model,*map(int,args))
if __name__=='__main__':main(*sys.argv[1:])
