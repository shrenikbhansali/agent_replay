"""Score the five frozen HELM panels together. Verify every shard before grading."""
from pathlib import Path
import json,os,sys,time
import numpy as np
from rank2 import helm_encode as e, direct_score as d, infer
from rank2.encode import BASE,sig
from rank2.acquire import ROOT,sha
from rank2.rbench_encode import atomic
from v4 import style_score

OUT=BASE/'helm/scores'
BLOCK=32

def report(tag):return e.DIR/f'helm_score_{tag}.json'

def schedule(tag,x,z):
    length=np.diff(x['offset'])
    limit=d.TOKEN_LIMIT.get(tag,32768)
    sched=list(infer.batches(length,limit))
    assert np.array_equal(np.sort(np.concatenate(sched)),np.arange(len(length)))
    assert x['ref'].shape==(z['rows']*len(e.SUITES),31)
    seeds=np.random.default_rng(e.SEED)
    samples={}
    for k,ix in e.rows(x,z['rows']).items():
        unique=np.unique(x['ref'][ix])
        assert len(unique)==z['cells'][k]['distinct']
        samples[k]=np.sort(seeds.choice(unique,size=48,replace=False)).astype('<i4')
    plan=dict(code=sha(Path(__file__)),infer=sha(Path(infer.__file__)),lm=sha(Path(d.__file__)),
              head=sha(Path(style_score.__file__)),tag=tag,tokens=len(x['tokens']),unique=len(length),
              seed=e.SEED,limit=limit,block=BLOCK,batches=len(sched),schedule=infer.hobj(sched),
              samples={k:sig(v) for k,v in samples.items()},blocks=(len(sched)+BLOCK-1)//BLOCK)
    return plan,sched,samples

def forward(tag,model,x,conf,ids,native=False):
    if tag in e.DIRECT:return d.score(model,x,conf,ids,native)
    assert tag in e.REWARDS and conf['pad']==model.config.pad_token_id
    s=style_score.score(model,x,ids,native)
    return np.column_stack([s,np.zeros_like(s)])

def process(tag,model=None,first=0,stop=None):
    assert __debug__
    x,z=e.read(tag)
    plan,sched,samples=schedule(tag,x,z)
    plan['encoded']=sha(e.target(tag))
    return run(tag,model,first,stop,x,z,plan,sched,samples,OUT/tag)

def run(tag,model,first,stop,x,z,plan,sched,samples,folder):
    writing=model is not None
    if stop is None:stop=plan['blocks']
    assert 0<=first<stop<=plan['blocks']
    if writing:
        folder.mkdir(exist_ok=True,parents=True)
        assert x['tokens'].max()<model.config.vocab_size
        if not (folder/'plan.json').exists():atomic(folder/'plan.json',plan)
    assert plan==json.loads((folder/'plan.json').read_text())
    out=np.full((plan['unique'],2),np.nan,dtype=np.float32)
    hashes={};jobs=set();elapsed=0.
    conf=z['tokenizer']
    def obtain(name,ids,chunks,native=False):
        nonlocal elapsed
        path=folder/(name+'.npz')
        key=infer.hobj([plan,name])
        if not path.exists():
            assert writing
            start=time.monotonic()
            values=np.concatenate([forward(tag,model,x,conf,g,native) for g in chunks])
            d.checkpoint(path,ids,values,key,time.monotonic()-start)
        arr,job,seconds=d.stored(path,ids,key)
        hashes[path.name]=sha(path);jobs.add(job);elapsed+=seconds
        return arr
    for j in range(first,stop):
        chunk=sched[j*BLOCK:(j+1)*BLOCK]
        ids=np.concatenate(chunk).astype('<i4')
        assert np.isnan(out[ids]).all()
        out[ids]=obtain(f'part{j:04d}',ids,chunk)
        if writing:print('block',tag,j,stop,plan['blocks'],round(elapsed,2),flush=True)
    native={}
    if first==0:
        for k,ids in samples.items():
            native[k]=obtain('native_'+k,ids,[[i] for i in ids],True)
    rec=dict(first=first,stop=stop,plan=plan,files=hashes,seconds=elapsed,jobs=sorted(jobs))
    if first!=0 or stop!=plan['blocks']:
        mark=folder/f'portion{first:04d}-{stop:04d}.json'
        if not mark.exists():atomic(mark,rec)
        assert json.loads(mark.read_text())==rec
        print('PASS slice',tag,first,stop,plan['blocks'])
        return
    assert np.isfinite(out).all()
    assert len(list(folder.glob('part*.npz')))==plan['blocks']
    assert len(list(folder.glob('native_*.npz')))==len(e.SUITES)
    details={}
    scores={}
    for k,ix in e.rows(x,z['rows']).items():
        ids=samples[k]
        p=d.check(x,out[ids],native[k])
        block=out[x['ref'][ix]]
        assert block.shape==(z['rows'],31,2)
        details[k]=dict(signal=sig(block),parity=p)
        if tag in e.DIRECT:
            mass=block[:,:,1]
            details[k].update(mean_mass=float(mass.mean()),median_mass=float(np.median(mass)),
                              below_half=int((mass<.5).sum()))
        scores[k]=(block[:,:,0].astype(float),x['raw'][ix])
    rec.update(signal=sig(out),cells=details)
    mark=folder/'complete.json'
    if not mark.exists():atomic(mark,rec)
    else:
        prev=json.loads(mark.read_text())
        for k in details:
            saved=prev['cells'][k]['parity']
            assert all(abs(v-saved[key])<1.e-9 for key,v in details[k]['parity'].items())
            details[k]['parity']=saved
        assert prev==rec
    print('PASS full',tag,plan['blocks'],min(v['parity']['pearson'] for v in details.values()))
    return scores,rec

def main(tag,*args):
    assert __debug__ and tag in e.TAGS
    if args==('verify',):
        _,rec=process(tag)
        atomic(BASE/os.environ['SLURM_JOB_ID']/report(tag).name,rec)
    elif args==('plan',):
        x,z=e.read(tag)
        print(json.dumps(schedule(tag,x,z)[0]))
    else:
        import torch,transformers
        torch.manual_seed(e.SEED)
        with torch.inference_mode():
            if tag in e.DIRECT:model=d.model_for(tag,json.loads(d.manifest(tag).read_text()))
            else:model=infer.load_model(tag)
            process(tag,model,*map(int,args))
            print('peak',torch.cuda.max_memory_allocated(),torch.__version__,transformers.__version__)
if __name__=='__main__':main(*sys.argv[1:])
