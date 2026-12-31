"""Checkpointed inference on immutable routing answers. Keep all numerical scores private."""
import os,time,sys,json
from pathlib import Path
import numpy as np
from rank2.rbench_encode import BASE,CAP,ROOT,atomic,load,sha,sig
from rank2.infer import hobj,batches,read_part,load_model,style_score

OUT=BASE/'routes/scored'
LIMIT=32768
BLOCK=96

def setup(tag,suite):
    x,rec=load(tag,suite)
    l=np.diff(x['offset'])
    assert 0<l.min()<=l.max()<=CAP and (x['tokens'][x['offset'][1:]-1]!=rec['tokens']['pad']).all()
    schedule=list(batches(l,LIMIT))
    assert np.array_equal(np.sort(np.concatenate(schedule)),np.arange(len(l)))
    plan=dict(tag=tag,suite=suite,source=rec['file'],inputs=rec['meta'],code=sha(Path(__file__)),
        scoring=sha(ROOT/'rank2/infer.py'),head=sha(Path(style_score.__file__)),
        pad=rec['tokens']['pad'],limit=LIMIT,block=BLOCK,batches=hobj(schedule),distinct=len(l),
        tokens=int(l.sum()),n=len(schedule),shards=(len(schedule)+BLOCK-1)//BLOCK)
    return x,schedule,plan

def process(tag,suite,model=None):
    folder=OUT/tag/suite
    x,sched,plan=setup(tag,suite)
    current=os.environ.get('SLURM_JOB_ID')
    if model is not None:
        assert current
        folder.mkdir(exist_ok=True,parents=True)
        if not (folder/'plan.json').exists():atomic(folder/'plan.json',plan)
        if model.config.pad_token_id is None:
            assert tag=='tulu'
            model.config.pad_token_id=plan['pad']
        assert model.config.pad_token_id==plan['pad'] and x['tokens'].max()<model.config.vocab_size
    assert json.loads((folder/'plan.json').read_text())==plan
    scores=np.full(plan['distinct'],np.nan,dtype=np.float32)
    jobs=set();files=[];seconds=0.
    for i in range(0,len(sched),BLOCK):
        block=sched[i:i+BLOCK]
        ids=np.concatenate(block).astype(np.int32)
        f=folder/f'block{i:06d}.npz'
        if not f.exists():
            assert model is not None
            start=time.monotonic()
            y=np.concatenate([style_score.score(model,x,b) for b in block])
            tmp=f.with_suffix('.part.npz')
            np.savez(tmp,ids=ids,values=y,key=hobj(plan),sig=sig(y),job=current,seconds=time.monotonic()-start)
            tmp.replace(f)
        y,job,elapsed=read_part(f,plan,ids)
        assert np.isnan(scores[ids]).all()
        scores[ids]=y;files.append(sha(f));jobs.add(job);seconds+=elapsed
        if model is not None and i%(BLOCK*3)==0:
            print('blocks',tag,suite,i,'of',len(sched),'elapsed',round(seconds,1),flush=True)
    assert len(files)==plan['shards'] and np.isfinite(scores).all()
    path=folder/'complete.json'
    output=dict(plan=plan,shas=hobj(files),produced=sig(scores),jobs=sorted(jobs))
    if not path.exists():
        assert model is not None
        import torch,transformers
        ids=np.random.default_rng(719302).choice(len(scores),size=48,replace=False)
        direct=np.concatenate([style_score.score(model,x,[i],native=True) for i in ids])
        parity=style_score.compare(scores[ids],direct)
        assert parity['correlation']>.98,parity
        result=dict(**output,seconds=seconds,parity=parity,audit_job=current,torch=str(torch.__version__),
                    transformers=transformers.__version__,memory=torch.cuda.max_memory_allocated(),
                    gpu=torch.cuda.get_device_name(0))
        atomic(path,result)
    report=json.loads(path.read_text())
    assert all(report[k]==v for k,v in output.items())
    assert report['parity']['n']==48 and report['parity']['correlation']>.98
    print('PASS',tag,suite,len(scores),plan['tokens'],round(seconds,2),report['parity']['correlation'],flush=True)
    return scores[x['ref']],x['raw'],report

def main(tag,*suites):
    import torch
    assert suites and __debug__ and len(set(suites))==len(suites)
    with torch.inference_mode():
        model=load_model(tag)
        for s in suites:
            process(tag,s,model)
    print('COMPLETE',os.environ['SLURM_JOB_ID'],tag,len(suites))
if __name__=='__main__':main(*sys.argv[1:])
