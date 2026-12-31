"""Follow-up direct solves. GPU slices on one archive and checkpoint at a time."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from rank2 import solve_inputs as inp, hotpot_generate as gen
from rank2.solve_inputs import m,BASE,HOME,MAX_NEW,atomic,sha,hobj


def report(task,tag):
    assert task in inp.SIZES and tag in inp.TAGS
    return m.PUBLIC/f"solve_generation_{task}_{tag}.json"


def setup(task,tag):
    x,meta,z=inp.load(task,tag)
    blocks,native=inp.hi.plans(tag,x["offset"])
    assert hobj(blocks)==z["spec"]["schedule"] and hobj(native)==z["spec"]["native"]
    plan=dict(task=task,tag=tag,input=sha(inp.path(task,tag)),spec=z["spec"],meta=meta,
              code=sha(Path(__file__)),engine=sha(Path(gen.__file__)))
    return x,meta,plan,blocks,native,HOME/task/tag/"results"


def run(task,tag,first=0,last=None):
    import torch
    x,meta,plan,blocks,native,folder=setup(task,tag)
    last=len(blocks) if last is None else last
    assert 0<=first<last<=len(blocks)
    gen.marker(folder,plan)
    model,cfg=gen.fetch_model(tag,meta)
    key=hobj(plan)
    with torch.inference_mode():
        for name,batches in gen.names(blocks,native,first,last):
            path=folder/name
            ids=sum(batches,[])
            if not path.exists():
                tic=time.monotonic()
                data=np.vstack([gen.generate(model,cfg,meta,x,b) for b in batches])
                gen.commit(path,ids,data,key,meta,time.monotonic()-tic)
            _,job,elapsed=gen.load(path,ids,key,meta)
            print("block",task,tag,name,last,len(blocks),job,round(elapsed,2),flush=True)
    assert sha(inp.path(task,tag))==plan["input"] and plan["engine"]==sha(Path(gen.__file__))
    print("PASS",task,tag,first,last,len(blocks),flush=True)


def collect(task,tag):
    x,meta,plan,blocks,native,folder=setup(task,tag)
    tok,identity=m.template(tag)
    assert meta==identity and plan==json.loads((folder/"plan.json").read_bytes())
    answers=np.full((plan["spec"]["prompts"],MAX_NEW),-2,dtype="<i4")
    key=hobj(plan)
    jobs=set()
    files={}
    elapsed=0.
    for name,chunk in gen.names(blocks,native):
        ids=sum(chunk,[])
        out,job,seconds=gen.load(folder/name,ids,key,meta)
        jobs.add(job)
        files[name]=sha(folder/name)
        if name=="native.npz":
            assert ids==native
            singleton=out
            cost=seconds
        else:
            assert np.all(answers[ids]==-2)
            answers[ids]=out
            elapsed+=seconds
    assert len(files)==len(blocks)+1 and set(files)=={f.name for f in folder.glob("*.npz")}
    end=gen.valid(range(len(answers)),answers,meta)
    sequence=gen.decode(tok,answers)
    check=gen.decode(tok,singleton)
    parity=dict(n=len(native),first=int((answers[native,0]==singleton[:,0]).sum()),
                sequence=int((answers[native]==singleton).all(1).sum()),
                text=int(sum(sequence[j]==v for j,v in zip(native,check))))
    print("parity",task,tag,parity,flush=True)
    assert len(native)==24 and parity["first"]>=21 and parity["text"]>=15
    panel,stats={},{}
    n=plan["spec"]["n"]
    for i,k in enumerate(inp.ARMS):
        sl=slice(i*n,i*n+n)
        text=panel[k]=sequence[sl]
        assert len(text)==n
        stats[k]=dict(n=n,blank=text.count(""),multiline=sum("\n" in x for x in text),
                      generated=int(end[sl].sum()),characters=sum(map(len,text)),sig=hobj(text),
                      reached_limit=int((~np.isin(answers[sl],meta["eos"]).any(1)).sum()))
    return panel,dict(plan=plan,files=files,jobs=sorted(jobs),seconds=elapsed,native_seconds=cost,
                      parity=parity,measures=stats,result=inp.hi.lm.sig(answers))


def read(task,tag,manifest=None):
    z=json.loads((manifest or report(task,tag)).read_bytes())
    _,_,plan,blocks,_,folder=setup(task,tag)
    assert z["plan"]==plan and z["job"].isdigit()
    assert len(z["files"])==len(blocks)+1 and all(sha(folder/k)==v for k,v in z["files"].items())
    file=BASE/z["job"]/f"{task}_{tag}.json"
    assert not file.is_symlink() and sha(file)==z["bank"]
    bank=json.loads(file.read_bytes())
    assert list(bank)==list(inp.ARMS)
    for arm,row in bank.items():
        assert hobj(row)==z["measures"][arm]["sig"] and len(row)==inp.SIZES[task]
    return bank,z


def verify(task,tag):
    job=os.environ["SLURM_JOB_ID"]
    folder=BASE/job
    panel,proof=collect(task,tag)
    file=folder/f"{task}_{tag}.json"
    dest=folder/report(task,tag).name
    assert not file.exists() and not dest.exists()
    atomic(file,panel)
    atomic(dest,dict(job=job,bank=sha(file),**proof))
    assert read(task,tag,dest)[0]==panel
    print("PASS full",task,tag,proof["parity"],proof["measures"],flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    if sys.argv[1]=="verify":
        verify(*sys.argv[2:])
    else:
        run(*sys.argv[1:3],*map(int,sys.argv[3:]))
