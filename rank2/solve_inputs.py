"""Re-use exactly the registered, grade-free Q/E/B user prompts at both archives."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from rank2 import span_enroll as s, helm_enroll as h, bag_stage as b
from rank2 import hotpot_inputs as hi
from rank2.hotpot_inputs import m,sha,atomic,hobj,ROOT,MAX_NEW,CAP
from rank2.encode import BASE

PLAN=ROOT/"prereg/rank2_solve.md"
TAGS=tuple(sorted(m.lm.MODELS))
ARMS="qeb"
SIZES={"nq":1000,"span":10556}
HOME=BASE/"solve"


def path(task,tag):
    assert __debug__ and task in SIZES and tag in TAGS
    return m.PUBLIC/f"solve_input_{task}_{tag}.json"


def pins(task,tag):
    files=[PLAN,Path(__file__),Path(hi.__file__),Path(m.__file__),m.path(tag)]
    if task=="span":
        files.extend([Path(s.__file__),s.MANIFEST])
    else:
        files.extend([Path(h.__file__),h.MANIFEST,Path(b.__file__),b.MANIFEST])
    return {str(f.resolve().relative_to(ROOT)):sha(f) for f in files}


def original(task):
    if task=="span":
        z,ids=s.enrollment()
        sources={a:(z,a) for a in ARMS}
    else:
        z,ids=h.enrollment()
        bag,ids2=b.enrollment()
        assert ids==ids2
        sources={"q":(z,"cq"),"e":(z,"ce"),"b":(bag,"b")}
    prompts={}
    bank=None
    for a,(src,k) in sources.items():
        filename=BASE/src["job"]/(k+".jsonl")
        assert not filename.is_symlink() and sha(filename)==src["suites"][k]["sha"]
        rows=[json.loads(line) for line in filename.read_bytes().splitlines()]
        assert len(rows)==len(ids["indices"])==SIZES[task]
        text,answers=zip(*rows)
        if bank is not None:
            assert answers==bank
        else:
            bank=answers
        assert all(isinstance(t,str) and t.startswith(h.stage.INSTRUCTION) for t in text)
        prompts[a]=text
    assert all(t.startswith(h.prompt("")) for t in prompts["q"])
    for a in "eb":
        for q,t in zip(prompts["q"],prompts[a]):
            assert t.startswith(h.stage.INSTRUCTION+"\n\nPassage: ")
            assert t.endswith(q[len(h.stage.INSTRUCTION):])
    return [t for a in ARMS for t in prompts[a]],ids


def describe(task,tag,x,meta):
    n=SIZES[task]
    a,b=x["tokens"],x["offset"]
    assert len(b)==3*n+1 and b[0]==0 and b[-1]==len(a) and int(a.min())>=0 and int(a.max())<meta["vocab"]
    assert x["raw"].shape==(3*n,)
    cap=min(CAP,meta["limit"])-MAX_NEW
    numbers={}
    for k,sizes,raw in zip(ARMS,np.diff(b).reshape(-1,n),x["raw"].reshape(-1,n)):
        assert np.array_equal(np.minimum(raw,cap),sizes)
        numbers[k]=dict(rows=n,tokens=int(sizes.sum()),max=int(raw.max()),clipped=int((raw>cap).sum()))
    blocks,native=hi.plans(tag,b)
    return dict(task=task,tag=tag,sig={k:hi.lm.sig(v) for k,v in x.items()},n=n,modes=ARMS,
                prompts=3*n,numbers=numbers,batches=sum(len(u) for u in blocks),
                blocks=len(blocks),schedule=hobj(blocks),native=hobj(native),seed=hi.SEED,cap=cap,
                new=MAX_NEW,limits=list(hi.limits(tag)),block=hi.BLOCK)


def load(task,tag,f=None):
    z=json.loads((f or path(task,tag)).read_bytes())
    assert z["pins"]==pins(task,tag)
    src=HOME/task/tag/"inputs.npz"
    assert not src.is_symlink() and z["sha"]==sha(src)
    with np.load(src,allow_pickle=False) as u:
        x=dict(u)
    meta=m.verify(tag)["meta"]
    assert z["spec"]==describe(task,tag,x,meta)
    return x,meta,z


def main(tag):
    assert tag in TAGS and __debug__
    job=os.environ["SLURM_JOB_ID"]
    os.environ["RAYON_NUM_THREADS"]=os.environ.get("SLURM_CPUS_PER_TASK","2")
    tok,meta=m.template(tag)
    assert m.verify(tag)["meta"]==meta
    for task in SIZES:
        before=pins(task,tag)
        inputs,ids=original(task)
        x=hi.encode(tag,tok,inputs,min(CAP,meta["limit"])-MAX_NEW)
        spec=describe(task,tag,x,meta)
        folder=HOME/task/tag
        folder.mkdir(exist_ok=True,parents=True)
        output=folder/"inputs.npz"
        if output.exists():
            with np.load(output,allow_pickle=False) as src:
                assert set(src)==set(x) and all(np.array_equal(src[k],v) for k,v in x.items())
        else:
            pending=folder/f"inputs.{job}.npz"
            np.savez(pending,**x)
            os.link(pending,output)
            pending.unlink()
        dest=BASE/job/path(task,tag).name
        assert not dest.exists() and before==pins(task,tag)
        atomic(dest,dict(job=job,pins=before,spec=spec,sha=sha(output),
                         source=hobj(inputs),order=hobj(ids["indices"])))
        load(task,tag,dest)
        print("PASS",task,tag,spec["blocks"],spec["numbers"],flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
