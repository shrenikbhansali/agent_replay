"""Five within-request intervention prompts scored on a verified-history student."""
import os,sys,time,sqlite3
from pathlib import Path
import numpy as np
import pair996 as prev
import probe1021 as student
from pair996 import CAP,c,br,l,probe,q,v,put,read,ROOT,sha,VIEWS,encode,score
DOC=ROOT/"notes/1028_pre.md"
def context(m,s,a):
    b,w,sig=student.context(m,s,a)
    files=[Path(__file__),DOC,Path(prev.__file__),prev.DOC,Path(probe.__file__)]
    return b,w,dict(sig,files={**sig["files"],**c.pins(files)})
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,sig=context(m,s,a)
    assert not c.dest(1028,m,s,a).exists()
    folder=c.folder(1028,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    ids,groups,info,details=encode(q.r.CachedSize(engine.tok),b)
    print(m,a,len(ids),sum(map(len,ids)),flush=True)
    put(folder/"generations.json",l.generate(engine,ids,cap=CAP))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,hashes=probe.assets(folder),
        seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,w,sig=context(m,s,a)
    folder=c.folder(1028,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==probe.assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,groups,info,details=encode(tk,b)
    assert details==z["details"]
    gens=read(folder/"generations.json");grades=score(tk,gens,b,info)
    print(m,a,VIEWS,np.array(grades["exact"]).sum(0),flush=True)
    result=dict(model=m,seed=s,arm=a,details=details,groups=groups,grades=grades,views=VIEWS,
         inputs=sum(map(len,ids)),outputs=sum(map(len,gens)),seconds=z["seconds"],peak=z["peak"])
    c.certify(folder,c.dest(1028,m,s,a),result,job)
def pre(m,s="94301"):
    assert CAP==prev.CAP
    b,w,sig=context(m,s,"T")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,groups,info,details=encode(tk,b)
    raw=read(c.dest(1001,m,s,"T")/"summary.json")
    assert details["original"]==raw["details"]["eval_hash"] and raw["current"]["info"]==info
    calls=[v.shift(x,b["books"][item["version"]])["call"] for x,item in zip(b["dev_eval"],info,strict=True)]
    gens=[a+[tk.eos_token_id] for a in tk(calls,add_special_tokens=False).input_ids for j in range(5)]
    out=score(tk,gens,b,info)
    assert np.array(out["exact"]).all() and not np.array(out["bad_key"]).any()
    print(m,"passed",sum(g["changed"] for g in groups),flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
