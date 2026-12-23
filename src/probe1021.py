"""Equivalent prefix probes on actual accepted replay and the matched-support control."""
import sqlite3,sys,os,time
from pathlib import Path
import effects988 as e
import update1011 as w
from update1011 import w10,u
from effects988 import br,ROOT,c,q,hx,l,put,read,assets,compute,encode,analyze
DOC=ROOT/"notes/1021_pre.md"

def context(m,s,a):
    if a in w.SWITCH or (len(a)==2 and a[0] in "TIU" and a[1] in "TIU"):
        module=w;num=w.study(a)
    else:
        u.split(a);module=u;num=1001
    b,_,book,folder,sig=module.context(m,s,a)
    src,proof=w10.previous(num,m,s,a,sig)
    adapter=src/"adapter.safetensors"
    files=[Path(__file__),DOC,Path(e.__file__),e.DOC,Path(w.__file__),Path(w10.__file__),*proof,adapter]
    return b,adapter,dict(model=m,seed=s,arm=a,files={**sig["files"],**c.pins(files)})
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,sig=context(m,s,a)
    assert not c.dest(1021,m,s,a).exists()
    folder=c.folder(1021,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,pos,meta,j=encode(q.r.CachedSize(engine.tok),b)
    print("plan",j,flush=True)
    obs=compute(engine,rows,pos)
    analyze(meta,pos,obs)
    put(folder/"probes.json",obs)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=j,hashes=assets(folder),seconds=time.monotonic()-t0,
        peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    b,w,sig=context(m,s,a)
    folder=c.folder(1021,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    rows,pos,meta,j=encode(q.r.CachedSize(c.get_tokenizer(m)),b)
    assert j==z["details"]
    result=analyze(meta,pos,read(folder/"probes.json"))
    result.update(model=m,seed=s,arm=a,details=j,seconds=z["seconds"],peak=z["peak"])
    c.certify(folder,c.dest(1021,m,s,a),result,job)
def pre(m,s="94301"):
    b,w,sig=context(m,s,"I")
    rows,pos,meta,j=encode(q.r.CachedSize(c.get_tokenizer(m)),b)
    print("plan",j,flush=True)
    analyze(meta,pos,[[1.,0.,1.5,idx[0]] for i,k,g,src,place,idx in pos])
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

