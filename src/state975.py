"""Run the locked 972 follow-up panel with a 974 matched-weight learner."""
import os,sys,time,sqlite3
from pathlib import Path
import match974 as match
import use972 as state
from use972 import f,c,read,sha,hx,ROOT,put,br,l,CAP
DOC=ROOT/"notes/975_pre.md"

def weights(m,s,a):
    if a in match.BASELINES:return state.weights(m,s,a)
    _,_,_,book,sig=match.context(m,s,a)
    cert=c.dest(974,m,s,a)/"checked.json";z=read(cert)
    folder=c.folder(974,m,s,a,z["gpu"])
    seal=folder/"sealed.json";wt=folder/"adapter.safetensors"
    assert z["sealed"]==sha(seal) and z["summary"]==sha(cert.with_name("summary.json"))
    q=read(seal)
    assert book is not None and q["sig"]==sig and q["job"]==z["gpu"] and q["hashes"]==match.assets(folder,True)
    return wt,[cert,seal]

def context(m,s,a):
    match.h.register(m)
    assert m in l.MODELS and 94301<=int(s)<=94303
    w,files=weights(m,s,a)
    panel=f.checked()
    for before,x,after,z in panel[2]:
        assert not f.grade(panel[0],(before,x,after,z),"L",(before["action"],before["args"]))["exact"]
    pins=c.pins([*match.v.files(m),Path(__file__),DOC,Path(state.__file__),Path(match.__file__),match.DOC,
        Path(f.__file__),f.DOC,f.MANIFEST,*files]+([w] if w else []))
    return panel,w,dict(files=pins,model=m,seed=s,arm=a)

def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    bundle,w,sig=context(m,s,a)
    assert not c.dest(975,m,s,a).exists()
    folder=c.folder(975,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    inputs=l.inputs(engine.tok,bundle[3])
    assert max(map(len,inputs))+CAP<=4096
    put(folder/"generations.json",l.generate(engine,inputs,cap=CAP))
    assert sig==context(m,s,a)[2]
    put(folder/"sealed.json",dict(sig=sig,job=job,inputs=hx(inputs),peak=torch.cuda.max_memory_allocated(),
        seconds=time.monotonic()-t0,hashes=c.pins([folder/"generations.json",folder/"environment.json"])),True)

def verify(job,m,s,a):
    bundle,w,sig=context(m,s,a)
    folder=c.folder(975,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job
    assert z["hashes"]==c.pins([folder/"generations.json",folder/"environment.json"])
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    inputs=l.inputs(tk,bundle[3])
    assert hx(inputs)==z["inputs"] and max(map(len,inputs))+CAP<=4096
    gens=read(folder/"generations.json")
    report=state.analyze(bundle,gens,tk)
    report.update(model=m,seed=s,arm=a,inputs=sum(map(len,inputs)),outputs=sum(map(len,gens)),ids=z["inputs"],seconds=z["seconds"])
    c.certify(folder,c.dest(975,m,s,a),report,job)

def pre(m,s="94301",a="B"):
    bundle,w,sig=context(m,s,a)
    assert len(bundle[3])==1670
    if a=="B":
        assert state.context(m,s,a)[1]==w
        print("matched",m,s,a,flush=True)
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
