"""Matched 974 direct and legacy prompts after training on 985 edits."""
import os,sys,time,sqlite3
from pathlib import Path
import edit985 as e
from edit985 import r,c,br,l,sha,read,put,q,hx,CAP,ROOT
DOC=ROOT/"notes/986_pre.md"

def context(m,s,a):
    w,proof=e.weights(m,s,a)
    b,d,_,_,src=r.context(m,s,"B")
    files=[Path(__file__),DOC,Path(e.__file__),e.DOC,w,*proof]
    return b,d,w,dict(model=m,seed=s,arm=a,files={**src["files"],**c.pins(files)})

def inputs(tk,b,d,s):
    rows,ev,info,shows,details=r.prep(tk,b,d,None,s,"B")
    assert not rows
    return ev,info,shows,details

def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,d,w,sig=context(m,s,a)
    assert not c.dest(987,m,s,a).exists()
    folder=c.folder(987,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    ev,info,shows,details=inputs(q.r.CachedSize(engine.tok),b,d,s)
    gens={}
    for group,seqs in ev.items():
        gens[group]=l.generate(engine,seqs,cap=CAP)
        print(group,len(seqs),round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,hashes=r.assets(folder,False),
        seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,d,w,sig=context(m,s,a)
    folder=c.folder(987,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==r.assets(folder,False)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ev,info,shows,details=inputs(tk,b,d,s)
    assert details==z["details"]
    y=read(folder/"generations.json")
    assert set(y)==set(ev)
    g={"legacy":l.grade(tk,y["legacy"],b["dev_eval"],views="DL",cap=CAP),
       "current":r.score(tk,y["current"],b,info,shows)}
    result=dict(model=m,seed=s,arm=a,details=details,seconds=z["seconds"],peak=z["peak"])
    for k,views in (("legacy","DL"),("current",r.VIEWS)):
        result[k]=dict(grades={name:y0.tolist() for name,y0 in g[k].items()},views=views,
                 levels=l.report(g[k],b["dev_eval"],views=views),inputs=sum(map(len,ev[k])),outputs=sum(map(len,y[k])))
    result["current"]["info"]=info
    print(a,result["legacy"]["levels"]["all"]["strict"],result["current"]["levels"]["all"]["exact"],flush=True)
    c.certify(folder,c.dest(987,m,s,a),result,job)

if __name__=="__main__":{"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
