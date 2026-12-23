"""Separate transmission through the next data stream from persistence in student weights."""
import os,sys,time,sqlite3
from pathlib import Path
import update1011 as old
from update1011 import w10,f,u,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,CAP,dump,parse
DOC=ROOT/"notes/1025_pre.md"
ARMS={"TakeI":("T","I"),"TakeT":("I","T"),"KeepSwitch":("Switch","Switch"),
      "SwitchT":("Switch","T"),"TSwitch":("T","Switch"),"BaseT":("B","T"),"BaseI":("B","I")}
def context(m,s,a):
    learner,teacher=ARMS[a]
    b,w,book,src=w10.context(m,s,learner)
    _,w2,book2,src2=w10.context(m,s,teacher)
    assert book==book2 and (w==w2)==(teacher==learner)
    d,files=w10.previous(1010,m,s,teacher,src2,False)
    files.extend([d/"generations.json",DOC,Path(old.__file__),Path(__file__)])
    pins={}
    for z in [src["files"],src2["files"],c.pins(files)]:
        for path,h in z.items():assert pins.setdefault(path,h)==h
    return b,w,book,d,dict(model=m,seed=s,arm=a,files=pins,learner=learner,teacher=teacher,
                            student_sha=sha(w),teacher_sha=sha(w2))

def trainset(tk,b,book,folder,m,s,a):
    learner,teacher=ARMS[a]
    ids,details=w10.encode(tk,b,book)
    assert details==read(folder/"sealed.json")["details"]
    items,stats=w10.select(tk,b,book,ids,read(folder/"generations.json"),s)
    assert stats==read(c.dest(1010,m,s,teacher)/"summary.json")["table"]
    rows,j=old.trainset(tk,b,book,items,stats,"TT",s)
    assert j["assignment"]["support_shift"]==0
    return rows,dict(**j,learner=learner,teacher=teacher)

def prep(tk,b,book,folder,m,s,a):
    rows,j=trainset(tk,b,book,folder,m,s,a)
    raw,info,shows=r.render(b)
    ev={k:l.inputs(tk,ps) for k,ps in raw.items()}
    assert max(len(z) for group in ev.values() for z in group)+CAP<=4096
    return rows,ev,info,shows,dict(**j,eval_hash={k:hx(ids) for k,ids in ev.items()},version=hx(info))
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,book,source,sig=context(m,s,a)
    assert not c.dest(1025,m,s,a).exists()
    folder=c.folder(1025,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,ev,info,shows,details=prep(q.r.CachedSize(engine.tok),b,book,source,m,s,a)
    print(m,a,l.summarize(rows),details["assignment"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("trained",a,round(t1-t0,2),flush=True)
    gens={}
    for k,seqs in ev.items():
        gens[k]=l.generate(engine,seqs,cap=CAP)
        print(k,len(seqs),round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,bill=bill,hashes=r.assets(folder,True),
             seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,w,book,source,sig=context(m,s,a)
    folder=c.folder(1025,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==r.assets(folder,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,info,shows,details=prep(tk,b,book,source,m,s,a)
    assert details==z["details"]
    l.checkbill(z["bill"],rows)
    y=read(folder/"generations.json")
    assert set(y)==set(ev)
    g={"legacy":l.grade(tk,y["legacy"],b["dev_eval"],views="DL",cap=CAP),
       "current":r.score(tk,y["current"],b,info,shows)}
    result=dict(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),seconds=z["seconds"],
             prep_train_s=z["prep_train_s"],padded=z["bill"]["padded"],peak=z["peak"])
    for key,views in (("legacy","DL"),("current",r.VIEWS)):
        result[key]=dict(grades={name:t0.tolist() for name,t0 in g[key].items()},views=views,
                 levels=l.report(g[key],b["dev_eval"],views=views),inputs=sum(map(len,ev[key])),outputs=sum(map(len,y[key])))
    result["current"]["info"]=info
    print(a,result["legacy"]["levels"]["all"]["strict"],result["current"]["levels"]["all"]["exact"],flush=True)
    c.certify(folder,c.dest(1025,m,s,a),result,job)

def pre(m,s="94301",arms="TakeI,TakeT,BaseT,BaseI"):
    tk=q.r.CachedSize(c.get_tokenizer(m));seen={}
    for a in arms.split(","):
        b,w,book,d,sig=context(m,s,a)
        rows,j=trainset(tk,b,book,d,m,s,a)
        data=(j["step_hash"],j["collect"]["accepted"],j["common"])
        assert seen.setdefault(j["teacher"],data)==data
        print(m,a,l.summarize(rows),flush=True)
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
