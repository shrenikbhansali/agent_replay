"""Update only selected L successes on the unaided display. No D rollouts for selection."""
import sqlite3
import collections,sys,os,time,math
from pathlib import Path
import numpy as np
import surprise947 as s
from surprise947 import p,br,c,l,ap,read,put,ROOT,hx,sha,parse,dump
DOC=ROOT/"notes/948_pre.md"
TAGS=("Random","Conf","Loss","Gap","Keys","Regret","Border","GroupRandom","GroupKeys","Full")

def rank_key(f,tag,seed):
    if tag in ("Random","GroupRandom","Full"):value=0.
    elif tag=="Border":
        value=f["first_regret"] if f["errors"] else 1e5-f["d_margin"]
    else:
        value=-f[dict(Conf="l_loss",Loss="d_loss",Gap="gap",Keys="aid_decisions",
                      GroupKeys="aid_decisions",Regret="regret")[tag]]
    return value,hx(["rank948",int(seed),f["key"]])

def select(features,seed,tag):
    n=len(features);budget=n if tag=="Full" else n//4
    assert len({r["key"] for r in features})==n and budget>0
    order=sorted(features,key=lambda f:rank_key(f,tag,seed))
    if tag.startswith("Group"):
        counts=collections.Counter(x["action"] for x in features)
        quotas={k:budget*v//n for k,v in counts.items()}
        add=budget-sum(quotas.values())
        for k in sorted(counts,key=lambda k:(-(budget*counts[k]%n),hx(["quota948",k,int(seed)])))[:add]:
            quotas[k]+=1
        taken=collections.Counter();use=[]
        for f in order:
            k=f["action"]
            if taken[k]<quotas[k]:taken[k]+=1;use.append(f)
        assert all(taken[k]==quotas[k] for k in counts)
    else:use=order[:budget]
    assert len(use)==budget
    return use

def certificates(m,seed,task):
    dst=c.dest(947,m,seed,task)
    check=read(dst/"checked.json")
    assert check["summary"]==sha(dst/"summary.json")
    d=c.folder(947,m,seed,task,check["gpu"])
    assert check["sealed"]==sha(d/"sealed.json")
    z=read(d/"sealed.json")
    assert z["job"]==check["gpu"] and z["sig"]==s.context(m,seed,task)[-1]
    assert z["hashes"]==c.pins([d/"environment.json",d/"outputs.json"])
    return dst,check,d,z

def context(m,seed,task,tag):
    assert tag in TAGS
    b,src,q,cap,sig=s.context(m,seed,task)
    dst,_,teacher,z=certificates(m,seed,task)
    files=[*p.files(m),Path(s.__file__),s.DOC,Path(__file__),DOC,teacher/"sealed.json",
           dst/"checked.json",dst/"summary.json",src/"parent.safetensors"]
    sig=dict(task=task,seed=str(seed),model=m,tag=tag,source=c.pins(files))
    return b,src,dst,z["samples"],cap,sig

def prepare(tk,b,dst,samples,seed,task,tag,cap):
    # The selector never sees the diagnostic outcomes inside the same summary.
    features=read(dst/"summary.json")["features"]
    assert [t["key"] for t in features]==[t["key"] for t in samples]
    use=select(features,seed,tag)
    salt="order939" if task=="api" else "944order"
    use.sort(key=lambda t:hx([salt,int(seed),"shared",t["key"]]))
    replies={z["key"]:z["target"] for z in samples}
    display=l.prompt if task=="api" else None
    lessons=[]
    role_counts=collections.Counter()
    for f in use:
        x=b["wave1"][f["i"]]
        assert x["key"]==f["key"]
        nm,args=parse(l.answer(tk,replies[f["key"]],cap=cap))
        assert nm==f["action"] and args is not None
        text=display(x,"D",b) if task=="api" else p.prompt(b,x,"D")
        lessons.append((x["key"]+"_D",text,nm+" "+dump(args),1.))
        role_counts[f["first_role"]]+=1
    steps=[lessons[i:i+4] for i in range(0,len(lessons),4)]
    rows=l.tokenize(tk,steps)
    if task=="api":ev=l.inputs(tk,l.panel(b["dev_eval"],b))
    else:ev=l.inputs(tk,[p.prompt(b,x,v) for x in b["dev_eval"] for v in l.VIEWS])
    info=dict(accepted=len(features),selected=len(use),indices=[f["i"] for f in use],step_hash=hx(rows),
              first_roles=dict(role_counts),by_action=dict(collections.Counter(f["action"] for f in use)),eval_hash=hx(ev))
    return rows,ev,info

def run(m,seed,task,tag):
    import torch
    t=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    b,src,dst,samples,cap,sig=context(m,seed,task,tag)
    assert not c.dest(948,m,seed,tag).exists()
    d=c.folder(948,m,seed,tag,job);d.mkdir(exist_ok=False)
    engine=br.init(m,seed,d,src/"parent.safetensors")
    tk=br.replay.CachedSize(engine.tok)
    rows,ev,info=prepare(tk,b,dst,samples,seed,task,tag,cap)
    print("selected",tag,info["selected"],info["first_roles"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,d/"adapter.safetensors")
    elapsed=time.monotonic()-t
    put(d/"generations.json",l.generate(engine,ev,cap=cap))
    assert context(m,seed,task,tag)[-1]==sig
    put(d/"sealed.json",dict(job=job,sig=sig,info=info,bill=bill,
        hashes=c.pins([d/"adapter.safetensors",d/"generations.json",d/"environment.json"]),
        seconds=time.monotonic()-t,trained_at=elapsed,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,seed,task,tag):
    b,src,dst,samples,cap,sig=context(m,seed,task,tag)
    d=c.folder(948,m,seed,tag,job);z=read(d/"sealed.json")
    assert sig==z["sig"] and job==z["job"]
    assert z["hashes"]==c.pins([d/"adapter.safetensors",d/"generations.json",d/"environment.json"])
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    rows,ev,info=prepare(tk,b,dst,samples,seed,task,tag,cap)
    assert z["info"]==info
    l.checkbill(z["bill"],rows)
    gen=read(d/"generations.json")
    g=l.grade(tk,gen,b["dev_eval"],cap=cap)
    report=l.report(g,b["dev_eval"])
    print(tag,"all",report["all"]["strict"],"novel",report["novel"]["strict"],flush=True)
    res=dict(model=m,seed=seed,task=task,rule=tag,info=info,levels=report,
             grades={k:v.tolist() for k,v in g.items()},cost=l.summarize(rows),
             inputs=sum(map(len,ev)),outputs=sum(map(len,gen)),seconds=z["seconds"],trained_at=z["trained_at"])
    c.certify(d,c.dest(948,m,seed,tag),res,job)

def pre(m,seed,task):
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    b,src,dst,samples,cap,sig=context(m,seed,task,"Random")
    features=read(dst/"summary.json")["features"]
    for tag in TAGS:
        arr=select(features,seed,tag)
        assert arr==select(features[::-1],seed,tag)
        print(tag,len(arr),len(set(f["action"] for f in arr)),sum(f["errors"]>0 for f in arr))
    assert collections.Counter(x["action"] for x in select(features,seed,"GroupKeys"))==collections.Counter(x["action"] for x in select(features,seed,"GroupRandom"))
    for tag in ("Keys","Full"):
        rows,ev,info=prepare(tk,b,dst,samples,seed,task,tag,cap)
        assert info["selected"]==l.summarize(rows)["mass"]
        print(m,seed,task,tag,l.summarize(rows),flush=True)
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

