"""Train previous-call editing from the existing verified L trajectories."""
import os,sys,time,sqlite3
from pathlib import Path
from collections import Counter
import numpy as np
import retain979 as t
from retain979 import r,h,q,p,c,v,br,ap,l,read,put,ROOT,hx,sha,CAP,state
from match974 import parse,dump
f=state.f
DOC=ROOT/"notes/985_pre.md"
COUNT={"olmo13":[528,233,187,78],"gr8":[689,369,316,163],"o332":[581,263,216,98],
       "ms24":[629,305,255,121],"phi14":[608,286,237,108],"o37":[540,235,188,83],"olmo7":[491,195,153,60]}

def split(a):
    if a=="NoPrior":return a,None
    kind,rule=a.split("_")
    assert kind in ("Tail","Full","Hidden","Visible","Examples")
    return kind,r.RATES[rule]

def context(m,s,a):
    split(a)
    b,d,w,book,bundle,sig=t.context(m,s,"Auto_Anchor_Match")
    return b,d,w,book,bundle,dict(sig,arm=a,files={**sig["files"],**c.pins([Path(__file__),DOC,Path(t.__file__),t.DOC])})

def decode(z):
    meth,args=parse(dict(text=z,stopped=True,special=False))
    assert meth and args is not None and z==meth+" "+dump(args)
    return args

def linked(b,items):
    # No reference action, grade, argument or previous label is read from the dialogue.
    accepted={x["key"]:target for x,_,target in items}
    assert len(accepted)==len(items)
    prev={};links={};n=0
    for x in b["wave1"]:
        d=x["dialogue"];old=prev.get(d);prev[d]=x
        key=x["key"]
        if old is None or key not in accepted or old["key"] not in accepted:continue
        n+=1
        k=len(old["history"]);after=x["history"][k:]
        assert old["history"]==x["history"][:k] and after and after[-1][0]=="USER"
        text=f.canonical(" ".join(u for _,u in after))
        before=accepted[old["key"]];now=accepted[key]
        u=decode(before);z=decode(now)
        if not any(u.get(role)!=val for role,val in z.items()):continue
        hidden=sorted(role for role,val in z.items() if u.get(role)==val and f.canonical(val) and f.canonical(val) not in text)
        assert key not in links
        links[key]=dict(previous=old["key"],call=before,after=after,hidden=hidden)
    return links,dict(accepted=len(items),pairs=n,edits=len(links),hidden=sum(bool(t["hidden"]) for t in links.values()))

def encode(b,items,book,a):
    kind,rate=split(a)
    links,census=linked(b,items)
    def keep(k):
        if k not in links:return False
        unspoken=bool(links[k]["hidden"])
        return kind not in ("Hidden","Visible") or unspoken==(kind=="Hidden")
    source=[row for row in items if keep(row[0]["key"])]
    entries=[(x["key"],links[x["key"]],y) for x,_,y in source]
    assert len(source)>0
    common=dict(census=census,links=hx(entries),n_links=len(source),by_service=dict(Counter(x["service"] for x,_,_ in source)))
    menus=[b["menus"][4],p.declarations(b,4,book)]
    if kind=="Examples":
        steps,targets=r.encode(b,source,book,rate)
        return steps,dict(**common,targets=targets)
    steps=[];changed=[]
    for i in range(0,len(source),4):
        step=[]
        for x,_,target in source[i:i+4]:
            key=x["key"];meta=links[key]
            earlier=meta["call"]
            context=[earlier,h.convert_success(earlier,book)]
            outputs=[target,h.convert_success(target,book)]
            assert outputs[0]!=outputs[1] and context[0]!=context[1]
            changed.append([key,*outputs])
            dialogue="Dialogue:\n"+p.history(x if kind in ("Full","NoPrior") else dict(history=meta["after"]))
            for u in range(2):
                if kind=="NoPrior":
                    z="\n\n".join([p.HEAD,menus[u],dialogue])
                    step.append((key+"_"+str(u),z,outputs[u],.5));continue
                for j in range(2):
                    z="\n\n".join([f.GUIDE,menus[u],"Earlier successful call:\n"+context[j],dialogue])
                    step.append((key+f"_{u}{j}",z,outputs[u],(rate if u!=j else 1-rate)/2.))
        steps.append(step)
    return steps,dict(**common,targets=hx(changed))

def trainset(tk,b,d,book,m,s,a,pool=None):
    items,stat=r.select(tk,b,d,s) if pool is None else pool
    steps,j=encode(b,items,book,a)
    if s=="94301":assert list(j["census"].values())==COUNT[m],j["census"]
    rows=l.tokenize(tk,steps)
    assert len(steps)==(j["n_links"]+3)//4
    if a=="NoPrior":j.update(step_hash=hx(rows),common=hx([[(k,x,y) for k,x,y,w in step] for step in rows]))
    else:j.update(r.compare(rows))
    return rows,dict(**j,collect=stat,dictionary=hx(book))

def prep(tk,b,d,book,bundle,m,s,a):
    rows,j=trainset(tk,b,d,book,m,s,a)
    ids=l.inputs(tk,bundle[3])
    assert len(ids)==1670 and max(map(len,ids))+CAP<=4096
    return rows,ids,dict(**j,eval_hash=hx(ids))

def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,d,w,book,bundle,sig=context(m,s,a)
    assert not c.dest(985,m,s,a).exists()
    folder=c.folder(985,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,ev,details=prep(q.r.CachedSize(engine.tok),b,d,book,bundle,m,s,a)
    print("links",details["census"],a,len(rows),flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("trained",len(rows),round(t1-t0,2),flush=True)
    put(folder/"generations.json",l.generate(engine,ev,cap=CAP))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,bill=bill,hashes=r.assets(folder,True),
        seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,d,w,book,bundle,sig=context(m,s,a)
    folder=c.folder(985,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==r.assets(folder,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,details=prep(tk,b,d,book,bundle,m,s,a)
    assert details==z["details"]
    l.checkbill(z["bill"],rows)
    y=read(folder/"generations.json")
    result=state.state.analyze(bundle,y,tk)
    result.update(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),
        seconds=z["seconds"],prep_train_s=z["prep_train_s"],padded=z["bill"]["padded"],peak=z["peak"],
        inputs=sum(map(len,ev)),outputs=sum(map(len,y)),ids=details["eval_hash"])
    c.certify(folder,c.dest(985,m,s,a),result,job)

def weights(m,s,a):
    *_,sig=context(m,s,a)
    cert=c.dest(985,m,s,a)/"checked.json";z=read(cert)
    folder=c.folder(985,m,s,a,z["gpu"]);j=read(folder/"sealed.json")
    assert z["sealed"]==sha(folder/"sealed.json") and z["summary"]==sha(cert.with_name("summary.json"))
    assert j["job"]==z["gpu"] and j["sig"]==sig and j["hashes"]==r.assets(folder,True)
    return folder/"adapter.safetensors",[cert,folder/"sealed.json"]

def pre(m,s="94301"):
    b,d,w,book,bundle,sig=context(m,s,"Tail_Conflict")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    pool=r.select(tk,b,d,s)
    ids=l.inputs(tk,bundle[3])
    assert len(ids)==1670 and max(map(len,ids))+CAP<=4096
    common=None
    for base in ("Tail","Full","Hidden","Visible","Examples","NoPrior"):
        details=None
        for kind in (["Agreement","Conflict"] if base!="NoPrior" else [None]):
            a=base+"_"+kind if kind else base
            rows,j=trainset(tk,b,d,book,m,s,a,pool=pool)
            if details is not None:
                assert details=={k:v0 for k,v0 in j.items() if k!="step_hash"}
                continue
            details={k:v0 for k,v0 in j.items() if k!="step_hash"}
            sig=[j[k] for k in ["targets","links","n_links"]]
            if base=="Tail":common=sig
            if base not in ("Hidden","Visible"):assert sig==common
            print(m,a,j["census"],l.summarize(rows),flush=True)
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
