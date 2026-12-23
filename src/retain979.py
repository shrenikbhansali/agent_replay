"""Study 979: condition the rehearsal target on availability of an authoritative menu."""
import os,sys,time,sqlite3
from pathlib import Path
from collections import Counter
import numpy as np
import sparse976 as sparse
from sparse976 import r,h,q,p,c,v,br,ap,l,read,put,ROOT,hx,sha,CAP,state
DOC=ROOT/"notes/979_pre.md"
def split(a):
    lang,plan,kind=a.split("_")
    assert lang in ("Auto","Tag","Mask","Human") and plan in ("Anchor","Twin","Lean","Old")
    assert kind in ("Match","Cross","Solo") or (plan=="Anchor" and kind=="Mix")
    return lang,plan,kind

def opaque(b):
    current=b["books"]["0"]
    code={}
    for svc in b["release"]:
        orig=sorted(k for k,v in current.items() if v["service"]==svc)
        fields=sorted({t for k in orig for t in current[k]["fields"]})
        methods={k:k.split(".")[0]+".f"+chr(i+97) for i,k in enumerate(sorted(orig,key=lambda x:hx(["979mask",svc,x])))}
        slots={k:"p"+chr(i+97) for i,k in enumerate(sorted(fields,key=lambda x:hx(["979mask",svc,x])))}
        assert len(slots)<=26
        for k in orig:
            z=current[k]
            code[k]=dict(z,action=methods[k],fields={t:slots[t] for t in z["fields"]})
    return {k:code[k] for k in current}

def context(m,s,a):
    lang,plan,kind=split(a)
    h.register(m)
    b,d,proof,src=q.context(m,s,"AT")
    w=d/"parent.safetensors"
    extra=[]
    if lang=="Auto":book,extra=r.alias(m,b)
    elif lang=="Tag":book=h.decorate(b,s,None,"Fixed")
    elif lang=="Mask":book=opaque(b)
    else:book=b["books"]["1"]
    assert len({t["action"] for t in book.values()})==len(book)
    assert all(len(set(t["fields"].values()))==len(t["fields"]) for t in book.values())
    bundle=state.f.checked()
    files=[Path(__file__),DOC,Path(sparse.__file__),sparse.DOC,Path(r.__file__),r.DOC,Path(h.__file__),h.DOC,
           Path(v.__file__),v.DOC,Path(r.invent.__file__),Path(state.__file__),state.DOC,
           Path(state.state.__file__),Path(state.f.__file__),state.f.MANIFEST,state.f.DOC,*extra]
    sig=dict(model=m,seed=s,arm=a,files={**src["files"],**c.pins(files)})
    return b,d,w,book,bundle,sig

def encode(b,book,items,s,a):
    lang,plan,kind=split(a)
    direct=set(sorted((x["key"] for x,_,_ in items),key=lambda k:hx(["979direct",int(s),k]))[:len(items)//2])
    menus=[b["menus"][4],p.declarations(b,4,book)]
    steps=[];exposure=Counter();labels=[]
    for start in range(0,len(items),4):
        step=[]
        for x,_,tgt in items[start:start+4]:
            k=x["key"]
            renamed=h.convert_success(tgt,book)
            assert renamed!=tgt
            eg=p.retrieval(b,x,4)
            examples=[v.block(eg),v.block(eg,book)]
            half=plan in ("Anchor","Twin")
            if half or k in direct:
                mass=.5 if half else 1.
                step.append((k+"_D",p.prompt(b,x,"D"),tgt,mass))
                labels.append([k,"D",tgt,mass])
                exposure["D"]+=1
                if not half:continue
            def add(i,j,w):
                bits=[p.HEAD,menus[i]]
                if j is not None:bits.append(examples[j])
                bits.append("Dialogue:\n"+p.history(x))
                z="\n\n".join(bits)
                if i==0 and j==0:assert z==p.prompt(b,x,"L")
                target=[tgt,renamed][i]
                step.append((k+f"_{i}{j}",z,target,w))
                labels.append([k,i,target,w])
                exposure[f"{i}{j}"]+=1
            for i in ([0,1] if plan=="Anchor" else ([0] if plan=="Old" else [1])):
                w=.25 if plan=="Anchor" else (.5 if half else 1.)
                if kind=="Mix":
                    add(i,0,w/2);add(i,1,w/2)
                elif kind=="Solo":add(i,None,w)
                else:add(i,i if kind=="Match" else 1-i,w)
        steps.append(step)
    return steps,dict(exposure=dict(exposure),targets=hx(labels),direct=hx(sorted(direct)) if plan in ("Lean","Old") else None)

def trainset(tk,b,d,book,s,a,selection=None):
    lang,plan,kind=split(a)
    items,stat=selection or r.select(tk,b,d,s)
    steps,details=encode(b,book,items,s,a)
    rows=l.tokenize(tk,steps)
    k=5 if kind=="Mix" else dict(Anchor=3,Twin=2,Lean=1,Old=1)[plan]
    assert len(rows)==(stat["covered"]+3)//4
    assert l.summarize(rows)["mass"]==len(items)
    assert l.summarize(rows)["n"]==len(items)*k
    for row in rows:
        assert len(row)%k==0
        assert all(sum(w for _,_,_,w in row[j:j+k])==1. for j in range(0,len(row),k))
    if plan=="Anchor" and kind in ("Match","Cross"):
        profile=[[hx(sorted(st[j+1][1]+st[j+2][1])) for j in range(0,len(st),3)] for st in rows]
        details["words"]=hx(profile)
    return rows,dict(collect=stat,dictionary=hx(book),step_hash=hx(rows),**details)

def prep(tk,b,d,book,bundle,s,a):
    rows,j=trainset(tk,b,d,book,s,a)
    raw,info,shows=r.render(b)
    raw["memory"]=bundle[3]
    ev={k:l.inputs(tk,ps) for k,ps in raw.items()}
    assert max(len(t) for group in ev.values() for t in group)+CAP<=4096
    return rows,ev,info,shows,dict(**j,eval_hash={k:hx(ids) for k,ids in ev.items()},version=hx(info))

def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    b,d,w,book,bundle,sig=context(m,s,a)
    assert not c.dest(979,m,s,a).exists()
    folder=c.folder(979,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,ev,info,shows,details=prep(q.r.CachedSize(engine.tok),b,d,book,bundle,s,a)
    print("collection",a,details,flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic()
    print("trained",len(rows),"steps",round(t1-t0,2),flush=True)
    gens={}
    for group,seqs in ev.items():
        gens[group]=l.generate(engine,seqs,cap=CAP)
        print(group,len(seqs),round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,bill=bill,hashes=r.assets(folder,True),
        seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,d,w,book,bundle,sig=context(m,s,a)
    folder=c.folder(979,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==r.assets(folder,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,info,shows,details=prep(tk,b,d,book,bundle,s,a)
    assert details==z["details"]
    l.checkbill(z["bill"],rows)
    y=read(folder/"generations.json")
    assert set(y)==set(ev)
    g={"legacy":l.grade(tk,y["legacy"],b["dev_eval"],views="DL",cap=CAP),
       "current":r.score(tk,y["current"],b,info,shows)}
    result=dict(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),seconds=z["seconds"],
                prep_train_s=z["prep_train_s"],padded=z["bill"]["padded"],peak=z["peak"])
    for k,views in (("legacy","DL"),("current",r.VIEWS)):
        result[k]=dict(grades={name:y0.tolist() for name,y0 in g[k].items()},views=views,
                 levels=l.report(g[k],b["dev_eval"],views=views),inputs=sum(map(len,ev[k])),outputs=sum(map(len,y[k])))
    result["current"]["info"]=info
    mem=state.state.analyze(bundle,y["memory"],tk)
    mem.update(inputs=sum(map(len,ev["memory"])),outputs=sum(map(len,y["memory"])),ids=details["eval_hash"]["memory"])
    result["memory"]=mem
    print(a,result["legacy"]["levels"]["all"]["strict"],result["current"]["levels"]["all"]["exact"],flush=True)
    c.certify(folder,c.dest(979,m,s,a),result,job)

def pre(m,s="94301"):
    h.register(m)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for lang in ("Auto","Tag","Mask","Human"):
        b,d,w,book,bundle,sig=context(m,s,lang+"_Anchor_Match")
        allitems,stat=r.select(tk,b,d,s)
        for plan in ("Anchor","Twin","Lean","Old"):
            n=len(allitems) if lang=="Auto" and plan=="Anchor" else 19
            sigs={};base=None
            for kind in ("Match","Cross","Solo")+(("Mix",) if plan=="Anchor" else ()):
                a=lang+"_"+plan+"_"+kind
                k=19 if kind in ("Solo","Mix") and n>19 else n
                rows,info=trainset(tk,b,d,book,s,a,(allitems[:k],{"covered":k}))
                sigs[kind]=info
                if kind=="Cross":
                    assert info["targets"]==sigs["Match"]["targets"]
                    if plan=="Anchor":assert info["words"]==sigs["Match"]["words"]
                if kind=="Solo" and k==n:assert info["targets"]==sigs["Match"]["targets"]
                if kind=="Cross":print(a,l.summarize(rows),flush=True)
        print(m,lang,"passed",flush=True)
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
