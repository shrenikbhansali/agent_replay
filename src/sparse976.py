"""Practical ablations of matched display training. See notes/976_pre.md."""
import os,sys,time,sqlite3
from pathlib import Path
from collections import Counter
import numpy as np
import match974 as r
import state975 as state
from match974 import h,q,p,c,v,br,ap,l,read,put,ROOT,hx,sha,CAP
DOC=ROOT/"notes/976_pre.md"
ARMS=("Match","Cross","Solo","Hide","Original","Sparse","Once","OnceMatch","Fields","Methods",
      "Role1","Role2","Half1","Half2")

def grouping(b):
    services=sorted(b["release"],key=lambda u:hx(["976services",u]))
    return {u:1+i//5 for i,u in enumerate(services)}

def context(m,s,a):
    assert a in ARMS
    b,d,w,book,src=r.context(m,s,"Auto_Conflict")
    bundle=state.f.checked()
    assert state.CAP==CAP
    files=[Path(__file__),DOC,Path(state.__file__),state.DOC,Path(state.state.__file__),Path(state.f.__file__),
           state.f.MANIFEST,state.f.DOC]
    sig=dict(model=m,seed=s,arm=a,files={**src["files"],**c.pins(files)})
    return b,d,w,book,bundle,sig

def encode(b,book,items,s,a):
    assert a in ARMS
    side=grouping(b)
    dictionaries=[b["books"]["0"],book]
    menus=[p.declarations(b,4,t) for t in dictionaries]
    one=a in ("Once","OnceMatch")
    sparse=set(sorted((x["key"] for x,_,_ in items),key=lambda k:hx(["976sparse",int(s),k]))[:round(len(items)*.10)])
    def design(x,y,i):
        if a in ("Cross","Once"):return 1-i
        if a in ("Match","OnceMatch"):return i
        if a=="Original":return 0
        if a=="Sparse":return 1-i if x["key"] in sparse else i
        if a.startswith("Half"):return 1-i if side[x["service"]]==int(a[-1]) else i
        if a.startswith("Role"):return 1-i if side[y["service"]]==int(a[-1]) else i
        if a=="Methods":return 2+i
        if a=="Fields":return 2+(1-i)
        raise KeyError(a)
    for i in range(2):
        dictionaries.append({op:dict(t,action=dictionaries[1-i][op]["action"]) for op,t in dictionaries[i].items()})
    steps=[];exposure=Counter();alls=[]
    for start in range(0,len(items),4):
        group=[]
        for x,y,tgt in items[start:start+4]:
            eg=p.retrieval(b,x,4)
            answers=[tgt,h.convert_success(tgt,book)]
            assert len(eg)==2
            indices=[int(hx(["976once",int(s),x["key"]])[:10],16)%2] if one else [0,1]
            for i in indices:
                parts=[p.HEAD,menus[i]]
                if a!="Solo":
                    examples=[]
                    for t in eg:
                        if a=="Hide":
                            examples.append(p.history(t))
                        else:
                            j=design(x,t,i);examples.append(v.exemplar(t,dictionaries[j]))
                            exposure[f"menu{i}_example{j}"]+=1
                    parts.append("Examples:\n"+"\n\n".join(examples))
                parts.append("Dialogue:\n"+p.history(x))
                text="\n\n".join(parts)
                if i==0 and a=="Match":assert text==p.prompt(b,x,"L")
                if i==0 and a=="Solo":assert text==p.prompt(b,x,"F")
                key=x["key"]+"_"+str(i)
                group.append((key,text,answers[i],1./len(indices)))
                alls.append([key,answers[i]])
        steps.append(group)
    return steps,dict(exposures=dict(exposure),targets=hx(alls),services=side)

def trainset(tk,b,d,book,s,a,selection=None):
    items,stat=selection or r.select(tk,b,d,s)
    steps,details=encode(b,book,items,s,a)
    rows=l.tokenize(tk,steps)
    assert len(rows)==(stat["covered"]+3)//4
    assert l.summarize(rows)["mass"]==len(items)
    assert l.summarize(rows)["n"]==len(items)*(1 if a in ("Once","OnceMatch") else 2)
    # Per-record input multiset check against the same fully aligned material.
    if a in ("Match","Cross","Sparse","Half1","Half2","Role1","Role2"):
        profile=[[hx(sorted(st[j][1]+st[j+1][1])) for j in range(0,len(st),2)] for st in rows]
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
    assert not c.dest(976,m,s,a).exists()
    folder=c.folder(976,m,s,a,job);folder.mkdir(exist_ok=False)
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
    folder=c.folder(976,m,s,a,job);z=read(folder/"sealed.json")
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
    c.certify(folder,c.dest(976,m,s,a),result,job)

def pre(m,s="94301"):
    h.register(m)
    b,d,w,book,bundle,sig=context(m,s,"Solo")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    items,stat=r.select(tk,b,d,s)
    fields={}
    # All arms on the same prespecified sample of old successes, full Match and Cross hashes.
    for a in ARMS:
        examples=items if a in ("Cross","Match") else items[:40]
        steps,out=encode(b,book,examples,s,a)
        tt=l.tokenize(tk,steps)
        assert max(len(ask)+len(answer) for step in tt for key,ask,answer,mass in step)<4096
        fields[a]=dict(output=out["targets"],bill=l.summarize(tt))
        if a in ("Cross","Match"):
            t=.0 if a=="Match" else 1.
            reference,_=r.encode(b,items,book,t)
            assert [[(i,y,mass) for k,i,y,mass in row] for row in steps]==[
                 [(i,y,mass) for k,i,y,mass in row if mass>0] for row in reference]
            profile=[[hx(sorted(st[j][1]+st[j+1][1])) for j in range(0,len(st),2)] for st in tt]
            fields[a]["profile"]=hx(profile)
        print(a,fields[a]["bill"],flush=True)
    assert fields["Match"]==fields["Cross"]
    assert fields["Once"]["output"]==fields["OnceMatch"]["output"]
    assert len({fields[a]["output"] for a in ARMS if a not in ("Once","OnceMatch","Match","Cross")})==1
    print("checks",m,s,"passed",flush=True)

if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
