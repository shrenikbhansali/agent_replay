"""Rehearse an old success with a different surface vocabulary on menu-bearing turns."""
import sqlite3,os,sys,time
from pathlib import Path
import numpy as np
import revise945 as v
from revise945 import q,p,br,c,ap,l,read,put,ROOT,hx,sha,CAP,parse,dump
DOC=ROOT/"notes/957_pre.md"
FAMILIES=("Human","Fresh","Tag","Consistent","Fixed","Method","Field")
RULES=("U","T","AU","AT","AS","G")
def register(m):
    if m in ("phi14","ms24"):
        import wide956
        wide956.register()
def split(a):
    rule,family=a.split("_")
    assert rule in RULES and family in FAMILIES
    return rule,family

def decorate(b,seed,x,family):
    assert family in FAMILIES
    if family in ("Human","Fresh"):return b["books"]["1"]
    unit="fixed" if family=="Fixed" else x["key"]
    def rend(service,kind,text):
        if family in ("Method","Field") and kind!=family:return text
        n=int(hx(["tag957",int(seed),unit,service,kind,text])[:8],16)%100
        return text+f"_{n:02d}"
    out={}
    for orig,line in b["books"]["0"].items():
        s=line["service"]
        out[orig]=dict(line,action=rend(s,"Method",orig),fields={k:rend(s,"Field",k) for k in line["fields"]})
    return out

def convert_success(text,book):
    old,args=parse(dict(text=text,stopped=True,special=False))
    assert old in book and args is not None and text==old+" "+dump(args)
    y=v.shift(dict(action=old,args=args),book)
    assert sorted(args.values())==sorted(y["args"].values())
    back={u:k for k,u in book[old]["fields"].items()}
    assert {back[u]:val for u,val in y["args"].items()}==args
    return y["call"]

def encode(b,items,seed,rule,family):
    old,move=q.blocks(b,items,seed,rule)
    new=[];pairs=[]
    for start,step in enumerate(old):
        step2=[]
        for j,(x,y,tgt) in enumerate(items[4*start:4*start+4]):
            book=decorate(b,seed,x,family)
            menu=p.declarations(b,4,book)
            eg=p.retrieval(b,x,4)
            after=v.block(eg,book if family in ("Fresh","Consistent") else None)
            body="Dialogue:\n"+p.history(x)
            renamed=convert_success(tgt,book)
            for i,view in enumerate(l.VIEWS):
                id0,p0,t0,w=step[4*j+i]
                assert t0==tgt and id0==x["key"]+"_"+view
                if view in "DR":
                    step2.append((id0,p0,tgt,w))
                else:
                    prompt="\n\n".join([p.HEAD,menu]+([after] if view=="L" else [])+[body])
                    assert p0!=prompt
                    step2.append((id0,prompt,renamed,w))
            pairs.append((x["key"],tgt,renamed))
        assert [(k,w) for k,s,t,w in step2]==[(k,w) for k,s,t,w in step]
        new.append(step2)
    return new,dict(credit=hx([[(k,w) for k,s,t,w in row] for row in old]),old=hx(old),
                    targets=hx(pairs),changed=sum(a!=b for k,a,b in pairs),**move)

def context(m,s,a):
    rule,family=split(a)
    register(m)
    b,d,proof,ref=q.context(m,s,rule)
    files={**ref["files"],**c.pins([Path(__file__),DOC,Path(v.__file__),v.DOC])}
    return b,d,proof,dict(model=m,seed=s,arm=a,files=files)

def prep(tk,m,s,a,b,d,proof):
    rule,family=split(a)
    ok=read(proof.with_name("summary.json"))["wave1"]["grades"]["strict"]
    gens=read(d/"generations.json")["wave1"]
    assert l.grade(tk,gens,b["wave1"],cap=CAP)["strict"].tolist()==ok
    hist=p.panels(tk,b)
    items,stat=q.selected(tk,b,s,rule,gens,ok,hist["wave1"])
    steps,move=encode(b,items,s,rule,family)
    train=l.tokenize(tk,steps)
    assert len(train)==(stat["covered"]+3)//4
    prompts,info=v.design(b)
    ev={"legacy":hist["dev_eval"],"current":l.inputs(tk,prompts)}
    assert max(map(len,ev["current"]))+CAP<=4096
    return train,ev,info,dict(collect=stat,changes=move,step_hash=hx(train),
                              eval_hash={k:hx(ids) for k,ids in ev.items()})

def assets(d):
    return c.pins([d/f for f in ("environment.json","adapter.safetensors","generations.json")])

def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,d,proof,sig=context(m,s,a)
    assert not c.dest(957,m,s,a).exists()
    folder=c.folder(957,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,d/"parent.safetensors")
    rows,ev,info,details=prep(q.r.CachedSize(engine.tok),m,s,a,b,d,proof)
    print("collection",a,details["collect"],details["changes"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    print("trained",len(rows),"steps",round(time.monotonic()-t0,2),flush=True)
    gens={}
    for group,ids in ev.items():
        gens[group]=l.generate(engine,ids,cap=CAP)
        print(group,len(ids),round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,bill=bill,hashes=assets(folder),
        seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,d,proof,sig=context(m,s,a)
    f=c.folder(957,m,s,a,job)
    z=read(f/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(f)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,info,details=prep(tk,m,s,a,b,d,proof)
    assert details==z["details"]
    l.checkbill(z["bill"],rows)
    y=read(f/"generations.json")
    before=p.scores(tk,y["legacy"],b["dev_eval"],ev["legacy"])
    g=v.score(tk,y["current"],b,info)
    after=dict(info=info,grades={k:x.tolist() for k,x in g.items()},views=v.VIEWS,
               levels=l.report(g,b["dev_eval"],views=v.VIEWS),inputs=sum(map(len,ev["current"])),
               outputs=sum(map(len,y["current"])))
    print(a,before["levels"]["all"]["strict"],after["levels"]["all"]["exact"],flush=True)
    result=dict(model=m,seed=s,arm=a,legacy=before,current=after,details=details,cost=l.summarize(rows),
                seconds=z["seconds"],padded=z["bill"]["padded"],peak=z["peak"])
    c.certify(f,c.dest(957,m,s,a),result,job)

def pre(m,s="94301"):
    b,d,proof,sig=context(m,s,"U_Tag")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    oldmenu=b["books"]["0"]
    for v2 in ["2","3"]:
        curr=b["books"][v2];first=b["books"]["1"]
        print("v1 overlap",v2,"methods",sum(first[k]["action"]==u["action"] for k,u in curr.items()),
              "fields",sum(first[k]["fields"][f]==new for k,u in curr.items() for f,new in u["fields"].items()),flush=True)
    ok=read(proof.with_name("summary.json"))["wave1"]["grades"]["strict"]
    gens=read(d/"generations.json")["wave1"]
    hist=p.panels(tk,b)
    items,stat=q.selected(tk,b,s,"U",gens,ok,hist["wave1"])
    allrows=[]
    for family in FAMILIES:
        rows,move=encode(b,items,s,"U",family)
        assert not allrows or allrows[0][1]["credit"]==move["credit"]
        selected=rows if family=="Tag" else rows[:5]+rows[-2:]
        tokens=l.tokenize(tk,selected)
        print(m,family,move["changed"],"of",len(items),"train max",max(len(u)+len(a) for st in tokens for k,u,a,w in st),flush=True)
        allrows.append((rows[:1],move))
    assert allrows[0][1]["targets"]==allrows[1][1]["targets"]
    assert allrows[2][1]["targets"]==allrows[3][1]["targets"]
    for family in ("Tag","Human"):
        example=decorate(b,s,items[0][0],family)
        assert len({z["action"] for z in example.values()})==len(oldmenu)
        assert all(len(set(z["fields"].values()))==len(z["fields"]) for z in example.values())
    print("pre passed",m,flush=True)
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
