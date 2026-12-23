"""Counterfactual one-step decisions at each state actually visited in a five-wave history."""
import sys,os,time,sqlite3
from pathlib import Path
import numpy as np
import stream1049b as live
from stream1049b import f,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,CAP,dump,parse,registry,lit
DOC=ROOT/"notes/1053_pre.md"
def context(m,s,a):
    b,w,book,sig=live.context(m,s,a)
    dest=c.dest(1049,m,s,a)
    receipt=read(dest/"checked.json");origin=c.folder(1049,m,s,a,receipt["gpu"])
    z=read(origin/"sealed.json")
    assert z["sig"]==sig and z["job"]==receipt["gpu"] and z["hashes"]==live.assets(origin)
    assert receipt["sealed"]==sha(origin/"sealed.json") and receipt["summary"]==sha(dest/"summary.json")
    checkpoints=[w]+[origin/f"round{t}.safetensors" for t in range(1,5)]
    files=[Path(__file__),DOC,dest/"checked.json",dest/"summary.json",origin/"sealed.json",origin/"generations.json"]
    return b,checkpoints,book,origin,dict(model=m,seed=s,arm=a,files={**sig["files"],**z["hashes"],**c.pins(files)})
def prompts(tk,b,book,xs,position):
    offers=live.offer(tk,b,xs,book,position)
    alt=live.offer(tk,b,xs,book,[dict(z,lang=1-z["lang"]) for z in position])
    menus=[b["menus"][4],p.declarations(b,4,book)]
    names=[set(k["action"] for k in u.values()) for u in (b["books"]["0"],book)]
    assert len(names[0])==len(names[1])==23 and not names[0]&names[1]
    solo=[];warning=[];flags=[];aligned=[];crossed=[]
    for x,z,orig,other in zip(xs,position,offers,alt,strict=True):
        docs=p.retrieval(b,x,4)
        assert len(docs)==2 and orig!=other
        prev=v.block(docs,book if z["lang"] else None)
        shown=[t.split(" ",1)[0] for t in prev.split("\nCall: ")[1:]]
        assert len(shown)==2 and set(shown)<=names[z["lang"]]
        wrong=any(k not in names[z["menu"]] for k in shown)
        assert wrong==(z["menu"]!=z["lang"])
        flags.append(int(wrong))
        header=menus[z["menu"]]
        request="Dialogue:\n"+p.history(x)
        solo.append("\n\n".join([p.HEAD,header,request]))
        block=v.block(docs,book if not z["menu"] else None)
        warning.append("\n\n".join([p.HEAD+v.WARN,header,block,request]))
        aligned.append(other if wrong else orig)
        crossed.append(orig if wrong else other)
    group={"C":aligned,"X":crossed,"F":l.inputs(tk,solo),"W":l.inputs(tk,warning)}
    assert all(len(v0)==len(xs) and max(map(len,v0))+CAP<=4096 for v0 in group.values())
    return group,flags,offers
def setup(tk,b,book,origin,m,s,a):
    stream,rule=live.split(a)
    history=read(c.dest(1049,m,s,a)/"summary.json")
    acts=read(origin/"generations.json")["records"]
    waves=live.partition(b)
    batches=[];arr=[];source=[]
    for t,(xs,event,gens) in enumerate(zip(waves,history["trace"],acts,strict=True)):
        pos=live.layout(b,xs,s,stream,t)
        questions,mismatch,offered=prompts(tk,b,book,xs,pos)
        assert event["results"]["offers"]==hx(offered) and event["results"]["proposals"]==hx(gens)
        designs={k:dict(ids=hx(group),tokens=list(map(len,group))) for k,group in questions.items()}
        arr.append(dict(designs=designs,mismatch=mismatch,menu=[z["menu"] for z in pos],
                 original=hx(gens),previous=hx(offered),generated=list(map(len,gens))))
        batches.append(questions)
        source.append((xs,pos,gens,event["results"]))
    return batches,source,arr
def translated(nm,args,book,target):
    if not nm or args is None or not all(isinstance(z,str) for z in args.values()):return False
    # Resolve ambiguous fields in the namespace identified by the emitted method.
    main=book["action"];active=book["fields"]
    inv={v0:k for k,v0 in active.items()}
    if nm==main:pref,backup=inv,set(active)
    elif nm==target["action"]:pref,backup={k:k for k in active},set(inv)
    else:return False
    edits={}
    for k,v0 in args.items():
        if k in pref:canonical=pref[k]
        elif k in backup:canonical=k if nm==main else inv[k]
        else:return False
        if canonical in edits:return False
        edits[canonical]=v0
    return dump(edits)==dump(target["args"])
def mark(status,x,menu,book,registry0):
    name,args=parse(status)
    want=v.shift(x,book) if menu else x
    legal=False
    if name in registry0[menu] and args is not None:
        spec=registry0[menu][name];req={spec["fields"][k] for k in spec["required"]}
        legal=req<=set(args)<=set(spec["fields"].values()) and all(isinstance(k,str) for k in args.values())
    right=name==want["action"] and args is not None and dump(args)==dump(want["args"])
    patch=translated(name,args,book[x["action"]],x)
    assert not right or (legal and patch)
    return tuple(int(t) for t in (right,legal,patch,name==want["action"],name in registry0[1-menu]))
def refs(b,book):
    return [{u["action"]:u for u in t.values()} for t in (b["books"]["0"],book)]
def score(tk,b,book,source,arr,new):
    results=[];maps=refs(b,book)
    keys=("exact","valid","repair","method","opposite")
    for (xs,pos,gen,observed),meta,g in zip(source,arr,new,strict=True):
        assert len(xs)==len(gen) and set(g)=={"C","X","F","W"}
        panel={k:[] for k in (*g,"Issued","Repeat")};agreements=[]
        for i,(x,z,y) in enumerate(zip(xs,pos,gen,strict=True)):
            actual="X" if meta["mismatch"][i] else "C"
            assert actual==("X" if z["menu"]!=z["lang"] else "C")
            actions={k:t[i] for k,t in g.items()}
            actions["Repeat"]=actions[actual];actions["Issued"]=y;actions[actual]=y
            agreements.append(int(y==actions["Repeat"]))
            for k,proposal in actions.items():
                status=l.answer(tk,proposal,cap=CAP)
                hit=mark(status,x,z["menu"],book,maps)
                panel[k].append([*hit,len(proposal)])
        report={k:dict(zip((*keys,"tokens"),[list(t) for t in zip(*seq)],strict=True)) for k,seq in panel.items()}
        assert report["Issued"]["exact"]==observed["approved"]
        assert report["Issued"]["method"]==observed["method"]
        results.append(dict(scores=report,identical=agreements))
    return results
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,weights,book,origin,sig=context(m,s,a)
    assert not c.dest(1053,m,s,a).exists()
    folder=c.folder(1053,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,weights[0]);tk=q.r.CachedSize(engine.tok)
    batches,source,arr=setup(tk,b,book,origin,m,s,a)
    trace=[]
    for j,(checkpoint,designs) in enumerate(zip(weights,batches,strict=True)):
        if j:ap.core.loadweights(engine,checkpoint)
        trace.append({k:l.generate(engine,qs,cap=CAP) for k,qs in designs.items()})
        print(m,a,j+1,round(time.monotonic()-t0,1),flush=True)
    put(folder/"generations.json",trace)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,design=arr,hashes=f.assets(folder),
                  seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    b,weights,book,origin,sig=context(m,s,a)
    folder=c.folder(1053,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==f.assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    batches,source,arr=setup(tk,b,book,origin,m,s,a)
    assert z["design"]==arr
    raw=read(folder/"generations.json")
    for d0,g in zip(batches,raw,strict=True):
        assert set(g)==set(d0) and all(len(g[k])==len(d0[k]) for k in d0)
    trace=score(tk,b,book,source,arr,raw)
    result=dict(model=m,seed=s,arm=a,design=arr,trace=trace,seconds=z["seconds"],peak=z["peak"])
    print(m,a,{k:sum(trace[-1]["scores"][k]["exact"]) for k in ("Issued","C","X","F","W")},flush=True)
    c.certify(folder,c.dest(1053,m,s,a),result,job)
def pre(m,s="94301",a="One_Block"):
    b,weights,book,origin,sig=context(m,s,a)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    batches,source,arr=setup(tk,b,book,origin,m,s,a)
    maps=refs(b,book)
    for xs,pos,gens,observed in source:
        for x,z in zip(xs,pos,strict=True):
            def attempt(text):return mark(dict(text=text,stopped=True,special=False),x,z["menu"],book,maps)
            true=v.shift(x,book) if z["menu"] else x
            other=x if z["menu"] else v.shift(x,book)
            assert attempt(true["call"])[:3]==(1,1,1)
            assert attempt(other["call"])[:3]==(0,0,1)
            assert attempt("unknown {}")[:3]==(0,0,0)
            assert not attempt(true["action"]+" "+dump(dict(true["args"],fictional="X")))[2]
    repeat=score(tk,b,book,source,arr,[dict.fromkeys(("X","C","W","F"),u[2]) for u in source])
    assert sum(sum(t["identical"]) for t in repeat)==1038
    print(m,s,a,"passed",len(batches),flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

