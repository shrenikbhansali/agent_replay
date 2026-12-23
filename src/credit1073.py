"""One attempt for each requested edit. Pair only equal earlier results in the log."""
import sqlite3,sys,os,time,itertools,tempfile,json
from collections import Counter,defaultdict
from pathlib import Path
import stock1072 as w
from stock1072 import q,l,br,ap,c,old,ROOT,read,hx,sha,parse,put,d,e,once,CAP
DOC=ROOT/"notes/1073_pre.md"
HERE=Path(__file__).resolve()
ARMS=("Replay","Split","Half","All","Flip","Coin","Pair","Any","NoDocs","Unrelated")
FIRST="\n\nEarlier tool documentation: "
SECOND="\n\nUser: "
def cold(m):
    fixture,stamp=w.context(m,"107201","Cold")
    dest=c.dest(1072,m,"107201","Cold")
    proof=read(dest/"checked.json")
    folder=c.folder(1072,m,"107201","Cold",proof["gpu"])
    trail=folder/("executed_"+proof["cpu"]+".json")
    seal=read(folder/"sealed.json")
    assert seal["sig"]==stamp and seal["job"]==proof["gpu"]
    assert proof["sealed"]==sha(folder/"sealed.json") and proof["summary"]==sha(dest/"summary.json")
    assert proof["executed"]==c.pins([trail]) and seal["hashes"]==w.assets(folder)
    pins={**stamp["files"],**seal["hashes"],**proof["executed"],**c.pins([folder/"sealed.json",dest/"checked.json",dest/"summary.json"])}
    return fixture,folder,dest,trail,pins
def context(m,s,a):
    assert 107301<=int(s)<=107309 and a in ARMS
    fixture,folder,dest,trail,pins=cold(m)
    return fixture,folder,dest,trail,dict(model=m,seed=s,arm=a,files={**pins,**c.pins([HERE,DOC])})
def collect(tk,fixture,folder,dest,trail,gate="approved"):
    seq=w.sequences(fixture)
    ids,design=w.encode_direct(tk,seq)
    summary=read(dest/"summary.json")
    assert all(design[n]==summary["design"][n] for n in ids)
    raw=read(folder/"generations.json")["practice"]
    tab=summary["panels"]["practice"]["Direct"]
    assert hx(raw)==tab["outputs"]
    budget=[len(x)+len(y) for x,y in zip(ids["practice"],raw,strict=True)]
    service=read(trail)
    calls=[w.valid(tk,t[0]["op"],y) for t,y in zip(seq["practice"],raw,strict=True)]
    assert w.score(seq["practice"],calls,budget,fixture,service)=={k:v for k,v in tab.items() if k!="outputs"}
    assert gate in ("approved","weak","valid")
    log=[]
    for j,(t,y,use) in enumerate(zip(seq["practice"],raw,tab["grades"][gate],strict=True)):
        earlier=fixture["records"][d.logged(*t)]
        assert earlier["nonempty"]
        row=(t[0]["op"],d.prompt(*t),earlier["sha"],y if use else None)
        log.append(row)
    assert sum(x[3] is not None for x in log)==sum(tab["grades"][gate])
    return log,seq,ids,design
def visible(tk,row):
    op,text,digest,answer=row
    start,history=text.split(FIRST);block,suffix=history.split(SECOND)
    docs,prev=block.split("\nEarlier call: ")
    user,active=suffix.split("\n\nCurrent tool documentation: ")
    head,body=prev.split(" ",1)
    params=json.loads(body)
    assert head==op and e.valid(op,params) and prev==d.form(op,params)
    unchanged=False
    if answer is not None:
        obs=w.valid(tk,op,answer)
        assert obs is not None
        unchanged=all(v==obs[k] for k,v in params.items() if k!=e.FIELD[op])
    return dict(op=op,header=start,block=block,tail=suffix,active=active,answer=answer,retained=unchanged,
                short=once.hidden(op,params,user),key=hx([digest,text]),digest=digest)
def groups(tk,log,s):
    bins=defaultdict(list)
    for row in log:
        r=visible(tk,row);bins[r["op"],r["digest"]].append(r)
    assert len(bins)==512 and all(len(v)==2 for v in bins.values())
    material=[];eligible=[];doubles=[];stats=defaultdict(Counter)
    for (op,digest),rows in bins.items():
        rows=sorted(rows,key=lambda r:r["key"])
        a,b=rows
        assert a["block"]!=b["block"] and a["tail"]!=b["tail"] and a["header"]==b["header"]
        n=sum(t["answer"] is not None for t in rows)
        stats[op]["n"+str(n)]+=1
        if not n:continue
        if n==2:
            doubles.append(digest)
            if a["active"]!=b["active"] and a["retained"] and b["retained"]:
                eligible.append(digest)
                stats[op]["eligible"]+=1
        material.append(dict(digest=digest,op=op,rows=rows,n=n))
    material.sort(key=lambda g:hx(["1073step",s,g["digest"]]))
    assert len(material)>=4
    ranked=sorted(eligible,key=lambda g:hx(["1073pair",s,g]))
    other=sorted(doubles,key=lambda g:hx(["1073any",s,g]))
    assert len(doubles)==len(set(doubles)) and set(ranked)<=set(doubles)
    return [material[i:i+4] for i in range(0,len(material),4)],ranked,other,{k:dict(v) for k,v in stats.items()}
def rotations(batch):
    bins=defaultdict(list)
    for j,g in enumerate(batch):bins[g["op"],g["n"]].append(j)
    donor=list(range(len(batch)))
    for group in bins.values():
        for x,y in zip(group,group[1:]+group[:1]):
            assert batch[x]["op"]==batch[y]["op"] and batch[x]["n"]==batch[y]["n"]
            donor[x]=y
    assert sorted(donor)==list(range(len(batch)))
    return donor
def mass(a,r,chosen,eligible,s):
    if a in ("NoDocs","Split","Unrelated"):return 0.5
    if a=="Pair":return .5*int(eligible)
    if a=="Flip":return 1.
    if a=="Coin":return float(int(hx(["1073coin",s,r["key"]]),16)%2)
    if a=="Replay":return 0.
    assert a in ("All","Half","Any")
    return float(chosen)
def bank(tk,log,s):
    batches,ranked,doubles,stats=groups(tk,log,s)
    keys=[r["key"] for b in batches for g in b for r in g["rows"]]
    assert len(keys)==len(set(keys))
    records=[];texts={}
    for b in batches:
        donor=rotations(b)
        row=[]
        for i,g in enumerate(b):
            h=b[donor[i]]
            def active(z):return [j for j,x in enumerate(z["rows"]) if x["answer"] is not None]
            def prepare(r,previous):
                text=r["header"]+FIRST+previous["block"]+SECOND+r["tail"]
                key=hx(text)
                assert texts.setdefault(key,text)==text
                return key
            for j,k in zip(active(g),active(h),strict=True):
                r=g["rows"][j];prior=g["rows"][1-j];other=h["rows"][1-k]
                short=hx(r["short"]);texts[short]=r["short"]
                vec=[prepare(r,prev) for prev in (r,prior,other)]+[short]
                row.append((r,vec,donor[i]!=i))
        records.append(row)
    tk_ids=l.inputs(tk,list(texts.values()))
    lookup=dict(zip(texts,tk_ids,strict=True))
    assert len(lookup)==len(set(map(tuple,tk_ids)))
    index={hx([digest,text]):(i,text) for i,(_,text,digest,_) in enumerate(log)}
    answers=[];audit=[]
    for step in records:
        target=[]
        for r,vec,moved in step:
            pos,actual=index[r["key"]]
            assert texts[vec[0]]==actual and log[pos][-1]==r["answer"]
            opts=[lookup[i] for i in vec]
            assert max(map(len,opts))+len(r["answer"])<=4096
            target.append((pos,r,opts,moved))
        answers.append(target)
        audit.append([(j,r["key"],r["answer"]) for j,r,opts,moved in target])
    common=dict(visible=hx(log),targets=hx(audit),stats=stats,eligible=len(ranked),doubles=len(doubles),
              questions=sum(len(b) for b in batches),order=hx([ranked,doubles]),entries=sum(map(len,answers)))
    return answers,ranked,doubles,common
def fingerprint(step,weighted):
    hist=Counter()
    for key,inp,out,z in step:
        weight=int(2*z) if weighted else 1
        if weight:
            for v in inp:hist[v]+=weight
    return hx(sorted(hist.items()))
def assign(data,a,s):
    steps,ranked,doubles,common=data
    eligible=set(ranked)
    k=len(ranked) if a=="All" else len(ranked)//2 if a in ("Half","Any") else 0
    chosen=set((doubles if a=="Any" else ranked)[:k])
    rows=[];changes=[];visits=0;unrelated=0;sign=[];active=[]
    for batch in steps:
        line=[];weights=[]
        for pos,r,opts,changed in batch:
            t=mass(a,r,r["digest"] in chosen,r["digest"] in eligible,s)
            i=3 if a=="NoDocs" else 0
            j=3 if a=="NoDocs" else 2 if a=="Unrelated" else 1
            if a=="Unrelated" and changed:unrelated+=1
            line.extend([(r["key"],opts[i],r["answer"],1.-t),(r["key"],opts[j],r["answer"],t)])
            weights.append([pos,t])
            visits+=t
        assert len({k for k,_,_,_ in line})*2==len(line)
        sign.append(fingerprint(line,False));active.append(fingerprint(line,True))
        rows.append(line);changes.append(weights)
    bill=l.summarize(rows)
    assert len(rows)==(common["questions"]+3)//4 and bill["n"]==2*bill["mass"]==2*common["entries"]
    if a in ("Half","Any","All","Replay"):
        assert visits==2*k and bill["nonzero"]==common["entries"]
    if a in ("Split","NoDocs","Unrelated"):assert visits==common["entries"]/2
    return rows,dict(**common,chosen=k,changed=visits,different=unrelated,physical=hx(sign),active=hx(active),
           expanded=hx([[(x,y,z) for x,y,z,_ in batch] for batch in rows]),schedule=hx(changes),
           histogram=dict(Counter(str(v) for b in rows for _,_,_,v in b)))
def prep(tk,m,s,a,fixture,folder,dest,trail):
    log,seq,ids,design=collect(tk,fixture,folder,dest,trail)
    data=bank(tk,log,s)
    rows,info=assign(data,a,s)
    if a in ("Half","Any","All","Pair","Unrelated"):
        base,meta=assign(data,"Split" if a=="Unrelated" else "Replay",s)
        for f in ("physical","active","targets"):assert info[f]==meta[f]
    panels=("test","word")
    return rows,{n:ids[n] for n in panels},dict(**info,evaluation={n:design[n] for n in panels})
def assets(f):return c.pins([f/t for t in ("adapter.safetensors","environment.json","generations.json")])
def evaluate(tk,fixture,ids,raw):
    seq=w.sequences(fixture,ids.keys());calls,cost=w.outputs(tk,seq,ids,raw)
    records=w.invoke(fixture,[w.action(t,a) for n,ys in calls.items() for t,a in zip(seq[n],ys,strict=True)])
    panels={n:dict(Direct=dict(**w.score(seq[n],ys,cost[n],fixture,records),outputs=hx(raw[n]))) for n,ys in calls.items()}
    return panels,records
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    fixture,folder,dest,trail,sig=context(m,s,a)
    assert not c.dest(1073,m,s,a).exists()
    f=c.folder(1073,m,s,a,job);f.mkdir(exist_ok=False)
    eng=br.init(m,s,f,None)
    rows,ids,details=prep(q.r.CachedSize(eng.tok),m,s,a,fixture,folder,dest,trail)
    print(m,s,a,l.summarize(rows),details["eligible"],details["changed"],flush=True)
    bill=l.train(eng,rows)
    ap.core.save(eng,f/"adapter.safetensors");t1=time.monotonic()
    raw={}
    for name,seq in ids.items():
        raw[name]=l.generate(eng,seq,cap=CAP)
        print(m,a,name,len(seq),round(time.monotonic()-t0,1),flush=True)
    put(f/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(f/"sealed.json",dict(job=job,sig=sig,steps=hx(rows),details=details,bill=bill,hashes=assets(f),
        seconds=time.monotonic()-t0,train=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    fixture,folder,dest,trail,sig=context(m,s,a)
    f=c.folder(1073,m,s,a,job);z=read(f/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==assets(f)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,details=prep(tk,m,s,a,fixture,folder,dest,trail)
    assert z["steps"]==hx(rows) and z["details"]==details
    l.checkbill(z["bill"],rows)
    panels,records=evaluate(tk,fixture,ids,read(f/"generations.json"))
    body=dict(details=details,panels=panels,train=z["train"],seconds=z["seconds"],peak=z["peak"],
        cost=l.summarize(rows),padded=z["bill"]["padded"])
    w.register(f,1073,job,m,s,a,body,records)
def pre(m,s="107301"):
    fixture,folder,dest,trail,sig=context(m,s,"Replay")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    log,seq,ids,design=collect(tk,fixture,folder,dest,trail)
    data=bank(tk,log,s)
    same={}
    for a in ARMS:
        rows,info=assign(data,a,s);bill=l.summarize(rows)
        if a!="NoDocs":assert same.setdefault("physical",info["physical"])==info["physical"]
        if a not in ("Unrelated","NoDocs"):assert same.setdefault("rows",info["expanded"])==info["expanded"]
        if a in ("Replay","Any","All","Half","Pair"):assert same.setdefault("active",info["active"])==info["active"]
        if a in ("Unrelated","Split"):assert same.setdefault("split",info["active"])==info["active"]
        if a in ("Half","All","Any") and info["chosen"]==0:assert same["replay"]==hx(rows)
        if a=="Replay":
            same["replay"]=hx(rows)
            shown={hx([digest,key]):(ids["practice"][j],y) for j,(op,key,digest,y) in enumerate(log) if y}
            actual={k:(pi,y) for t in rows for k,pi,y,v in t if v}
            assert shown==actual
        print(m,s,a,info["entries"],info["eligible"],info["changed"],info["different"],bill["nonzero"],flush=True)
    rows,ev,info=prep(tk,m,s,"Split",fixture,folder,dest,trail)
    baseline=read(folder/"generations.json")
    panels,records=evaluate(tk,fixture,ev,{k:baseline[k] for k in ev})
    g=read(dest/"summary.json")
    assert all(panels[k]["Direct"]==g["panels"][k]["Direct"] for k in ev)
    with tempfile.TemporaryDirectory(dir=ROOT/"runs") as tmp:w.receipt(Path(tmp),dict(panels=panels),records)
    print("passed",m,s,info["stats"],flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
