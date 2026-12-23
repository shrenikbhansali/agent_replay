"""Test indirect handoff transfer at fixed client, answer and literal transposition frequencies."""
import sys,sqlite3,time,os,itertools
from collections import Counter
from pathlib import Path
import prior1067 as old
from prior1067 import c,ROOT,br,l,q,ap,read,put,hx,sha,maps,receipt,CAP,d,server
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1088_pre.md"
ARMS=("Old","New","Chain","Direct","Left","Right","One","Four","Sixteen","SixtyFour","Chain2","Direct2")
PATTERNS={"Old":("CC","AB","BB","BA"),"New":("AA","CB","BB","BC"),
          "Left":("CA","AB","BB","BC"),"Right":("AC","CB","BB","BA")}
PAIRS=list(itertools.product(range(3),repeat=2))
CODES=["ABC"[u]+"ABC"[v] for u,v in PAIRS]
def context(m,s,a):
    assert a in ARMS
    task,ref,src,path,pins=old.history(m,s)
    return task,ref,src,path,dict(arm=a,model=m,seed=s,initial=sha(src/"adapter.safetensors"),
       files={**pins,**c.pins([DOC,HERE,old.HERE,old.DOC,Path(l.__file__),Path(ap.core.__file__)])})
def choose(a,n):
    if a in PATTERNS:return [a]*n
    if a in ("Direct","Direct2"):return ["Right"]*(n//2)+["Left"]*(n-n//2)
    k=min(n,{"One":1,"Four":4,"Sixteen":16,"SixtyFour":64,"Chain":n//2,"Chain2":n//2}[a])
    return ["New"]*k+["Old"]*(n-k)
def invariant(lines):
    # The previous header and call, current header with its own target, and prior literal with its
    # target are three different marginals. Two clients have identical BBOX semantics.
    fields=[sorted(row[i] for row in lines) for i in (0,1,2,3)]
    tokens=Counter(t for item in lines for t in item[4])
    out=Counter(t for item in lines for t in item[5])
    assert len(lines)==4 and len({tuple(row[4]) for row in lines})==4
    assert fields[3]==[0,0,1,1] and len(set(fields[1]))==3
    return hx([fields,sorted(tokens.items()),sorted(out.items())])
def bank(tk,m,s,task,ref,src,path):
    mats,ids,info=old.bank(tk,m,s,task,ref,src,path)
    seq=read(src/"generations.json")["practice"]
    text=[];data=[];requests=[];checks=[]
    for j,x in enumerate(task["practice"]):
        key=x["key"]
        ans=[seq[4*j],seq[4*j+3]]
        if not all(maps.valid(tk,y)==d.intended(x,0,k) for k,y in enumerate(ans)):continue
        assert all(y[-1]==tk.eos_token_id for y in ans)
        assert ans[0]!=ans[1]
        assert d.intended(x,0,0)==d.intended(x,0,2)
        for name,display in (("0old","old"),("0new","new")):
            for idx in range(3):
                v=d.obj(d.area(x,0),idx,x[display])
                if display=="new":assert v==maps.valid(tk,ans[int(idx==1)])
                requests.append((idx,v));checks.append((key,name,idx))
        data.append((key,ans))
        text.extend(d.prompt(x,0,u,v) for u,v in PAIRS)
    expected=[key for key,offers,y,yes in mats["exact"] if y[0] and y[3]]
    assert sorted(expected)==sorted(key for key,ans in data) and len(expected)>=4
    draws=server.dispatch(requests);evidence=[]
    for (key,name,idx),r in zip(checks,draws,strict=True):
        y=ref[key][name]
        assert server.equal(r,y[idx]) and server.equal(r,y[0]) and r["foreground"]>0
        evidence.append([key,name,idx,r["pixels"],r["dimensions"]])
    xx=l.inputs(tk,text)
    assert len(xx)==len(text)==9*len(data)==len(set(text))==len(set(map(tuple,xx)))
    table=[];invariants={};targets={};ids0={};lookup={x["key"]:x for x in task["practice"]}
    for j,(key,ans) in enumerate(data):
        lines={};rows=[]
        for t,(u,v) in enumerate(PAIRS):
            i=9*j+t;code=CODES[t];x=xx[i];y=ans[int(u==1)]
            assert len(x)+len(y)<=4096
            past,rest=text[i].split("\n\nUser: ")
            past=past.split("\n\nPrevious client: ")[1]
            prior=past.split("\nPrevious export: ")[1]
            current=rest.split("\n\nCurrent client: ")[1]
            assert current==d.heading(u) and past.startswith(d.heading(v))
            copy=int(d.obj(d.area(lookup[key],0),v,lookup[key]["old"])["BBOX"]==d.intended(lookup[key],0,u)["BBOX"])
            assert copy==int((v==1)==(u==1))
            lines[code]=(past,(current,hx(y)),(prior,hx(y)),copy,x,y)
            rows.append((key,x,y))
        for kind,pat in PATTERNS.items():
            selected=[lines[q] for q in pat]
            stamp=invariant(selected)
            assert stamp==invariants.setdefault(key,stamp)
            assert [r[3] for r in selected]==[1,0,1,0]
            assert [r[-1] for r in selected]==[ans[0],ans[0],ans[1],ans[1]]
        targets[key]=hx(ans);ids0[key]=hx(rows);table.append((key,rows))
    table.sort(key=lambda r:hx(["1088order",s,r[0]]))
    keys=[key for key,rows in table]
    meta=dict(**info,eligible=len(table),rendered=len(evidence),evidence=hx(evidence),answers=hx(targets),
        order=hx(keys),physical=hx(ids0),invariant=hx(invariants),prompts=hx(text))
    return table,ids,meta
def allocate(block,s,a):
    table,ids,meta=block
    salt=2 if a in ("Direct2","Chain2") else 1
    ranking=sorted((k for k,rows in table),key=lambda k:hx(["1088rank",s,salt,k]))
    kinds=dict(zip(ranking,choose(a,len(ranking)),strict=True))
    steps=[];edge=Counter();weighted=[]
    for j,(key,rows) in enumerate(table):
        if not j%4:steps.append([])
        kind=kinds[key]
        for code,row in zip(CODES,rows,strict=True):
            take=int(code in PATTERNS[kind])
            if take:edge[code]+=1
            steps[-1].append((*row,take*.5))
    for part in steps:
        weighted.append(hx([sorted(Counter(t for r in part if r[3] for t in r[h]).items()) for h in (1,2)]))
        assert sum(r[3] for r in part)*9==len(part)*2
    bill=l.summarize(steps);n=len(ranking)
    assert bill["steps"]==(n+3)//4 and bill["mass"]==2*n and bill["nonzero"]==4*n and bill["n"]==9*n
    assert sum(edge.values())==4*n and sum(edge[t] for t in ("AB","BA","BC","CB"))==2*n
    assert edge["AC"]+edge["CA"]==(n if a in ("Direct","Direct2","Left","Right") else 0)
    return steps,ids,dict(**meta,ranking=hx(ranking),allocation=hx(kinds),edges=dict(edge),hist=hx(weighted),
                    active=4*n,patterns=dict(Counter(kinds.values())))
def prep(tk,m,s,a,task,ref,src,path):
    return allocate(bank(tk,m,s,task,ref,src,path),s,a)
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    task,ref,src,path,sig=context(m,s,a)
    assert not c.dest(1088,m,s,a).exists()
    folder=c.folder(1088,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,src/"adapter.safetensors")
    tk=q.r.CachedSize(engine.tok)
    rows,ids,meta=prep(tk,m,s,a,task,ref,src,path)
    print(m,s,a,l.summarize(rows),meta["eligible"],meta["edges"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("fit",round(t1-t0,2),flush=True)
    raw={}
    for k,t in ids.items():
        raw[k]=l.generate(engine,t,cap=CAP)
        print("completed",k,len(t),round(time.monotonic()-t0,1),flush=True)
    put(folder/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,steps=hx(rows),design=meta,bill=bill,hashes=maps.assets(folder),
            seconds=time.monotonic()-t0,train=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,ref,src,path,sig=context(m,s,a)
    folder=c.folder(1088,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==maps.assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,meta=prep(tk,m,s,a,task,ref,src,path)
    assert z["steps"]==hx(rows) and z["design"]==meta
    l.checkbill(z["bill"],rows)
    table,rendered=maps.collect(tk,task,ref,ids,read(folder/"generations.json"))
    receipt.register(folder,1088,job,m,s,a,dict(details=meta,panels=table,train=z["train"],seconds=z["seconds"],
        peak=z["peak"],cost=l.summarize(rows),padded=z["bill"]["padded"]),rendered)
def pre(m,s="106601"):
    task,ref,src,path,sig=context(m,s,"Old")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    block=bank(tk,m,s,task,ref,src,path)
    invariant={};saved={}
    for a in ARMS:
        rows,ids,info=allocate(block,s,a)
        for k in ("eligible","invariant","physical","answers","order","active","hist","evidence","prompts"):
            assert invariant.setdefault(k,info[k])==info[k]
        assert invariant.setdefault("cost",l.summarize(rows))==l.summarize(rows)
        saved[a]=hx(rows)
        print(a,info["patterns"],info["edges"],flush=True)
    assert len(set(saved.values()))==len(saved)
    old.tempverify(tk,task,ref)
    print("passed",m,s,invariant["cost"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
