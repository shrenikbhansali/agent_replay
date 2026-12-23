"""Learn two mutually valid positional conventions. Assess the meaning of every issued search."""
import os,sys,sqlite3,time,itertools
from pathlib import Path
import numpy as np
import parent991 as parent
import positions1058 as route
from parent991 import d,r,q,br,c,l,ap,ROOT,hx,read,put,sha,CAP,parse,dump
DOC=ROOT/"notes/1059_pre.md"
ARMS=("Matched","Mixed","Parent","Named")
CELLS=tuple(itertools.product((0,1),repeat=2))
EXEC=("result","wrong","opposite","empty","rejected","full")
def context(m,s,a):
    assert a in ARMS
    data=route.checked()
    docs,src,paths=parent.verified(m,s);weights=src/"parent.safetensors"
    files=[Path(__file__),DOC,route.OUT,Path(route.__file__),route.DOC,*parent.files(m),*paths,weights]
    for name in ("practice","teach"):
        assert data[name]==[x for x in docs[name] if x["service"] in route.SERVICES]
    return data,weights,dict(model=m,seed=s,arm=a,files={**route.pins(),**c.pins(files)})
def transfer(tk,train,s,a):
    if a in ("Parent","Named"):return []
    seq=CELLS if a=="Mixed" else ((0,0),(1,1))
    order=sorted(train,key=lambda x:hx(["1059train",s,x["key"]]))
    steps=[]
    for i,x in enumerate(order):
        if i%4==0:steps.append([])
        for cur,old in seq:
            prompt=route.prompt(x,cur,old)
            target=route.form(x["service"],route.target(x),cur)
            steps[-1].append((x["key"]+f"_{cur}_{old}",prompt,target,1/len(seq)))
    rows=l.tokenize(tk,steps)
    assert len(rows)==28 and l.summarize(rows)["mass"]==112
    return rows
def encode(tk,task,named=False):
    ids={};design={};panels=("A","Natural") if named else ("practice","A","Natural")
    for key in panels:
        raw=[]
        for x in task[key]:
            for w in range(2 if key=="A" else 1):
                if named:raw.append(r.prompt(x,0,"C",w,0,key!="A"))
                else:raw.extend(route.prompt(x,cur,prev,w) for cur,prev in CELLS)
        t=l.inputs(tk,raw)
        assert len(t)==len(task[key])*(2 if key=="A" else 1)*(1 if named else 4)
        assert max(map(len,t))+CAP<=4096
        ids[key]=t
        design[key]=dict(keys=hx([x["key"] for x in task[key]]),input_hash=hx(t),inputs=sum(map(len,t)),n=len(t))
    return ids,design
def compiler(proposal,cur):
    method,args=proposal
    s=next((s for s,v in route.NAME.items() if method==v),None)
    if s is None or args is None or not set(args)<=set(r.fields(s,0)) or not all(type(u)==str and u for u in args.values()):
        return "",None
    text=route.form(s,args,cur)
    out=r.parse_text(text)
    assert route.decode(out,cur)==(s,args)
    return out
def series(tk,xs,raw,key,named,engine):
    words=[parse(l.answer(tk,y,cap=CAP)) for y in raw]
    ptr=0;runs=[];supported=[];nworlds=2 if key=="A" else 1
    lookup={}
    if key!="practice":
        rows,_,_=r.checked(key)
        result,_=route.q.checked(engine,rows,key)
        lookup={x["key"]:sets for _,x,sets in result if x["service"]=="train"}
    for x in xs:
        calls=[];sets=lookup.get(x["key"])
        linked=bool(sets) and all(sets)
        supported.append(int(linked))
        for world in range(nworlds):
            if named:
                named_call=words[ptr];ptr+=1
            for cur,prev in CELLS:
                if named:prop=compiler(named_call,cur)
                else:prop=words[ptr];ptr+=1
                cell=route.grade(x,world,cur,prop)
                rev=route.grade(x,world,1-cur,prop)
                assert rev["valid"]==cell["valid"]
                cell.update(flipped=rev["exact"],flip_roles=rev["roles"])
                if linked:
                    original=route.lookup(engine,x,world,cur,prop,sets)
                    invert=route.lookup(engine,x,world,1-cur,prop,sets)
                    assert sum(original[k] for k in ("result","wrong","empty","rejected"))==1
                    assert original["opposite"]<=original["wrong"]
                    cell.update(original);cell.update({"flip_"+u:y for u,y in invert.items()})
                else:cell.update({pre+u:0 for pre in ("","flip_") for u in EXEC})
                calls.append(cell)
        if named:
            for j in range(nworlds):
                for k in ("valid","method","exact","result","reversed","wrong","opposite"):
                    assert len({i[k] for i in calls[4*j:4*j+4]})==1
        assert len(calls)==nworlds*4
        runs.append(calls)
    assert ptr==len(raw)
    bits={k:[[z[k] for z in t] for t in runs] for k in runs[0][0]}
    if key=="practice":
        assert np.asarray(bits["exact"]).shape==(232,4)
    else:assert sum(supported)==(154 if key=="A" else 96)
    return dict(grades=bits,linked=supported,tokens=sum(map(len,raw)),outputs=hx(raw))
def grade(tk,task,raw,named=False):
    engine=route.q.Catalog()
    return {k:series(tk,task[k],g,k,named,engine) for k,g in raw.items()}
def summary(table):
    out={}
    for k,data in table.items():
        q0=np.asarray(data["grades"]["exact"],float).reshape(len(data["linked"]),-1,4)
        out[k]=[round(q0[:,:,[0,3]].mean(),4),round(q0[:,:,[1,2]].mean(),4)]
    return out
def assets(folder,a):
    return c.pins([folder/u for u in ["environment.json","generations.json"]+(
                    ["adapter.safetensors"] if a in ("Matched","Mixed") else [])])
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];start=time.monotonic()
    task,weights,sig=context(m,s,a)
    assert not c.dest(1059,m,s,a).exists()
    folder=c.folder(1059,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,weights)
    tk=q.r.CachedSize(engine.tok)
    rows=transfer(tk,task["teach"],s,a)
    ids,meta=encode(tk,task,a=="Named")
    bill=None
    if rows:
        bill=l.train(engine,rows)
        ap.core.save(engine,folder/"adapter.safetensors")
    train=time.monotonic()-start
    print(m,a,len(rows),round(train,1),flush=True)
    raw={}
    for k,t in ids.items():
        raw[k]=l.generate(engine,t,cap=CAP)
        print(m,a,k,len(t),round(time.monotonic()-start,1),flush=True)
    put(folder/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,design=meta,steps=hx(rows),bill=bill,hashes=assets(folder,a),
               seconds=time.monotonic()-start,train=train,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,_,sig=context(m,s,a);folder=c.folder(1059,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["job"]==job and z["hashes"]==assets(folder,a) and z["sig"]==sig
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows=transfer(tk,task["teach"],s,a)
    ids,meta=encode(tk,task,a=="Named")
    assert z["steps"]==hx(rows) and z["design"]==meta
    if rows:l.checkbill(z["bill"],rows)
    else:assert z["bill"] is None
    raw=read(folder/"generations.json")
    assert raw.keys()==ids.keys() and all(len(t)==len(ids[k]) for k,t in raw.items())
    table=grade(tk,task,raw,a=="Named")
    print(m,a,summary(table),flush=True)
    c.certify(folder,c.dest(1059,m,s,a),dict(model=m,seed=s,arm=a,design=meta,panels=table,train=z["train"],
                     steps=z["steps"],seconds=z["seconds"],peak=z["peak"],cost=l.summarize(rows),
                     padded=z["bill"]["padded"] if rows else 0),job)
def examples(tk,task,named):
    raw={}
    for key in (("A","Natural") if named else ("practice","A","Natural")):
        texts=[]
        for x in task[key]:
            for w in range(2 if key=="A" else 1):
                if named:texts.append(d.form(x["service"],route.target(x,w),"H"))
                else:texts.extend(route.form(x["service"],route.target(x,w),cur) for cur,prev in CELLS)
        raw[key]=[a+[tk.eos_token_id] for a in tk(texts,add_special_tokens=False).input_ids]
    return raw
def pre(m,s="99101"):
    task,weights,sig=context(m,s,"Matched")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for a in ARMS:
        steps=transfer(tk,task["teach"],s,a)
        print(m,s,a,l.summarize(steps),flush=True)
    for named in (False,True):
        ids,meta=encode(tk,task,named)
        raw=examples(tk,task,named)
        table=grade(tk,task,raw,named)
        assert all(np.all(t["grades"]["exact"]) for t in table.values())
        assert np.all(table["A"]["grades"]["valid"]) and not np.any(table["A"]["grades"]["flipped"])
        for i in range(0,1600 if not named else 400,4 if not named else 1):
            assert len(raw["A"][i])<=CAP
        print(m,s,named,{k:len(t) for k,t in ids.items()},summary(table),flush=True)
    print(m,s,"passed",flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
