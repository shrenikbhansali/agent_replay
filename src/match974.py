"""Single-attempt replay with matched menu/output/example marginals, including paired zero losses.
See notes/974_pre.md. Source and every adapter deliberately verified on both nodes.
"""
import os,sys,time,sqlite3
from collections import Counter
from pathlib import Path
import numpy as np
import rehearse957 as h
import invent973 as invent
import follow972 as f
from rehearse957 import v,q,p,br,c,ap,l,read,put,ROOT,hx,sha,CAP,parse,dump
DOC=ROOT/"notes/974_pre.md"
VIEWS="FCEAXM"
RATES={"Agreement":0.,"Independent":.5,"Conflict":1.,"Tenth":.1,"Quarter":.25}
BASELINES={"B","AT","AS","AU","AD","U","T","Cold"}
def setup(a):
    if a in BASELINES:return "Base",None
    lang,kind=a.split("_")
    assert lang in ("Auto","Human") and kind in RATES
    return lang,RATES[kind]

def alias(m,b):
    s="97301";a="Alias"
    folder=c.dest(973,m,s,a);cert=folder/"checked.json";out=folder/"summary.json"
    z=read(cert);src=c.folder(973,m,s,a,z["gpu"])
    assert z["sealed"]==sha(src/"sealed.json") and z["summary"]==sha(out)
    j=read(src/"sealed.json")
    assert j["job"]==z["gpu"] and j["sig"]==invent.context(m,s,a)[-1]
    assert j["hashes"]==c.pins([src/"generations.json",src/"environment.json"])
    cross=read(out)["crosswalk"]
    assert read(invent.SOURCE)["menu"]==b["menus"][4]
    mapping={}
    for old,t in b["books"]["0"].items():
        domain,name=old.split(".");table=cross[domain]
        action=domain+"."+table["method"][name]
        fields={k:table["field"][k] for k in t["fields"]}
        assert len(set(fields.values()))==len(fields) and not set(fields.values())&set(fields)
        mapping[old]=dict(t,action=action,fields=fields)
    assert len({d["action"] for d in mapping.values()})==len(mapping)==23
    return mapping,[cert,out,src/"sealed.json",invent.SOURCE,invent.DOC]

def context(m,s,a):
    h.register(m)
    lang,rate=setup(a)
    b,d,proof,ref=q.context(m,s,"AT")
    files=[Path(__file__),DOC,Path(h.__file__),h.DOC,Path(v.__file__),v.DOC,Path(f.__file__),Path(invent.__file__)]
    w=d/"parent.safetensors"
    if lang=="Auto":
        book,src=alias(m,b)
        files.extend(src)
    elif lang=="Human":book=b["books"]["1"]
    else:
        book=None
        w,src=v.bundle(m,s,a)
        files.extend(src)
        if w:files.append(w)
    sig=dict(model=m,seed=s,arm=a,files={**ref["files"],**c.pins(files)})
    return b,d,w,book,sig

def select(tk,b,d,s):
    # The other three slots are deliberately blank so the selection cannot depend on them.
    gens=read(d/"generations.json")["wave1"][3::4]
    examples=b["wave1"]
    keep=l.grade(tk,gens,examples,views="L",cap=CAP)["strict"][:,0].tolist()
    inp=l.inputs(tk,[p.prompt(b,x,"L") for x in examples])
    def mask(arr):
        out=[None]*(4*len(examples))
        out[3::4]=arr
        return out
    items,stat=q.selected(tk,b,s,"AT",mask(gens),[[None,None,None,z] for z in keep],mask(inp))
    assert stat["observed"]==len(examples) and stat["accepted"]==stat["covered"]==sum(keep)
    assert all(y==[0,0,0,1] for x,y,t in items)
    return items,stat

def encode(b,items,book,rate):
    menus=[b["menus"][4],p.declarations(b,4,book)]
    assert menus[0]!=menus[1]
    steps=[];changed=[]
    for k in range(0,len(items),4):
        group=[]
        for x,_,tgt in items[k:k+4]:
            eg=p.retrieval(b,x,4)
            blocks=[v.block(eg),v.block(eg,book)]
            outputs=[tgt,h.convert_success(tgt,book)]
            assert blocks[0]!=blocks[1] and outputs[0]!=outputs[1]
            changed.append([x["key"],*outputs])
            for u in range(2):
                for j in range(2):
                    text="\n\n".join([p.HEAD,menus[u],blocks[j],"Dialogue:\n"+p.history(x)])
                    if u==j==0:assert text==p.prompt(b,x,"L")
                    weight=(rate if u!=j else 1.-rate)/2.
                    group.append((x["key"]+f"_{u}{j}",text,outputs[u],weight))
        steps.append(group)
    return steps,hx(changed)

def compare(rows):
    lengths=[0,0]
    for step in rows:
        assert len(step)%4==0
        for j in range(0,len(step),4):
            r=step[j:j+4]
            assert r[0][2]==r[1][2] and r[2][2]==r[3][2]
            assert Counter(r[0][1]+r[3][1])==Counter(r[1][1]+r[2][1])
            for i,k in [(0,1),(2,3),(0,2),(1,3)]:
                assert abs(r[i][-1]+r[k][-1]-.5)<1e-9
            for t in [1,2]:lengths[t-1]+=len(r[0][t])+len(r[3][t])
    return dict(common=hx([[(k,z,y) for k,z,y,w in row] for row in rows]),
                step_hash=hx(rows),twice_input=lengths[0],twice_output=lengths[1])

def trainset(tk,b,d,book,s,a):
    lang,rate=setup(a)
    if lang=="Base":return [],{}
    items,stat=select(tk,b,d,s)
    steps,yid=encode(b,items,book,rate)
    rows=l.tokenize(tk,steps)
    assert len(rows)==(stat["covered"]+3)//4
    return rows,dict(collect=stat,targets=yid,dictionary=hx(book),**compare(rows))

def render(b):
    base,info=v.design(b)
    current=[];legacy=[];shows=[]
    books=b["books"]
    assert len({t["action"] for d in books.values() for t in d.values()})==4*23
    menus={k:p.declarations(b,4,books[k]) for k in ("2","3")}
    for i,x in enumerate(b["dev_eval"]):
        row=info[i];ver=row["version"];other="3" if ver=="2" else "2"
        eg=p.retrieval(b,x,4)
        assert len(eg)==2 and [e["key"] for e in eg]==row["retrieved"]
        pos=int(hx(["mixed974",x["dialogue"]])[:8],16)%2
        row["old_pos"]=pos
        choices={"F":[],"E":["0"]*2,"A":["1"]*2,"C":[ver]*2,"X":[other]*2,
                 "M":[other if j==pos else ver for j in range(2)]}
        for k in "DL":legacy.append(p.prompt(b,x,k))
        for k in VIEWS:
            variants=choices[k]
            parts=[p.HEAD,menus[ver]]
            if variants:
                parts.append("Examples:\n"+"\n\n".join(v.exemplar(e,books[t]) for e,t in zip(eg,variants,strict=True)))
            parts.append("Dialogue:\n"+p.history(x))
            prompt="\n\n".join(parts)
            if k in "FCE":assert prompt==base[4*i+v.VIEWS.index(k)]
            current.append(prompt)
            shows.append([v.shift(e,books[t]) for e,t in zip(eg,variants)])
        assert len(set(current[-len(VIEWS):]))==len(VIEWS)
    return {"legacy":legacy,"current":current},info,shows

def prep(tk,b,d,book,s,a):
    rows,j=trainset(tk,b,d,book,s,a)
    raw,info,shows=render(b)
    ev={k:l.inputs(tk,ps) for k,ps in raw.items()}
    assert max(len(t) for group in ev.values() for t in group)+CAP<=4096
    return rows,ev,info,shows,dict(**j,eval_hash={k:hx(ids) for k,ids in ev.items()},version=hx(info))

EXTRA=("reconciled","demo_only","demo_method","demo_key","demo_key_anywhere")
def score(tk,gens,b,info,shows):
    n=len(b["dev_eval"])
    assert len(gens)==len(shows)==len(VIEWS)*n
    idx={t:v.crosswalk(b["books"][t]) for t in ("2","3")}
    legal={t:{k["action"] for k in b["books"][t].values()} for t in idx}
    fields={t:set().union(*(set(k["fields"].values()) for k in b["books"][t].values())) for t in idx}
    scores=[]
    for j,y in enumerate(gens):
        i=j//len(VIEWS);x=b["dev_eval"][i]
        ver=info[i]["version"];book=b["books"][ver]
        z=l.answer(tk,y,cap=CAP)
        older=v.assess(z,x,book,idx[ver])
        proposal=parse(z)
        nm,args=proposal
        a,u=f.translate(b,x,ver,proposal);true=v.shift(x,book)
        fix=a==true["action"] and u is not None and dump(u)==dump(true["args"])
        assert not older[0] or fix
        # Attribute invalid keys conservatively. An old alias matching any key
        # for the expected action in the current menu does not count.
        presented=shows[j]
        methods={t["action"] for t in presented}
        labels={k for t in presented for k in t["args"]}
        wrong_method=nm in methods-legal[ver]
        wrong_key=bool(set(args or {})&(labels-set(book[x["action"]]["fields"].values())))
        foreign_key=bool(set(args or {})&(labels-fields[ver]))
        scores.append(older+[fix,wrong_method or wrong_key,wrong_method,wrong_key,foreign_key])
    names=v.FIELDS+EXTRA
    mat=np.array(scores,dtype=int).reshape(n,len(VIEWS),len(names))
    return {k:mat[:,:,i] for i,k in enumerate(names)}

def assets(folder,train):
    names=["environment.json","generations.json"]+(["adapter.safetensors"] if train else [])
    return c.pins([folder/k for k in names])

def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    b,d,w,book,sig=context(m,s,a)
    assert not c.dest(974,m,s,a).exists()
    folder=c.folder(974,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,ev,info,shows,details=prep(q.r.CachedSize(engine.tok),b,d,book,s,a)
    print("collection",a,details,flush=True)
    bill={}
    if rows:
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
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,bill=bill,hashes=assets(folder,bool(rows)),
        seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,d,w,book,sig=context(m,s,a)
    folder=c.folder(974,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder,book is not None)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,info,shows,details=prep(tk,b,d,book,s,a)
    assert details==z["details"]
    if rows:l.checkbill(z["bill"],rows)
    else:assert z["bill"]=={}
    y=read(folder/"generations.json")
    assert set(y)==set(ev)
    g={"legacy":l.grade(tk,y["legacy"],b["dev_eval"],views="DL",cap=CAP),
       "current":score(tk,y["current"],b,info,shows)}
    result=dict(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),
                seconds=z["seconds"],prep_train_s=z["prep_train_s"],padded=z["bill"].get("padded",0),peak=z["peak"])
    for k,views in (("legacy","DL"),("current",VIEWS)):
        result[k]=dict(grades={name:y0.tolist() for name,y0 in g[k].items()},views=views,
                 levels=l.report(g[k],b["dev_eval"],views=views),inputs=sum(map(len,ev[k])),outputs=sum(map(len,y[k])))
    result["current"]["info"]=info
    print(a,result["legacy"]["levels"]["all"]["strict"],result["current"]["levels"]["all"]["exact"],flush=True)
    c.certify(folder,c.dest(974,m,s,a),result,job)

def pre(m,s="94301"):
    h.register(m)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for lang in ("Human","Auto"):
        a=lang+"_Conflict"
        b,d,w,book,sig=context(m,s,a)
        rows,ev,info,shows,details=prep(tk,b,d,book,s,a)
        # Recompute the other loss schedules on identical physical sequences.
        for rate in RATES.values():
            alt=[[(k,z,y,(rate if j%4 in (1,2) else 1.-rate)/2) for j,(k,z,y,w) in enumerate(step)] for step in rows]
            assert compare(alt)["common"]==details["common"]
        print(m,lang,details["collect"],"longest",max(len(t) for group in ev.values() for t in group),flush=True)
        for ver in ("1","2","3"):
            subjects=b["books"][ver]
            methods=sum(t["action"]==subjects[k]["action"] for k,t in book.items())
            shared={(t["service"],r) for k,t in book.items() for r,name in t["fields"].items() if subjects[k]["fields"][r]==name}
            print("overlap",ver,methods,len(shared),flush=True)
    # Test reconciliation using a complete set of current and obsolete responses.
    answers=[]
    for x,row in zip(b["dev_eval"],info,strict=True):
        now=row["version"];other="3" if now=="2" else "2"
        for name in [now,now,"0","1",other,other]:
            answers.append(v.shift(x,b["books"][name])["call"])
    ids=tk(answers,add_special_tokens=False).input_ids
    g=score(tk,[x+[tk.eos_token_id] for x in ids],b,info,shows)
    assert np.all(g["exact"][:,:2]) and not g["exact"][:,2:].any() and np.all(g["reconciled"])
    print("passed",m,flush=True)
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
