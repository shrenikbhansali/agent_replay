"""Paired old and updated retrieval in a human-authored revised tool registry."""
import sqlite3
import os,sys,time
from pathlib import Path
import numpy as np
from collections import Counter
import replay944 as q
from replay944 import p,br,c,ap,l,read,put,ROOT,hx,sha,CAP,parse,dump
DOC=ROOT/"notes/945_pre.md"
VIEWS="FECW"
FIELDS=("exact","valid","method","old_method","old_exact","keys","aligned_method","aligned_keys",
        "aligned_exact","value_bag","legacy_keys","stopped","matching_args","well_formed_schema")
WARN="\nThe examples are from an earlier interface. Use only the current list of methods and argument names for your answer."

def versions(b):
    m={}
    for s in p.data.SERVICES:
        ids={x["dialogue"] for x in b["dev_eval"] if x["service"]==s}
        assert len(ids)==32
        z=sorted(ids,key=lambda i:hx(["revision945",i]))
        for j,d in enumerate(z):m[d]="2" if j<16 else "3"
    return m

def shift(x,book):
    a=book[x["action"]]
    new={a["fields"][k]:v for k,v in x["args"].items()}
    assert len(new)==len(x["args"])
    return dict(x,action=a["action"],args=new,call=a["action"]+" "+dump(new))

def exemplar(e,book=None):
    return p.history(e)+"\nCall: "+(shift(e,book)["call"] if book else e["call"])

def block(examples,book=None):
    return "Examples:\n"+"\n\n".join(exemplar(e,book) for e in examples)

def design(b):
    vmap=versions(b)
    books=b["books"]
    menus={v:p.declarations(b,4,books[v]) for v in ["2","3"]}
    out=[];info=[]
    for x in b["dev_eval"]:
        version=vmap[x["dialogue"]];book=books[version]
        examples=p.retrieval(b,x,4)
        info.append(dict(version=version,match=int(any(e["action"]==x["action"] for e in examples)),
                         domain=int(any(e["service"]==x["service"] for e in examples)),
                         retrieved=[e["key"] for e in examples]))
        before=block(examples)
        after=block(examples,book)
        assert before==p.context_display(b,x,4) and before!=after
        for v in VIEWS:
            sections=[p.HEAD+(WARN if v=="W" else ""),menus[version]]
            if v!="F":sections.append(after if v=="C" else before)
            sections.append("Dialogue:\n"+p.history(x))
            out.append("\n\n".join(sections))
    assert len(info)==730 and len(out)==2920
    return out,info

def crosswalk(book):
    invited={q["action"]:k for k,q in book.items()}
    assert not (set(invited)&set(book)) and len(invited)==len(book)
    return {**{k:k for k in book},**invited}

def convert(nm,u,book,index):
    op=index.get(nm)
    if op is None or u is None:return None,None
    change=book[op]["fields"]
    now=set(change.values())
    result={}
    for k,v in u.items():
        # One v3 label (category) has a different role in the two namespaces.
        # Resolve a collision in favor of the method's version.
        target=change[k] if k in change and (nm==op or k not in now) else k
        if target in result:return book[op]["action"],None
        result[target]=v
    return book[op]["action"],result

def assess(response,x,book,idx):
    nm,u=parse(response)
    target=shift(x,book)
    method=nm==target["action"]
    old=nm==x["action"]
    valid=bool(nm and u is not None)
    exact=method and valid and dump(u)==dump(target["args"])
    obsolete=old and valid and dump(u)==dump(x["args"])
    y,v=convert(nm,u,book,idx)
    translated=y==target["action"] and v is not None
    equal=translated and dump(v)==dump(target["args"])
    present=set(book[x["action"]]["fields"].values())
    assert not (exact or obsolete) or equal
    matched=valid and (old or method)
    recognized=valid and nm in idx and nm!=idx[nm]
    if recognized:
        spec=book[idx[nm]]
        new=set(spec["fields"].values())
        required={spec["fields"][k] for k in spec["required"]}
        legal=required<=set(u)<=new and all(isinstance(t,str) for t in u.values())
    else:legal=False
    return [exact,valid,method,old,obsolete,method and valid and set(u)==set(target["args"]),
            matched,translated and set(v)==set(target["args"]),equal,
            matched and sorted(map(dump,u.values()))==sorted(map(dump,x["args"].values())),
            matched and bool((set(u)&set(book[x["action"]]["fields"]))-present),response["stopped"],
            valid and dump(u)==dump(target["args"]),legal]

def score(tk,gens,b,info):
    indices={v:crosswalk(b["books"][v]) for v in ["2","3"]}
    assert len(gens)==len(info)*len(VIEWS)
    mat=[]
    for i,y in enumerate(gens):
        j=i//len(VIEWS);v=info[j]["version"]
        mat.append(assess(l.answer(tk,y,cap=CAP),b["dev_eval"][j],b["books"][v],indices[v]))
    values=np.array(mat,dtype=int).reshape(len(info),len(VIEWS),len(FIELDS))
    return {f:values[:,:,i] for i,f in enumerate(FIELDS)}

def bundle(m,seed,arm):
    if arm=="Cold":return None,[]
    if arm=="B":
        d,proof=p.verified(m,seed)
        return d/"parent.safetensors",[proof,d/"sealed.json"]
    assert arm in q.RULES
    proof=c.dest(944,m,seed,arm)/"checked.json";cert=read(proof)
    folder=c.folder(944,m,seed,arm,cert["gpu"])
    assert cert["sealed"]==sha(folder/"sealed.json") and cert["summary"]==sha(proof.with_name("summary.json"))
    z=read(folder/"sealed.json")
    assert z["sig"]==q.context(m,seed,arm)[-1] and z["job"]==cert["gpu"]
    assert z["hashes"]==c.pins([folder/"adapter.safetensors",folder/"generations.json",folder/"environment.json"])
    return folder/"adapter.safetensors",[proof,folder/"sealed.json"]

def files(m):
    return [*p.files(m),Path(q.__file__),q.DOC,Path(__file__),DOC]

def context(m,seed,arm):
    w,proof=bundle(m,seed,arm)
    b=p.benchmark(seed)
    rows,info=design(b)
    src=[*files(m),*proof]+([w] if w else [])
    sig=dict(files=c.pins(src),design=hx([rows,info]),model=m,seed=str(seed),arm=arm)
    return w,b,rows,info,sig

def run(m,seed,arm):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    w,b,rows,info,sig=context(m,seed,arm)
    assert not c.dest(945,m,seed,arm).exists()
    d=c.folder(945,m,seed,arm,job);d.mkdir(exist_ok=False)
    engine=br.init(m,seed,d,w)
    seqs=l.inputs(engine.tok,rows)
    assert max(map(len,seqs))+CAP<=4096
    put(d/"generations.json",l.generate(engine,seqs,cap=CAP))
    assert context(m,seed,arm)[-1]==sig
    put(d/"sealed.json",dict(job=job,sig=sig,ids=hx(seqs),
        hashes=c.pins([d/"generations.json",d/"environment.json"]),
        seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,seed,arm):
    w,b,rows,info,sig=context(m,seed,arm)
    d=c.folder(945,m,seed,arm,job);z=read(d/"sealed.json")
    assert z["sig"]==sig and z["job"]==job
    assert z["hashes"]==c.pins([d/"generations.json",d/"environment.json"])
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    seqs=l.inputs(tk,rows);assert z["ids"]==hx(seqs)
    gen=read(d/"generations.json")
    g=score(tk,gen,b,info)
    summary=dict(model=m,seed=seed,arm=arm,info=info,views=VIEWS,grades={k:x.tolist() for k,x in g.items()},
            inputs=sum(map(len,seqs)),outputs=sum(map(len,gen)),seconds=z["seconds"])
    summary["levels"]=l.report(g,b["dev_eval"],views=VIEWS)
    print("all",summary["levels"]["all"]["exact"],"aligned",summary["levels"]["all"]["aligned_exact"],flush=True)
    c.certify(d,c.dest(945,m,seed,arm),summary,job)

def pre(*models):
    b=p.benchmark("94301")
    rows,info=design(b)
    print(len(rows),"retrieved method",sum(a["match"] for a in info),"domain",sum(a["domain"] for a in info))
    calls=[]
    for i,x in enumerate(b["dev_eval"]):
        book=b["books"][info[i]["version"]]
        idx=crosswalk(book)
        for e in [x,*p.retrieval(b,x,4)]:
            nv=shift(e,book)
            assert convert(e["action"],e["args"],book,idx)==(nv["action"],nv["args"])
            for t in [e,nv]:
                res=assess(dict(text=t["call"],stopped=True,special=False),e,book,idx)
                assert res[0]==(t==nv) and res[4]==(t==e) and res[8]
        calls.append([x["call"],shift(x,book)["call"]])
    for m in models:
        tk=br.replay.CachedSize(c.get_tokenizer(m))
        seqs=l.inputs(tk,rows)
        assert max(map(len,seqs))+CAP<=4096
        out=[c.encode(tk,k)+[tk.eos_token_id] for pair in calls for k in pair*2]
        g=score(tk,out,b,info)
        assert g["aligned_exact"].all() and g["exact"][:,1::2].all() and g["old_exact"][:,::2].all()
        print(m,max(map(len,seqs)),max(map(len,out)),flush=True)

if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

