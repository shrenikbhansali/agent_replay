"""When an instruction swaps authority over two human-written vocabularies."""
import sys,os,time,sqlite3
from pathlib import Path
import numpy as np
import again1010 as old
import exchange1030 as lit
from exchange1030 import f,r,p,q,v,c,l,br,ROOT,sha,read,put,hx,CAP,dump,parse
DOC=ROOT/"notes/1054_pre.md"
SOURCES=("M","E")
FORMS=("late","swap","early")
def context(m,s,a):
    if a in ("One_Replay","One_Block","One_Slot","One_Drop"):
        b,_,_,_,src=lit.context(m,s,a)
        folder,files=old.previous(1030,m,s,a,src)
        w=folder/"adapter.safetensors"
        files.append(w)
    else:
        b,w,_,src=old.context(m,s,a)
        files=[w]
    files.extend([Path(old.__file__),old.DOC,Path(lit.__file__),lit.DOC,Path(__file__),DOC])
    return b,w,dict(model=m,seed=s,arm=a,files={**src["files"],**c.pins(files)})
def text(menu,examples,history,role,form):
    assert role in SOURCES and form in FORMS
    source={"M":"list","E":"examples"}[role]
    late=("The list and the examples use different versions of the same tools. "
          "For this call use the exact method and argument names from the "+source+".")
    early=("Select the client's spelling from the "+source+". "
           "This determines which version to use for every method and parameter name.")
    assert menu.startswith("Available methods")
    catalog=menu.replace("Available methods","Reference list of methods",1)
    parts=[p.HEAD]
    if form=="early":parts.append(early)
    parts.extend([examples,catalog] if form=="swap" else [catalog,examples])
    if form!="early":parts.append(late)
    parts.append("Dialogue:\n"+history)
    return "\n\n".join(parts)
def support(x,docs):
    shown=[e for e in docs if e["action"]==x["action"]]
    keys={k for e in shown for k in e["args"]}
    return dict(shown=int(bool(shown)),both=int(len(shown)==2),
                covered=int(bool(shown) and set(x["args"])<=keys))
def render(b):
    vs=v.versions(b);books=b["books"]
    assert len({x["action"] for book in books.values() for x in book.values()})==4*23
    menus={j:p.declarations(b,4,books[j]) for j in ("2","3")}
    raw={k+j:[] for k in FORMS for j in SOURCES};metadata=[]
    for x in b["dev_eval"]:
        menu=vs[x["dialogue"]];example="3" if menu=="2" else "2"
        docs=p.retrieval(b,x,4);block=v.block(docs,books[example])
        assert len(docs)==2
        flags=support(x,docs)
        goal=v.shift(x,books[example])
        rendered=[v.shift(e,books[example]) for e in docs]
        methods=[e for e in rendered if e["action"]==goal["action"]]
        assert flags["shown"]==bool(methods)
        assert flags["covered"]==(bool(methods) and set(goal["args"])<={k for e in methods for k in e["args"]})
        for form in FORMS:
            pair=[text(menus[menu],block,p.history(x),j,form) for j in SOURCES]
            assert pair[0].replace("from the list.","from the examples.",1)==pair[1]
            for j,t in zip(SOURCES,pair,strict=True):raw[form+j].append(t)
        metadata.append(dict(key=x["key"],M=menu,E=example,docs=[e["key"] for e in docs],**flags))
    assert len(metadata)==730
    return raw,metadata
def setup(tk,b):
    raw,meta=render(b)
    ids={k:l.inputs(tk,v0) for k,v0 in raw.items()}
    assert all(max(map(len,v0))+CAP<=4096 for v0 in ids.values())
    for i in range(730):assert len({tuple(t[i]) for t in ids.values()})==6
    tag=dict(parts=hx(meta),inputs={k:hx(t) for k,t in ids.items()},tokens={k:sum(map(len,t)) for k,t in ids.items()})
    return ids,meta,tag
def names(b):
    return {k:{d["action"] for d in b["books"][k].values()} for k in ("2","3")}
def mark(b,allowed,status,x,row,role):
    nm,args=parse(status)
    gold={k:v.shift(x,b["books"][row[k]]) for k in SOURCES}
    active=row[role]
    method={k:int(nm==gold[k]["action"]) for k in SOURCES}
    where={k:int(nm in allowed[row[k]]) for k in SOURCES}
    assert sum(where.values())<=1
    exact={k:int(method[k] and args is not None and dump(args)==dump(gold[k]["args"])) for k in SOURCES}
    name,fields=r.f.translate(b,x,active,(nm,args))
    fix=int(name==gold[role]["action"] and fields is not None and dump(fields)==dump(gold[role]["args"]))
    assert sum(exact.values())<=fix and sum(method.values())<=1
    return dict(exact=exact[role],method=method[role],repaired=fix,other=exact["E" if role=="M" else "M"],
                **{"choice"+k:d for k,d in where.items()},**{"target"+k:d for k,d in method.items()})
def grade(tk,b,meta,raw):
    labels=names(b);result={}
    for k,g in raw.items():
        scores=[mark(b,labels,l.answer(tk,y,cap=CAP),x,t,k[-1]) for x,t,y in zip(b["dev_eval"],meta,g,strict=True)]
        result[k]={col:[z[col] for z in scores] for col in scores[0]}
    return result
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,sig=context(m,s,a)
    assert not c.dest(1054,m,s,a).exists()
    folder=c.folder(1054,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    ids,meta,tag=setup(q.r.CachedSize(engine.tok),b)
    gens={}
    for k,t in ids.items():
        gens[k]=l.generate(engine,t,cap=CAP)
        print(m,a,k,len(t),round(time.monotonic()-t0,1),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,design=tag,hashes=f.assets(folder),
                  seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    b,w,sig=context(m,s,a)
    folder=c.folder(1054,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==f.assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,meta,tag=setup(tk,b)
    assert z["design"]==tag
    raw=read(folder/"generations.json")
    assert set(raw)==set(ids) and all(len(y)==730 for y in raw.values())
    outcomes=grade(tk,b,meta,raw)
    result=dict(model=m,seed=s,arm=a,design=tag,grades=outcomes,seconds=z["seconds"],peak=z["peak"],
                outputs={k:sum(map(len,g)) for k,g in raw.items()})
    print(m,a,{k:sum(t["exact"]) for k,t in outcomes.items()},flush=True)
    c.certify(folder,c.dest(1054,m,s,a),result,job)
def pre(m,s="94301",arms="One_Block,One_Replay,B"):
    for a in arms.split(","):b,_,sig=context(m,s,a)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,meta,tag=setup(tk,b);labels=names(b)
    for x,row in zip(b["dev_eval"],meta,strict=True):
        for j in SOURCES:
            def evaluate(t):return mark(b,labels,dict(text=t,stopped=True,special=False),x,row,j)
            true=v.shift(x,b["books"][row[j]])
            other=v.shift(x,b["books"][row["M" if j=="E" else "E"]])
            assert evaluate(true["call"])["exact"]==1 and evaluate(true["call"])["other"]==0
            assert evaluate(other["call"])["other"]==1 and evaluate(other["call"])["exact"]==0
            assert not evaluate("unknown {}")["repaired"]
            assert not evaluate(true["action"]+" "+dump(dict(true["args"],fictional="x")))["repaired"]
    assert sum(z["covered"] for z in meta)>0
    print(m,s,"passed",tag["tokens"],{k:sum(z[k] for z in meta) for k in ("shown","covered","both")},flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
