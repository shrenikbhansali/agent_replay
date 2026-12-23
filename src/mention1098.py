"""Render positions in semantic order or in reversed mention order, without changing a single operation."""
import os,sys,time,tempfile,sqlite3,re
from pathlib import Path
import inherit1093 as before
from inherit1093 import stem,w,c,l,q,br,d,ROOT,read,hx,sha,put,CAP
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1098_pre.md"
ROLES=("Earlier","Current")
NAMES=("slot","number","field","word","list","verb")
WAYS=("FF","FB","BF","BB")
DEFAULT=("Left","Right","Blend","Soft")
ARMS=("Stock",)+DEFAULT+tuple("Strict_"+v for v in DEFAULT)
def words(idx,role,profile,direction):
    assert 0<=idx<6 and role in ROLES and profile in (0,1) and direction in ("F","B")
    order=("red","green","blue") if profile==0 else ("blue","green","red")
    pos=("first","second","third")
    n=("one","two","three")
    earlier=role=="Earlier"
    pairs=[]
    for j,(p,h,v) in enumerate(zip(pos,n,order)):
        if idx==0:x=f"{v} {'was' if earlier else 'is'} in the {p} slot"
        elif idx==1:x=f"channel {j+1} {'held' if earlier else 'takes'} {v}"
        elif idx==2:x=f"the {p} value {'gave' if earlier else 'gives'} the {v} intensity"
        elif idx==3:x=f"{v} {'came' if earlier else 'goes'} {p}"
        elif idx==4:x=f"position {h} for {v}"
        elif idx==5:x=(f"{v} occupied place {j+1}" if earlier else f"put {v} in place {j+1}")
        else:raise ValueError(idx)
        pairs.append((x,v,j))
    if direction=="B":pairs.reverse()
    text=", ".join(p[0] for p in pairs[:2])+", and "+pairs[2][0]+"."
    if idx==4:text=("The old array used " if earlier else "Use ")+text
    text=text[0].upper()+text[1:]
    assert tuple(v for _,v,j in sorted(pairs,key=lambda p:p[2]))==order
    assert tuple(v for _,v,j in pairs)==tuple(re.findall(r"\b(?:red|green|blue)\b",text.lower()))
    return text
def documents():
    table={}
    for j,k in enumerate(NAMES):
        table[k]={role:{direction:[words(j,role,prof,direction) for prof in (0,1)] for direction in "FB"} for role in ROLES}
    assert len({s for group in table.values() for doc in group.values() for pair in doc.values() for s in pair})==48
    return table
def context(m,s,a):
    assert m in w.MODELS and a in ARMS and s=="107301"
    f,sig=w.context(m,"107201","Cold")
    files={**sig["files"],**c.pins([HERE,DOC,before.HERE,before.DOC,stem.HERE,stem.DOC,before.old.HERE,before.old.DOC,
                                      Path(l.__file__)])}
    prior=None;path=None
    if a!="Stock":
        name=a if "_" in a else "Swatch_"+a
        base=c.dest(1093,m,s,name);proof=read(base/"checked.json")
        prior=c.folder(1093,m,s,name,proof["gpu"])
        z=read(prior/"sealed.json")
        assert proof["sealed"]==sha(prior/"sealed.json") and proof["summary"]==sha(base/"summary.json")
        assert proof["gpu"]==z["job"] and z["hashes"]==before.assets(prior)
        path=prior/"adapter.safetensors"
        files.update(c.pins([prior/"sealed.json",path,base/"checked.json",base/"summary.json"]))
    return f,path,dict(model=m,seed=s,arm=a,files=files,weight=sha(path) if path else None,language=hx(documents()))
def units(f):
    part=[(j,x) for j,x in enumerate(f["groups"]["test"]) if x["op"]=="Swatch"]
    assert len(part)==100
    keep=sorted(part,key=lambda pair:hx(["1098 pairs",pair[1]["key"]]))[:40]
    assert len(set(x["key"] for i,x in keep))==40
    return keep
def prompt(t,old,new):
    raw=d.prompt(*t)
    x,world,edit,cur,prev,v=t
    assert x["op"]=="Swatch" and edit==0 and v==0
    a,b=d.WORDS["Swatch"][0]
    assert raw.count(a[prev])==raw.count(b[cur])==1
    later=raw.replace(a[prev],old).replace(b[cur],new)
    assert later.replace(old,a[prev]).replace(new,b[cur])==raw
    return later
def encode(tk,f):
    part=units(f)
    items=[(x,j,0,cur,prev,0) for i,x in part for j in (0,1) for cur,prev in d.PROFILES]
    assert len(items)==320
    docs=documents();raw=[];seq=[]
    for name in NAMES:
        table=docs[name]
        for way in WAYS:
            for row in items:
                x,j,t,cur,prev,v=row
                earlier=table["Earlier"][way[0]][prev];current=table["Current"][way[1]][cur]
                def starts_red(a):return re.findall(r"\b(?:red|blue)\b",a.lower())[0]=="red"
                assert (starts_red(earlier)==starts_red(current))==((cur==prev)==(way[0]==way[1]))
                raw.append(prompt(row,earlier,current));seq.append(row)
    ids=l.inputs(tk,raw);heads=stem.headers(tk)
    assert len(raw)==len(set(raw))==len(set(map(tuple,ids)))==7680
    assert max(map(len,ids))+CAP<=4096
    prefix,rows=stem.plan(tk,seq,ids,heads)
    target=[d.intended(*t) for t in seq]
    assert target==target[:320]*24
    assert all(v in f["records"] for v in target)
    design={"forms":dict(**w.describe(raw,ids),targets=hx(target),docs=docs,groups=[x["key"] for i,x in part],
        positions=[i for i,x in part],prefix=hx(prefix),prefixed=hx(rows))}
    return {"forms":seq},{"forms":ids},design,heads,{}
def assets(f):return stem.assets(f)
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    f,path,sig=context(m,s,a);assert not c.dest(1098,m,s,a).exists()
    out=c.folder(1098,m,s,a,job);out.mkdir(exist_ok=False)
    eng=br.init(m,s,out,path)
    seq,ids,design,heads,_=encode(q.r.CachedSize(eng.tok),f)
    raw={"forms":stem.generate(eng,seq["forms"],ids["forms"],heads)}
    print(m,a,len(raw["forms"]),sum(map(len,raw["forms"])),round(time.monotonic()-t0,2),flush=True)
    put(out/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=assets(out),design=design,seconds=time.monotonic()-t0,
               peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    f,path,sig=context(m,s,a)
    out=c.folder(1098,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["hashes"]==assets(out) and seal["job"]==job
    tk=q.r.CachedSize(c.get_tokenizer(m))
    pack=encode(tk,f)
    assert seal["design"]==pack[2]
    panels,services=stem.evaluate(tk,f,pack,read(out/"generations.json"))
    w.register(out,1098,job,m,s,a,dict(design=pack[2],panels=panels,seconds=seal["seconds"],peak=seal["peak"]),services)
def pre(m):
    f,path,sig=context(m,"107301","Stock")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    pack=encode(tk,f)
    start=pack[3]["Swatch"]
    texts=[d.truth(*v)[len('Swatch {"'):] for v in pack[0]["forms"][:320]]
    correct=tk(texts,add_special_tokens=False).input_ids
    raw={"forms":[start+y+[tk.eos_token_id] for y in correct]*24}
    panels,services=stem.evaluate(tk,f,pack,raw)
    assert all(panels["forms"]["Direct"]["grades"]["approved"])
    with tempfile.TemporaryDirectory(dir=ROOT/"runs") as tmp:w.receipt(Path(tmp),dict(panels=panels),services)
    print("passed",m,pack[2]["forms"]["n"],pack[2]["forms"]["tokens"],len(services),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
