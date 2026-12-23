"""Read-only transport of verified policies to a new WMS layer, numeric regime and request family."""
from pathlib import Path
import sys,os,time,sqlite3
import language1115 as prior
import segment1130 as grid
from language1115 import S,ROOT,l,c,q,read,br,sha,hx,put,d,maps,receipt,CAP,base
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1131_pre.md"
REPORT=ROOT/"notes/1130_pilot.md"
DEST=ROOT/"results/program/1131"
VIEWS=("Layer","User","Both")
ARMS=("Min","One","Coin")
def wording(k):
    label=d.heading(k).split(". ",1)[0]
    a,b=("longitude","latitude")[::1 if k==0 else -1]
    return label+". For each corner, the first value is "+a+" and the second is "+b+"."
def edit(x):
    w,h,bg=x["new"]
    text={"width":f"I need a {w}-pixel-wide copy of this river map.",
          "height":f"Could I get the river map at a height of {h} pixels?",
          "background":f"Please redraw these rivers against a {bg} background.",
          "size":f"Resize this river view to {w} pixels across and {h} pixels tall."}
    return text[x["edit"]]+" Keep the bounds and all remaining settings unchanged."
def prompt(row,view):
    x,w,k,p=row
    text=d.prompt(*row)
    assert text.startswith("Export a map of populated places.") and text.count(x["user"])==1
    text=text.replace("Export a map of populated places.","Export a map of rivers.",1)
    if view!="Layer":text=text.replace(x["user"],edit(x),1)
    if view=="Both":
        for t in set((k,p)):text=text.replace(d.heading(t),wording(t))
    assert d.form(d.obj(d.area(x,w),p,x["old"])) in text and "places" not in text
    return text
def panel():
    assert sha(grid.OUT)=="1c368875c3750ab9538b9a818cc2452dc3566d0fcadb16bad44a2c06a9954a70"
    task,ref=grid.checked()
    assert len(task["Dual"])==72
    return task,ref
def build(tk,task):
    seq=d.sequence(task,"Dual")
    ptr={};plans={};raw=[];ids=[]
    for k in VIEWS:
        texts=[prompt(row,k) for row in seq]
        tokens=l.inputs(tk,texts)
        assert len(tokens)==len(texts)==len(seq)==576
        tag=k+"_Dual";ptr[tag]=list(range(len(ids),len(ids)+len(tokens)))
        plans[tag]=dict(text=hx(texts),ids=hx(tokens),n=len(tokens),cost=sum(map(len,tokens)))
        raw.extend(texts);ids.extend(tokens)
    assert len(ids)==len(set(raw))==len(set(map(tuple,ids)))==1728 and max(map(len,ids))+CAP<=4096
    return ids,ptr,dict(design=plans,inputs=hx(ids),positions=hx(ptr),n=len(ids),total=sum(map(len,ids)))
def context(m,s,a):
    assert a in ARMS and s==S
    _,_,path,sig=prior.context(m,s,a)
    sig["files"].update(grid.pins())
    sig["files"].update(c.pins([HERE,DOC,REPORT,grid.OUT,receipt.DOC,receipt.HERE]))
    sig["adapter"]=sha(path/"adapter.safetensors")
    return path,sig
def lockfile(m):return DEST/("design-"+m+".json")
def pre(m):
    task,ref=panel()
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,ptr,meta=build(tk,task)
    assert all(not c.dest(1131,m,S,a).exists() for a in ARMS)
    for x,w,k,p in d.sequence(task,"Dual"):
        v=d.intended(x,w,k);z=d.form(v)
        assert d.valid(v) and maps.parse(dict(text=z,stopped=True,special=False))==("GetMap",v)
        assert len(tk.encode(z,add_special_tokens=False))+1<=CAP
    history={a:context(m,S,a)[1] for a in ARMS}
    assert len({sig["adapter"] for sig in history.values()})==3
    d.g.write(lockfile(m),dict(job=os.environ["SLURM_JOB_ID"],model=m,meta=meta,history=history))
    print("passed",m,meta["n"],meta["total"],sha(lockfile(m)),flush=True)
def locked(m,s,a):
    task,ref=panel();path,sig=context(m,s,a)
    z=read(lockfile(m))
    assert z["history"][a]==sig and z["model"]==m
    sig["files"].update(c.pins([lockfile(m)]))
    return task,ref,path,sig,z["meta"]
def run(m,s,a):
    import torch
    tic=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    task,_,path,sig,known=locked(m,s,a)
    assert not c.dest(1131,m,s,a).exists()
    folder=c.folder(1131,m,s,a,job);folder.mkdir(exist_ok=False)
    r=br.init(m,s,folder,path/"adapter.safetensors")
    ids,ptr,meta=build(q.r.CachedSize(r.tok),task)
    assert meta==known
    t1=time.monotonic()
    raw=l.generate(r,ids,cap=CAP)
    assert len(raw)==1728
    put(folder/"predictions.json",raw);put(folder/"pointers.json",ptr)
    assert locked(m,s,a)[3]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,design=meta,hashes=base.assets(folder),seconds=time.monotonic()-tic,
         generation=time.monotonic()-t1,peak=torch.cuda.max_memory_allocated()),True)
def calculate(tk,task,ref,raw,ptr):
    # The parser and all grade definitions are shared. Route only these requests to the line layer.
    previous=maps.server.dispatch
    try:
        maps.server.dispatch=grid.r.dispatch
        views,rendered=base.expand(tk,task,ref,raw,ptr)
    finally:maps.server.dispatch=previous
    assert all(z["parameters"]["LAYERS"]=="rivers" for z in rendered.values())
    for tag,pos in ptr.items():
        groups=[]
        for (x,w,k,p),j in zip(d.sequence(task,"Dual"),pos,strict=True):
            v=maps.valid(tk,raw[j]);want=d.intended(x,w,k)["BBOX"]
            groups.append(int(v is not None and sorted(v["BBOX"])==sorted(want)))
        assert len(groups)==576
        views[tag]["grades"]["digits"]=[groups[i:i+8] for i in range(0,len(groups),8)]
    return views,rendered
def verify(job,m,s,a):
    task,ref,path,sig,known=locked(m,s,a)
    folder=c.folder(1131,m,s,a,job);seal=read(folder/"sealed.json")
    assert seal["job"]==job and sig==seal["sig"] and seal["hashes"]==base.assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,ptr,meta=build(tk,task)
    assert seal["design"]==meta==known and ptr==read(folder/"pointers.json")
    raw=read(folder/"predictions.json");assert len(raw)==len(ids)
    views,rendered=calculate(tk,task,ref,raw,ptr)
    receipt.register(folder,1131,job,m,s,a,dict(panels=views,details=meta,seconds=seal["seconds"],
           generation=seal["generation"],peak=seal["peak"]),rendered)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
