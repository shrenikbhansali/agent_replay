"""Orthogonal changes to the order of two position clauses in WMS service declarations."""
import os,sys,time,sqlite3,itertools,re
from pathlib import Path
from collections import Counter
import bare1089 as base
from bare1089 import c,ROOT,br,l,q,ap,read,put,hx,sha,maps,receipt,CAP,old,d
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1115_pre.md"
REFERENCE=ROOT/"results/program/1106/seven.json"
S="106601"
ROLES=("Named","Text")
ORDERS=("FF","FR","RF","RR")
ARMS={"Before":(1066,"Matched"),"Min":(1095,"G_olmo7"),"Coin":(1095,"G_ms24"),"One":(1106,"G_One")}

def context(m,s,a):
    assert s==S and a in ARMS
    study,arm=ARMS[a]
    task,ref,_,_,pins=old.history(m,s)
    refdata=read(REFERENCE)
    assert m in refdata["students"] and refdata["teacher"]=="ms24"
    dest=c.dest(study,m,s,arm)
    proof=read(dest/"checked.json");path=c.folder(study,m,s,arm,proof["gpu"])
    assert proof["summary"]==sha(dest/"summary.json") and proof["sealed"]==sha(path/"sealed.json")
    assert proof["registration"]==c.pins([receipt.HERE,receipt.DOC])
    seal=read(path/"sealed.json")
    assert seal["job"]==proof["gpu"] and maps.assets(path)==seal["hashes"]
    assert seal["sig"]["arm"]==arm
    if a!="Before":
        prior=refdata["checks"][m]["arms"][a]
        assert prior["gpu"]==proof["gpu"] and prior["steps"]==seal["steps"]
        assert prior["adapter"]==sha(path/"adapter.safetensors")
    files=c.pins([HERE,DOC,REFERENCE,base.HERE,base.DOC,old.HERE,old.DOC,Path(l.__file__),Path(ap.core.__file__),
                  path/"sealed.json",dest/"checked.json",dest/"summary.json"])
    files.update(pins);files.update(seal["hashes"]);files.update(seal["sig"]["files"])
    return task,ref,path,dict(model=m,seed=s,arm=a,files=files,origin=proof["gpu"])

def wording(client,role,order):
    assert client in (0,1) and role in ROLES and order in ("F","R")
    label,orig=d.heading(client).split(". ",1)
    names=["longitude","latitude"][::1 if client==0 else -1]
    assert orig=="Each corner is ordered ["+", ".join(names)+"]."
    sentences=["Position "+str(i+1)+" gives "+word+"." for i,word in enumerate(names)]
    result="These positions apply to each corner of the box. "+" ".join(sentences[::1 if order=="F" else -1])
    if role=="Named":result=label+". "+result
    parsed=re.findall(r"Position ([12]) gives (latitude|longitude)\.",result)
    assert len(parsed)==2 and [v for _,v in sorted(parsed)]==names
    assert (result.index("latitude")<result.index("longitude"))==bool(client^(order=="R"))
    return result

def changed(rec,role,order):
    x,w,cur,prev=rec
    raw=d.prompt(*rec)
    suffix="\n\nCurrent client: "+d.heading(cur)
    prefix="\n\nPrevious client: "+d.heading(prev)+"\nPrevious export: "
    assert raw.endswith(suffix) and raw.count(prefix)==1
    start,end=raw[:-len(suffix)].split(prefix)
    assert x["user"] in end
    prior=wording(prev,role,order[0]);now=wording(cur,role,order[1])
    return start+"\n\nPrevious client: "+prior+"\nPrevious export: "+end+"\n\nCurrent client: "+now

def build(tk,task,path):
    current=d.sequence(task,"Dual")
    raw=read(path/"generations.json")["Dual"]
    seal=read(path/"sealed.json")
    pre=seal["design"] if "design" in seal else seal["details"]["tests"]
    assert len(current)==len(raw)==1600
    original=[d.prompt(*t) for t in current]
    assert hx(original)==pre["Dual"]["prompts"] and hx(l.inputs(tk,original))==pre["Dual"]["inputs"]
    plans={};unused=set(original);ids=[];ptr={"Full_Dual":list(range(1600))}
    hist={}
    for role,o in itertools.product(ROLES,ORDERS):
        name=role+o+"_Dual";text=[changed(r,role,o) for r in current]
        assert len(text)==len(set(text))==1600 and unused.isdisjoint(text)
        unused.update(text)
        seq=l.inputs(tk,text)
        token_counts=hx([sorted(v) for v in seq])
        assert hist.setdefault(role,token_counts)==token_counts
        ptr[name]=list(range(len(raw)+len(ids),len(raw)+len(ids)+len(seq)))
        plans[name]=dict(inputs=hx(seq),prompts=hx(text),hist=token_counts,n=len(seq),tokens=sum(map(len,seq)))
        ids.extend(seq)
    assert len(ids)==len(set(map(tuple,ids)))==12800 and max(map(len,ids))+CAP<=4096
    assert set(ptr)=={"Full_Dual"}|set(plans)
    details=dict(n=len(ids),old=hx(raw),positions=hx(ptr),inputs=hx(ids),plans=plans,total=sum(map(len,ids)))
    return ids,raw,ptr,details

def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    task,ref,path,sig=context(m,s,a)
    assert not c.dest(1115,m,s,a).exists()
    folder=c.folder(1115,m,s,a,job);folder.mkdir(exist_ok=False)
    r=br.init(m,s,folder,path/"adapter.safetensors")
    ids,_,ptr,info=build(q.r.CachedSize(r.tok),task,path)
    print(a,m,len(ids),info["total"],flush=True)
    t1=time.monotonic();new=[]
    for j in range(0,len(ids),1600):
        new.extend(l.generate(r,ids[j:j+1600],cap=CAP))
        print(m,a,len(new),round(time.monotonic()-t1,1),flush=True)
    assert len(new)==len(ids)
    put(folder/"predictions.json",new);put(folder/"pointers.json",ptr)
    assert context(m,s,a)[3]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,design=info,hashes=base.assets(folder),seconds=time.monotonic()-tic,
          generation=time.monotonic()-t1,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    task,ref,path,sig=context(m,s,a)
    folder=c.folder(1115,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and sig==z["sig"] and z["hashes"]==base.assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,prior,ptr,info=build(tk,task,path)
    assert z["design"]==info and ptr==read(folder/"pointers.json")
    new=read(folder/"predictions.json");assert len(new)==len(ids)
    out,img=base.expand(tk,task,ref,prior+new,ptr)
    study,arm=ARMS[a]
    assert out["Full_Dual"]==read(c.dest(study,m,s,arm)/"summary.json")["panels"]["Dual"]
    receipt.register(folder,1115,job,m,s,a,dict(panels=out,details=info,seconds=z["seconds"],
       generation=z["generation"],peak=z["peak"]),img)

def pre(m):
    tk=q.r.CachedSize(c.get_tokenizer(m));common={}
    for a in ARMS:
        task,ref,path,sig=context(m,S,a)
        ids,prior,ptr,info=build(tk,task,path)
        for k,v in info.items():
            if k!="old":assert common.setdefault(k,v)==v
        study,arm=ARMS[a]
        expected=read(c.dest(study,m,S,arm)/"summary.json")["panels"]["Dual"]
        assert expected["outputs"]==hx(prior)
        if a=="Coin":
            prev,img=base.expand(tk,task,ref,prior,{"Full_Dual":ptr["Full_Dual"]})
            assert prev["Full_Dual"]==expected
        print(m,a,sig["origin"],info["total"],flush=True)
    print("passed",m,flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
