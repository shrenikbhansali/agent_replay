"""Collect a complete factorial crossing of clause order on new verified GetMap calls."""
from pathlib import Path
import sys,time,os,sqlite3,itertools
import numpy as np
import next1117 as follow
from next1117 import c,br,q,l,read,put,sha,hx,ROOT,origin,st,SEED,d,maps,receipt,color,server
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1120_pre.md"
NEXT=ROOT/"notes/1121_pre.md"
TEACHERS=("o332","ms24")
ROLES=("Text","Named")
ORDERS=origin.ORDERS
NAMES=tuple(k+j for k,j in itertools.product(ROLES,ORDERS))

def context(m,s,a):
    assert s==SEED and a=="Clauses" and m in TEACHERS
    task,ref,path,sig=origin.context(m,s,"Coin")
    sig.update(arm=a,checkpoint=sha(path/"adapter.safetensors"))
    sig["files"].update(c.pins([HERE,DOC,NEXT,follow.HERE,origin.HERE,origin.DOC,Path(st.__file__)]))
    return task,ref,path,sig

def design(tk,task):
    _,old=follow.design(tk,task)
    seq=d.sequence(task,"wave")
    assert len(seq)==len(old["targets"])==512
    hist={};plans={};ids={}
    for k,o in itertools.product(ROLES,ORDERS):
        text=[origin.changed(record,k,o) for record in seq]
        raw=l.inputs(tk,text)
        sig=hx([sorted(x) for x in raw])
        assert hist.setdefault(k,sig)==sig
        assert len(set(text))==len(raw)==512 and max(map(len,raw))+maps.CAP<=4096
        ids[k+o]=raw
        plans[k+o]=dict(inputs=hx(raw),prompts=list(map(hx,text)),total=sum(map(len,raw)),hist=sig)
    assert len({tuple(row) for entries in ids.values() for row in entries})==4096
    return ids,dict(targets=old["targets"],keys=old["keys"],n=4096,plans=plans)

def decisions(info,selection):
    out={}
    for role in ROLES:
        def observed(o,ix):
            return selection[role+o]["literal"][ix]
        n=np.array([[bool(observed(o,j)) for o in ORDERS] for j in range(512)])
        literal=np.array([[observed(o,j)==info["targets"][j] for o in ORDERS] for j in range(512)])
        assert np.all(literal<=n)
        ok=literal.all(1).reshape(128,4)
        counts=ok.sum(0).tolist()
        size=min(64,min(counts)//2*2)
        cols=[]
        for pos in range(4):
            cur,prev=divmod(pos,2)
            ix=np.flatnonzero(ok[:,pos]).tolist()
            ix.sort(key=lambda j:hx([1120,cur,prev,info["keys"][j]]))
            cols.append([4*j+pos for j in ix[:size]])
        groups=[list(step) for step in zip(*cols,strict=True)]
        assert len(groups)==size and all(len(x)==4 for x in groups)
        active=[i for step in groups for i in step]
        assert len(active)==len(set(active))==4*size
        assert all(all(observed(o,i)==info["targets"][i] for o in ORDERS) for i in active)
        out[role]=dict(full=counts,exact=n.sum(0).tolist(),literal=literal.sum(0).tolist(),n=size,
            all_edits=int(ok.all(1).sum()),any_edit=int(ok.any(1).sum()),unfiltered=int(n.all(1).sum()),
            equal=int(literal[:,[0,3]].all(1).sum()),unequal=int(literal[:,[1,2]].all(1).sum()),
            groups=groups,unique=len(set(i//4 for i in active)),usable=size>=16,number=int(n.sum()),
            canonical=int(literal.sum()),changed=int(n.sum()-literal.sum()))
    return out

def run(m,s,a):
    import torch
    tic=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    task,ref,path,sig=context(m,s,a)
    assert not c.dest(1120,m,s,a).exists()
    out=c.folder(1120,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,path/"adapter.safetensors");initial=color.initial(r)
    ids,info=design(q.r.CachedSize(r.tok),task)
    raw={}
    for key in NAMES:
        raw[key]=l.generate(r,ids[key],cap=maps.CAP)
        print(m,key,len(raw[key]),round(time.monotonic()-tic,2),flush=True)
    assert initial==color.initial(r)
    put(out/"generations.json",raw)
    assert sig==context(m,s,a)[3]
    put(out/"sealed.json",dict(job=job,sig=sig,initial=initial,design=info,hashes=follow.assets(out),
         seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    task,ref,path,sig=context(m,s,a)
    out=c.folder(1120,m,s,a,job);seal=read(out/"sealed.json")
    assert sig==seal["sig"] and seal["job"]==job and seal["hashes"]==follow.assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,info=design(tk,task)
    assert info==seal["design"]
    raw=read(out/"generations.json")
    assert set(raw)==set(NAMES)
    panels={};images={};selection={}
    for key in NAMES:
        tab,render=maps.collect(tk,task,ref,dict(wave=ids[key]),dict(wave=raw[key]))
        for k,v in render.items():assert images.setdefault(k,v)==v
        panels[key]=tab["wave"]
        selection[key]=follow.selections(tk,task,raw[key],panels[key])
    choices=decisions(info,selection)
    body=dict(initial=seal["initial"],design=info,panels=panels,choices=choices,selection=selection,seconds=seal["seconds"])
    receipt.register(out,1120,job,m,s,a,body,images)

def history(m,pins,recheck=False):
    s=SEED;a="Clauses"
    task,ref,path,sig=context(m,s,a)
    pins.update(sig["files"])
    z=st.check(1120,m,s,a,pins)
    pr=read(c.dest(1120,m,s,a)/"checked.json")
    out=c.folder(1120,m,s,a,pr["gpu"]);label=out/"sealed.json";seal=read(label)
    assert pr["sealed"]==sha(label) and seal["job"]==pr["gpu"] and seal["sig"]==sig
    assert pr["registration"]==c.pins([receipt.HERE,receipt.DOC])
    assert seal["hashes"]==follow.assets(out) and z["design"]==seal["design"] and z["initial"]==seal["initial"]
    logs=out/("executed_"+pr["cpu"]+".json")
    assert pr["executed"]==z["executed"]==c.pins([logs])
    pins.update(pr["registration"]);pins.update(seal["hashes"]);pins.update(c.pins([label,logs]))
    assert z["choices"]==decisions(z["design"],z["selection"])
    if recheck:
        tk=q.r.CachedSize(c.get_tokenizer(m))
        ids,info=design(tk,task)
        assert info==z["design"]
        answers=read(out/"generations.json");images=read(logs)
        assert {e for panel in z["panels"].values() for e in panel["transactions"] if e}==set(images)
        assert z["calls"]==len(images)
        for key in NAMES:
            assert follow.selections(tk,task,answers[key],z["panels"][key])==z["selection"][key]
            for i,(x,w,cur,prev) in enumerate(d.sequence(task,"wave")):
                v=maps.valid(tk,answers[key][i])
                u=server.scores(x,w,cur,prev,v,images,ref)
                assert all(z["panels"][key]["grades"][k][i//4][i%4]==val for k,val in u.items())
    return task,ref,z
def lock(tag):
    pins=c.pins([HERE,DOC,NEXT])
    out={}
    for m in TEACHERS:
        task,ref,z=history(m,pins,True)
        out[m]=z["choices"]
        print(m,[(role,v["full"],v["n"]) for role,v in out[m].items()],flush=True)
    passing=[[m,k] for k,m in itertools.product(ROLES,TEACHERS) if out[m][k]["usable"]]
    st.export(c.P/"1120"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,candidates=out,passing=passing,
                chosen=passing[0] if passing else []))

def pre(m):
    task,ref,path,sig=context(m,SEED,"Clauses")
    tk=q.r.CachedSize(c.get_tokenizer(m));ids,info=design(tk,task)
    truth=[d.form(d.intended(x,w,cur)) for x,w,cur,prev in d.sequence(task,"wave")]
    raw=[tk.encode(y,add_special_tokens=False)+[tk.eos_token_id] for y in truth]
    tab,renders=maps.collect(tk,task,ref,dict(wave=ids[NAMES[0]]),dict(wave=raw))
    test=follow.selections(tk,task,raw,tab["wave"])
    assert test["literal"]==info["targets"]
    out=decisions(info,{k:test for k in NAMES})
    assert all(w["n"]==64 and w["full"]==[128]*4 and w["canonical"]==2048 for w in out.values())
    print("passed",m,info["n"],len(renders),flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre,"lock":lock}[sys.argv[1]](*sys.argv[2:])

