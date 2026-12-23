"""Controlled movement of one stale example across example identities and positions."""
import os,sys,time,sqlite3
from pathlib import Path
from collections import Counter
import numpy as np
import hint995 as probe
from hint995 import base,r,h,q,p,c,v,br,ap,l,read,put,ROOT,hx,sha,CAP,dump
DOC=ROOT/"notes/996_pre.md"
VIEWS=["Flip","Reverse0","Reverse1","Methods","Fields"]

def context(m,s,a):
    b,w,sig=probe.context(m,s,a)
    return b,w,dict(sig,files={**sig["files"],**c.pins([Path(__file__),DOC,Path(probe.__file__)])})

def design(b):
    raw,info,shows=r.render(b)
    menus={t:p.declarations(b,4,b["books"][t]) for t in ("2","3")}
    panel=[];groups=[]
    for i,(x,meta) in enumerate(zip(b["dev_eval"],info,strict=True)):
        docs=p.retrieval(b,x,4)
        assert meta["retrieved"]==[d["key"] for d in docs]
        ver=meta["version"];alt="3" if ver=="2" else "2"
        menu=menus[ver];new=b["books"][ver];old=b["books"][alt]
        verb={k:dict(t,action=old[k]["action"]) for k,t in new.items()}
        field={k:dict(t,fields=old[k]["fields"]) for k,t in new.items()}
        def text(books,reverse=False):
            src=[v.exemplar(d,t) for d,t in zip(docs,books,strict=True)]
            if reverse:src.reverse()
            return "\n\n".join([p.HEAD,menu,"Examples:\n"+"\n\n".join(src),"Dialogue:\n"+p.history(x)])
        def at(j,reverse=False):
            return text([old if j==0 else new,old if j==1 else new],reverse)
        j=meta["old_pos"]
        for key,t in [("C",text([new]*2)),("X",text([old]*2)),("M",at(j))]:
            assert raw["current"][i*len(r.VIEWS)+r.VIEWS.index(key)]==t
        assert len({at(k,t) for k in (0,1) for t in (False,True)})==4
        changed=text([field]*2)!=text([new]*2)
        assert changed==(text([verb]*2)!=text([old]*2))
        panel.extend([at(1-j),at(0,True),at(1,True),text([verb]*2),text([field]*2)])
        same=[int(t["action"]==x["action"]) for t in docs]
        groups.append(dict(old=j,same=same,changed=changed))
    assert len(panel)==3650
    assert Counter(tuple(x["same"]) for x in groups)=={(1,0):299,(0,1):100,(1,1):163,(0,0):168}
    return panel,groups,info,raw

def encode(tk,b):
    panel,groups,info,raw=design(b)
    ids=l.inputs(tk,panel)
    assert max(map(len,ids))+CAP<=4096
    return ids,groups,info,dict(panel=hx(ids),meta=hx(groups),info=hx(info),
          original={k:hx(l.inputs(tk,u)) for k,u in raw.items()})
def score(tk,gens,b,info):
    idx={t:v.crosswalk(b["books"][t]) for t in ("2","3")}
    rows=[]
    for i,tokens in enumerate(gens):
        x=b["dev_eval"][i//5];t=info[i//5]["version"];book=b["books"][t]
        response=l.answer(tk,tokens,cap=CAP)
        grade=v.assess(response,x,book,idx[t])
        nm,vals=parsed=r.parse(response)
        a,u=r.f.translate(b,x,t,parsed);true=v.shift(x,book)
        fix=a==true["action"] and u is not None and dump(u)==dump(true["args"])
        assert not grade[0] or fix
        old=b["books"]["2" if t=="3" else "3"][x["action"]]
        current=set(book[x["action"]]["fields"].values())
        obsolete_name=nm==old["action"]
        obsolete_key=bool(set(vals or {})&(set(old["fields"].values())-current))
        bad_key=bool(set(vals or {})-current)
        rows.append(grade+[fix,obsolete_name,obsolete_key,bad_key])
    assert len(gens)==3650
    keys=v.FIELDS+("reconciled","alternate_method","alternate_key","bad_key")
    y=np.array(rows,int).reshape(730,len(VIEWS),len(keys))
    return {k:y[:,:,j].tolist() for j,k in enumerate(keys)}

def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,sig=context(m,s,a)
    assert not c.dest(996,m,s,a).exists()
    folder=c.folder(996,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    ids,groups,info,details=encode(q.r.CachedSize(engine.tok),b)
    print(m,a,len(ids),sum(map(len,ids)),flush=True)
    put(folder/"generations.json",l.generate(engine,ids,cap=CAP))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,hashes=probe.assets(folder),
        seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,w,sig=context(m,s,a)
    folder=c.folder(996,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==probe.assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,groups,info,details=encode(tk,b)
    assert details==z["details"]
    gens=read(folder/"generations.json");grades=score(tk,gens,b,info)
    print(m,a,VIEWS,np.array(grades["exact"]).sum(0),flush=True)
    result=dict(model=m,seed=s,arm=a,details=details,groups=groups,grades=grades,views=VIEWS,
         inputs=sum(map(len,ids)),outputs=sum(map(len,gens)),seconds=z["seconds"],peak=z["peak"])
    c.certify(folder,c.dest(996,m,s,a),result,job)
def pre(m,s="94301"):
    b,w,sig=context(m,s,"B")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,groups,info,details=encode(tk,b)
    raw=read(c.dest(974,m,s,"Auto_Conflict")/"summary.json")
    assert details["original"]==raw["details"]["eval_hash"] and raw["current"]["info"]==info
    calls=[v.shift(x,b["books"][item["version"]])["call"] for x,item in zip(b["dev_eval"],info,strict=True)]
    gens=[a+[tk.eos_token_id] for a in tk(calls,add_special_tokens=False).input_ids for j in range(5)]
    out=score(tk,gens,b,info)
    assert np.array(out["exact"]).all() and not np.array(out["bad_key"]).any()
    print(m,"passed",sum(g["changed"] for g in groups),flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
