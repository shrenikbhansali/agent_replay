"""Test a reminder and withdrawal on the exact 974 histories."""
import os,sys,time,sqlite3
from pathlib import Path
import numpy as np
import effects988 as base
from effects988 import r,h,q,p,c,v,br,ap,l,read,put,ROOT,hx,sha,CAP,dump
DOC=ROOT/"notes/995_pre.md"
GENERIC=("The current method list is authoritative. Examples may come from a different software version. "
         "Use their meaning, but always take method and field names from the current list.")
VISIBLE=("Both examples use a different software version. Translate all method and field names into the current list. "
         "Never copy an obsolete name. Keep the argument values appropriate for the user's request.")
VIEWS=["R","WC","WX","RX"]

def context(m,s,a):
    b,w,sig=base.context(m,s,a)
    return b,w,dict(sig,files={**sig["files"],**c.pins([Path(__file__),DOC,Path(base.__file__)])})

def design(b):
    raw,info,shows=r.render(b)
    menus={t:p.declarations(b,4,b["books"][t]) for t in ("2","3")}
    panel=[];groups=[]
    for i,(x,meta) in enumerate(zip(b["dev_eval"],info)):
        docs=p.retrieval(b,x,4)
        ver=meta["version"];alt="3" if ver=="2" else "2"
        menu=menus[ver];new=b["books"][ver];past=b["books"][alt]
        legal={k["action"] for k in new.values()}
        assert all(a["action"] not in legal for a in shows[i*len(r.VIEWS)+r.VIEWS.index("X")])
        curr=v.block(docs,new);old=v.block(docs,past)
        dialogue="Dialogue:\n"+p.history(x)
        def form(parts):return "\n\n".join([p.HEAD]+parts+[dialogue])
        for view,parts in [("C",[menu,curr]),("X",[menu,old]),("F",[menu])]:
            assert form(parts)==raw["current"][i*len(r.VIEWS)+r.VIEWS.index(view)]
        panel.extend([form(parts) for parts in ([curr],[menu,curr,GENERIC],[menu,old,GENERIC],[menu,old,VISIBLE])])
        true=v.shift(x,new);labels=[v.shift(y,new) for y in docs]
        same=[t for t in labels if t["action"]==true["action"]]
        all_fields=sorted({k for t in labels for k in t["args"]})
        same_fields=sorted({k for t in same for k in t["args"]})
        groups.append(dict(shown=bool(same),other=not same,all_labels=bool(same and set(true["args"])<=set(all_fields)),
                        covered=bool(same and set(true["args"])<=set(same_fields))))
    assert len(panel)==len(set(panel))==2920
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
        x=b["dev_eval"][i//4];t=info[i//4]["version"];book=b["books"][t]
        response=l.answer(tk,tokens,cap=CAP)
        grade=v.assess(response,x,book,idx[t])
        a,u=r.f.translate(b,x,t,r.parse(response));true=v.shift(x,book)
        fix=a==true["action"] and u is not None and dump(u)==dump(true["args"])
        assert not grade[0] or fix
        rows.append(grade+[fix])
    assert len(gens)==2920
    keys=v.FIELDS+("reconciled",)
    y=np.array(rows,int).reshape(730,len(VIEWS),len(keys))
    return {k:y[:,:,j].tolist() for j,k in enumerate(keys)}
def assets(folder):return c.pins([folder/"environment.json",folder/"generations.json"])

def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,sig=context(m,s,a)
    assert not c.dest(995,m,s,a).exists()
    folder=c.folder(995,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    ids,groups,info,details=encode(q.r.CachedSize(engine.tok),b)
    print(m,a,len(ids),sum(map(len,ids)),flush=True)
    put(folder/"generations.json",l.generate(engine,ids,cap=CAP))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,hashes=assets(folder),
        seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,w,sig=context(m,s,a)
    folder=c.folder(995,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,groups,info,details=encode(tk,b)
    assert details==z["details"]
    gens=read(folder/"generations.json")
    grades=score(tk,gens,b,info)
    print(m,a,VIEWS,np.array(grades["exact"]).sum(0),flush=True)
    result=dict(model=m,seed=s,arm=a,details=details,groups=groups,grades=grades,views=VIEWS,
         inputs=sum(map(len,ids)),outputs=sum(map(len,gens)),seconds=z["seconds"],peak=z["peak"])
    c.certify(folder,c.dest(995,m,s,a),result,job)
def pre(m,s="94301"):
    b,w,sig=context(m,s,"B")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,groups,info,details=encode(tk,b)
    raw=read(c.dest(974,m,s,"Auto_Conflict")/"summary.json")
    assert details["original"]==raw["details"]["eval_hash"]
    assert raw["current"]["info"]==info
    calls=[v.shift(x,b["books"][item["version"]])["call"] for x,item in zip(b["dev_eval"],info,strict=True)]
    gens=[a+[tk.eos_token_id] for a in tk(calls,add_special_tokens=False).input_ids for j in range(4)]
    out=score(tk,gens,b,info)
    assert np.array(out["exact"]).all()
    print(m,"passed",{k:sum(x[k] for x in groups) for k in groups[0]},flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
