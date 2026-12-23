"""Reassign the credit from approved WMS exports on the same geographic task."""
import sqlite3,os,sys,time,itertools,tempfile
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
import save1066 as receipt
import maps1066 as maps
from maps1066 import br,c,l,d,q,ROOT,server,read,put,ap,parse,hx,sha,CAP
DOC=ROOT/"notes/1067_pre.md"
HERE=Path(__file__).resolve()
ARMS=("T","Half","I","Switch","Within","N1","N4","N8","N16","N32","Uniform","HalfB","HalfC")
PANEL=("Single","Dual","Alias")
def split(a):
    gate,rule=a.split("_");assert gate in ("Strong","Weak") and rule in ARMS
    return "exact" if gate=="Strong" else "weak",rule
def history(m,s,arm="Matched"):
    task,ref,sig=maps.context(m,s,arm)
    dest=c.dest(1066,m,s,arm);proof=read(dest/"checked.json")
    src=c.folder(1066,m,s,arm,proof["gpu"]);z=read(src/"sealed.json")
    assert proof["sealed"]==sha(src/"sealed.json") and proof["summary"]==sha(dest/"summary.json")
    assert z["job"]==proof["gpu"] and z["sig"]==sig and z["hashes"]==maps.assets(src,arm!="Cold")
    assert proof["registration"]==c.pins([receipt.HERE,receipt.DOC])
    path=src/("executed_"+proof["cpu"]+".json")
    assert proof["executed"]==c.pins([path])
    files={**sig["files"],**z["hashes"],**proof["registration"],**proof["executed"],
           **c.pins([src/"sealed.json",dest/"summary.json",dest/"checked.json"])}
    return task,ref,src,path,files
def context(m,s,a):
    split(a)
    task,ref,src,path,files=history(m,s)
    return task,ref,src,path,dict(arm=a,model=m,seed=s,files={**files,**c.pins([HERE,DOC])})
def practice(tk,m,s,task,ref,src,path,arm="Matched"):
    prior=read(c.dest(1066,m,s,arm)/"summary.json")
    seq=read(src/"generations.json")["practice"]
    raw=prior["panels"]["practice"]
    assert len(seq)==1024 and hx(seq)==raw["outputs"]
    renders=read(path)
    props=[maps.valid(tk,y) for y in seq]
    assert raw["decoded"]==d.hx(props)
    bits={k:[] for k in ("exact","weak")}
    for i,(x,w,cur,prev) in enumerate(d.sequence(task,"practice")):
        assert w==0 and int(i%4)==2*cur+prev
        v=props[i]
        assert server.signature(cur,v)==raw["transactions"][i]
        grades=server.scores(x,w,cur,prev,v,renders,ref)
        assert all(grades[t]==raw["grades"][t][i//4][i%4] for t in grades)
        if grades["weak"]:
            assert seq[i][-1]==tk.eos_token_id and v is not None
            other=server.scores(x,w,cur,1-prev,v,renders,ref)
            for k in ("exact","weak","pixel","display"):assert grades[k]==other[k]
        for k in bits:
            if i%4==0:bits[k].append([])
            bits[k][-1].append(grades[k])
    assert bits["exact"]==raw["grades"]["exact"] and bits["weak"]==raw["grades"]["weak"]
    return seq,bits
def bank(tk,m,s,task,ref,src,path,arm="Matched"):
    ids,meta=maps.encode(tk,task)
    assert meta==read(src/"sealed.json")["design"]
    seq,bits=practice(tk,m,s,task,ref,src,path,arm)
    assert len(seq)==len(ids["practice"])
    out={}
    for k,table in bits.items():
        mats=[]
        for j,x in enumerate(task["practice"]):
            y=table[j];accepted=[]
            if not any(y):continue
            offers=ids["practice"][4*j:4*j+4]
            assert Counter(offers[0]+offers[3])==Counter(offers[1]+offers[2])
            reference=ref[x["key"]]["0old"]
            assert len({t["pixels"] for t in reference})==1 and all(t["foreground"]>0 for t in reference)
            for i,(cur,prev) in enumerate(d.MAIN):
                if y[i]:
                    resp=seq[4*j+i]
                    assert len(resp)+max(map(len,offers))<=4096
                    accepted.append([cur,prev,resp])
            mats.append([x["key"],offers,y,accepted])
        mats.sort(key=lambda t:hx(["1067order",s,t[0]]))
        assert len(mats)==len({t[0] for t in mats})
        out[k]=mats
    info=dict(table={k:hx(v) for k,v in bits.items()},counts={k:sum(map(sum,v)) for k,v in bits.items()},
              evaluations={k:meta[k] for k in PANEL})
    return out,{k:ids[k] for k in PANEL},info
def plan(mats,s,rule):
    assert rule in ARMS
    salt=rule[-1] if rule in ("HalfB","HalfC") else "A"
    keys=sorted([key for key,inputs,y,accepted in mats if y==[1,0,0,1]],key=lambda k:hx(["1067rank",salt,s,k]))
    n=len(keys)
    b=(min(n,int(rule[1:])) if rule.startswith("N") else
       n//2 if rule.startswith("Half") else n if rule in ("Switch","Within") else 0)
    return set(keys[:b]),dict(schedule=hx(keys),eligible=n,selected=b)
def distribute(rule,key,chosen,y,cur,prev):
    assert y[2*cur+prev]
    if rule=="Uniform" or (key in chosen and rule=="Within"):t=F(1,2)
    elif rule=="I":t=F(y[0]+y[2],sum(y))
    else:t=F(1-(prev^int(key in chosen)))
    return t,1-t
def allocate(mats,s,rule):
    chosen,details=plan(mats,s,rule)
    assert mats
    rows=[];changes=[];weights=Counter();distinct=0
    distribution=[F(0)]*4;inp=out=exposure=cross=failed=F(0)
    for j,(key,offers,y,accepted) in enumerate(mats):
        if j%4==0:rows.append([])
        cells=[F(0)]*4
        for cur,prev,ans in accepted:
            wts=distribute(rule,key,chosen,y,cur,prev)
            assert sum(wts)==1 and min(wts)>=0
            changes.append([str(u) for u in wts])
            exposure+=1-wts[prev]
            for i,w in enumerate(wts):
                idx=2*cur+i
                distribution[idx]+=w;cells[idx]+=w
                cross+=w*(i!=cur);failed+=w*(1-y[idx])
                weights[str(w)]+=1
                inp+=w*len(offers[idx]);out+=w*len(ans)
                rows[-1].append((key,offers[idx],ans,float(w)))
        distinct+=sum(k>0 for k in cells)
        for i in (0,1):
            assert cells[2*i]+cells[2*i+1]==y[2*i]+y[2*i+1]
            if rule!="Uniform":assert cells[i]+cells[i+2]==y[i]+y[i+2]
        if rule!="Uniform":
            # Each question's difference is a scalar times (+1,-1,-1,+1).
            # Unweighted token equality of those two pairs was checked in bank().
            h=cells[0]-y[0]
            assert [u-v for u,v in zip(cells,y)]==[h,-h,-h,h]
            if h:assert Counter(offers[0]+offers[3])==Counter(offers[1]+offers[2])
        if rule=="I":assert cells[0]*cells[3]==cells[1]*cells[2]
    bill=l.summarize(rows)
    total=sum(len(r[-1]) for r in mats)
    assert sum(distribution)==total and bill["n"]==total*2 and abs(bill["mass"]-total)<1e-9
    assert bill["steps"]==(len(mats)+3)//4
    if rule not in ("I","Uniform","Within"):
        assert bill["nonzero"]==distinct==total and exposure==2*len(chosen)==failed
        assert weights=={"0":total,"1":total}
    physical=hx([[r[:3] for r in line] for line in rows])
    return rows,dict(**details,requests=len(mats),approved=total,positions=hx([r[0] for r in mats]),
          answers=hx([r[3] for r in mats]),physical=physical,hist=dict(weights),credit=hx(changes),
          exposure=str(exposure),distinct=distinct,cells=list(map(str,distribution)),cross=float(cross/total),
          failed=str(failed),tokens=[str(inp),str(out)])
def prep(tk,m,s,a,task,ref,src,path):
    gate,rule=split(a);items,ids,info=bank(tk,m,s,task,ref,src,path)
    rows,details=allocate(items[gate],s,rule)
    return rows,ids,dict(**info,**details)
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    task,ref,src,path,sig=context(m,s,a)
    assert not c.dest(1067,m,s,a).exists()
    folder=c.folder(1067,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,src/"adapter.safetensors")
    tk=q.r.CachedSize(engine.tok)
    rows,ids,meta=prep(tk,m,s,a,task,ref,src,path)
    print(m,s,a,l.summarize(rows),meta["selected"],meta["exposure"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("fit",round(t1-t0,2),flush=True)
    raw={}
    for k,t in ids.items():
        raw[k]=l.generate(engine,t,cap=CAP)
        print("completed",k,len(t),round(time.monotonic()-t0,1),flush=True)
    put(folder/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,steps=hx(rows),design=meta,bill=bill,hashes=maps.assets(folder),
            seconds=time.monotonic()-t0,train=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,ref,src,path,sig=context(m,s,a)
    folder=c.folder(1067,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==maps.assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,meta=prep(tk,m,s,a,task,ref,src,path)
    assert z["steps"]==hx(rows) and z["design"]==meta
    l.checkbill(z["bill"],rows)
    table,rendered=maps.collect(tk,task,ref,ids,read(folder/"generations.json"))
    receipt.register(folder,1067,job,m,s,a,dict(details=meta,panels=table,train=z["train"],seconds=z["seconds"],
        peak=z["peak"],cost=l.summarize(rows),padded=z["bill"]["padded"]),rendered)
def tempverify(tk,task,ref):
    sample={k:t[:3] for k,t in task.items()}
    ids,meta=maps.encode(tk,sample,PANEL)
    raw={}
    for k,t in ids.items():
        step=[]
        for j,(x,w,c0,p0) in enumerate(d.sequence(sample,k)):
            step.append((k+str(j),d.prompt(x,w,c0,p0),d.form(d.intended(x,w,p0)),1.))
        raw[k]=[r[2] for r in l.tokenize(tk,[step])[0]]
    table,rendered=maps.collect(tk,sample,ref,ids,raw)
    with tempfile.TemporaryDirectory(dir=ROOT/".cache") as place:
        directory=Path(place)
        tx=receipt.save(directory,dict(panels=table),rendered)
        assert len(tx)==1
        f,h=next(iter(tx.items()));assert sha(ROOT/f)==h
def pre(m,s="106601"):
    task,ref,src,path,sig=context(m,s,"Strong_T")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    items,ids,block=bank(tk,m,s,task,ref,src,path)
    for gate,mats in items.items():
        if not mats:print("empty",m,gate,flush=True);continue
        same={}
        for a in ARMS:
            rows,j=allocate(mats,s,a)
            for label in ("requests","approved","physical","positions","answers"):
                assert same.setdefault(label,j[label])==j[label]
            if a!="Uniform":assert same.setdefault("tokens",j["tokens"])==j["tokens"]
            if a in ("T","Half","I"):
                print(m,gate,a,j["approved"],j["eligible"],j["exposure"],j["selected"],j["distinct"],round(j["cross"],3),flush=True)
    tempverify(tk,task,ref)
    print("passed",m,s,block["counts"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
