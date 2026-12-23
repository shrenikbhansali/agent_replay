"""Hold every four-field count fixed and cross whether labels and axis agreement co-occur."""
import os,sys,time
from pathlib import Path
from collections import Counter
import arrays1137 as f
from arrays1137 import c,l,br,q,st,ROOT,origin,sha,read,hx,put,SEED,maps,color,d,receipt,ORDERS
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1148_pre.md"
LOCK=c.P/"1148/locked.json"
ROLES=("Named","Text")
ARMS=("EO","OE","EE","OO")

def design(tables):
    z=tables["O"];keys=z["design"]["keys"]
    assert len(keys)==128 and set(z["selection"])=={r+o for r in ROLES for o in ORDERS}
    eligible=[j for j in range(128) if all(f.ok(z,4*j+k,o,r) for r in ROLES for k in range(4) for o in ORDERS)]
    assert len(eligible)==45
    selected=sorted(eligible,key=lambda j:hx([1148,keys[j]]))[:44]
    groups=[[4*j+k for k in range(4)] for j in selected]
    choices={a:[[int(k in (1,2))^int(a=="O") for k in range(4)] for _ in selected] for a in "EO"}
    u=f.design(choices,groups)
    assert u["complete"]==44
    return dict(eligible=eligible,selected=selected,keys=hx(keys),**u)

def lock():
    pins=f.files(1138);pins.update(c.pins([HERE,DOC]))
    task,ref,tables,_=f.histories(1138,pins,True)
    plan=design(tables)
    print(len(plan["eligible"]),plan["selected"],flush=True)
    st.export(LOCK,dict(plan=plan,job=os.environ["SLURM_JOB_ID"],pins=pins))
def context(n,m,s,a):
    assert n==1148 and m in f.u.STUDENTS and s==SEED and a in ARMS
    task,ref,tables,sig=f.context(1138,m,s,"NamedE")
    sig["files"].update(c.pins([HERE,DOC,LOCK]))
    z=read(LOCK)
    assert all(sha(ROOT/k)==v for k,v in z["pins"].items())
    plan=design(tables)
    assert plan==z["plan"]
    sig.update(study=n,arm=a,plan=plan)
    return task,ref,tables,sig

def bank(n,tk,task,tables,plan):
    return {r:f.bank(1138,tk,task,tables,dict(plan,role=r)) for r in ROLES}
def prompts(tk,task,plan):
    ids=[];ptr={};meta={}
    for r in ROLES:
        x,ix,info=f.prompts(tk,task,r)
        for key,indices in ix.items():
            assert key.startswith(r) and key not in ptr
            ptr[key]=[i+len(ids) for i in indices]
        meta.update(info);ids.extend(x)
    assert len(ids)==len(set(map(tuple,ids)))==12800
    assert sorted(i for v in ptr.values() for i in v)==list(range(12800))
    return ids,ptr,meta

def fields(key):
    r,i,o=key.split("_")
    cur,prev=divmod(int(i)%4,2)
    return prev,cur,int(o[0]=="R"),int(o[1]=="R"),ROLES.index(r)
def assign(bank0,tables,sig):
    a=sig["arm"];plan=sig["plan"]
    parts={};fixed={};info={}
    for r,h in zip(ROLES,a,strict=True):
        sub=dict(sig,arm=r+h,plan=dict(plan,role=r))
        parts[r],info[r]=f.assign(bank0[r],tables,sub)
        fixed[r]=info[r]["fixed"]
    rows=[];retained=[];totals=[];drop=[]
    for j,group in enumerate(plan["groups"]):
        step=[(r+"_"+key,p,y,w) for r in ROLES for key,p,y,w in parts[r][j]]
        assert len(step)==32
        assert [x[2] for x in step[:16]]==[x[2] for x in step[16:]]
        bits=[];labels=[]
        for key,p,y,w in step:
            val=fields(key)
            assert int(key.split("_")[1])//4==group[0]//4
            assert int(w)==int(sum(val[:4])%2==int(a[val[4]]=="O"))
            if w:
                bits.append(val);labels.append(y);retained.append(key)
        assert len(bits)==len(set(bits))==16
        assert labels[:8]==labels[8:]
        totals.append(hx(labels))
        counts=[len({x[:k]+x[k+1:] for x in bits}) for k in range(5)]
        assert counts==[16]*4+[16 if a[0]!=a[1] else 8]
        drop.append(counts);rows.append(step)
    assert len(retained)==len(set(retained))==704
    cost=l.summarize(rows)
    assert cost["steps"]==44 and cost["nonzero"]==cost["mass"]==704 and cost["n"]==1408
    fixed.update(targets=hx(totals),physical=hx([[x[:3] for x in step] for step in rows]))
    return rows,dict(fixed=fixed,cost=cost,retained=hx(retained),orders={r:x["orders"] for r,x in info.items()},
                     changes=sum(x["changes"] for x in info.values()),coverage=drop)
def prepare(n,tk,task,ref,tables,sig):
    plan=sig["plan"]
    rows,meta=assign(bank(n,tk,task,tables,plan),tables,sig)
    ids,ptr,tests=prompts(tk,task,plan)
    return rows,ids,ptr,dict(**meta,tests=tests,eval=hx(ids),ptr=hx(ptr))
def run(n,m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    v=context(n,m,s,a);sig=v[-1]
    assert not c.dest(n,m,s,a).exists()
    out=c.folder(n,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,None);initial=color.initial(r)
    rows,ids,ptr,info=prepare(n,q.r.CachedSize(r.tok),*v)
    start=time.monotonic();bill=l.train(r,rows);trained=color.initial(r);finish=time.monotonic()
    assert initial!=trained
    raw=[]
    for j in range(0,len(ids),1600):
        raw.extend(l.generate(r,ids[j:j+1600],cap=maps.CAP))
        print(m,a,len(raw),round(time.monotonic()-tic,2),flush=True)
    assert len(raw)==12800
    put(out/"predictions.json",raw);put(out/"pointers.json",ptr)
    assert context(n,m,s,a)[-1]==sig
    put(out/"sealed.json",dict(sig=sig,job=job,hashes=origin.base.assets(out),initial=initial,trained=trained,
        steps=hx(rows),details=info,bill=bill,seconds=time.monotonic()-tic,train=finish-start,
        peak=torch.cuda.max_memory_allocated()),True)
def verify(n,job,m,s,a):
    v=context(n,m,s,a);sig=v[-1]
    out=c.folder(n,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["hashes"]==origin.base.assets(out) and seal["job"]==job
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,ptr,info=prepare(n,tk,*v)
    assert info==seal["details"] and seal["steps"]==hx(rows) and ptr==read(out/"pointers.json")
    l.checkbill(seal["bill"],rows)
    raw=read(out/"predictions.json")
    assert len(raw)==len(ids)
    panels,images=origin.base.expand(tk,v[0],v[1],raw,ptr)
    body=dict(panels=panels,details=info,padded=seal["bill"]["padded"],
           **{k:seal[k] for k in ("steps","initial","trained","seconds","train")})
    receipt.register(out,n,job,m,s,a,body,images)

def pre(m):
    task,ref,tables,sig=context(1148,m,SEED,"EO")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    b=bank(1148,tk,task,tables,sig["plan"])
    ids,ptr,meta=prompts(tk,task,sig["plan"])
    pool={};digests=set();seen={}
    for a in ARMS:
        rows,info=assign(b,tables,dict(sig,arm=a))
        for k in ("cost","fixed"):assert pool.setdefault(k,info[k])==info[k]
        digests.add(hx(rows))
        seen[a]=set(key for step in rows for key,p,y,w in step if w)
    assert not seen["EO"]&seen["OE"] and not seen["EE"]&seen["OO"]
    assert seen["EO"]|seen["OE"]==seen["EE"]|seen["OO"]
    assert len(digests)==4
    print("passed",m,pool["cost"],len(ids),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="lock":lock()
    elif sys.argv[1]=="pre":pre(sys.argv[2])
    else:{"run":run,"verify":verify}[sys.argv[1]](1148,*sys.argv[2:])
