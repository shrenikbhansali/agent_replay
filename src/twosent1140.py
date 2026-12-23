"""Keep all interpretations fixed. Change only two sentence orders for one question."""
from pathlib import Path
import sys,os,time,sqlite3
import register1121 as register
import read1121 as f
from read1121 import c,l,q,br,t,st,origin,maps,color,receipt,SEED,read,ROOT,hx,put,sha
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1140_pre.md"
ARMS=("AA","AB","BA","BB","All")
STEP=18
STUDENTS=("o37","olmo7","gr8","phi14","olmo13")
def context(m,s,a):
    assert m in STUDENTS and a in ARMS and s==SEED
    register.enable()
    task,ref,proof,src=f.context(m,s,"Same")
    assert src["role"]=="Text" and src["teacher"]=="o332" and len(src["chosen"])==64
    pins=c.pins([HERE,DOC,register.HERE,f.HERE,Path(st.__file__)])
    base=st.check(1121,m,s,"Same",pins)
    baseline=read(c.dest(1121,m,s,"Same")/"checked.json")
    folder=c.folder(1121,m,s,"Same",baseline["gpu"])
    assert sha(folder/"sealed.json")==baseline["sealed"] and src==read(folder/"sealed.json")["sig"]
    device=read(folder/"environment.json")["device"]
    pins.update(src["files"]);pins.update(c.pins([folder/"environment.json",folder/"sealed.json"]))
    sig=dict(src,files=pins,arm=a,parent=baseline["gpu"],device=device,step=STEP,
             initial=base["initial"],old=base["steps"],edit=src["chosen"][STEP-1])
    return task,ref,proof,sig
def assign(bank0,sig):
    a=sig["arm"];u=ARMS.index(a)
    choices=[[int(j==STEP-1 and u in (4,h)) for h in range(4)] for j in range(64)]
    rows,meta=f.assign((*bank0[:3],choices),"Mix")
    other,details=f.assign(bank0,"Same")
    assert hx(other)==sig["old"] and meta["fixed"]==details["fixed"] and meta["cost"]==details["cost"]
    assert [j for j in range(64) if rows[j]!=other[j]]==[STEP-1]
    changed=[];hist={}
    for i,(x,y) in enumerate(zip(rows[STEP-1],other[STEP-1],strict=True)):
        assert x[:3]==y[:3]
        if x[3]!=y[3]:changed.append(i)
    assert changed==list(range(16)) if u==4 else changed==list(range(4*u,4*u+4))
    for step in (rows[STEP-1],other[STEP-1]):
        for j in range(4):
            part=[x for x in step[j*4:j*4+4] if x[3]]
            assert len(part)==2
            for x in part:
                num,code=x[0].split("_")
                assert int(num)==sig["edit"][j]
                assert hist.setdefault(j,(sorted(x[1]),x[2]))==(sorted(x[1]),x[2])
    assert meta["changes"]==(4 if u==4 else 1)
    return rows,meta
def prepare(tk,task,proof,sig):
    b=f.bank(tk,task,proof,sig)
    rows,info=assign(b,sig)
    ids,ptr,checks=f.prompts(tk,task,sig["role"])
    base=st.check(1121,sig["model"],SEED,"Same",{})
    assert base["details"]["tests"]==checks and base["details"]["eval"]==hx(ids) and base["details"]["ptr"]==hx(ptr)
    return rows,ids,ptr,dict(**info,tests=checks,eval=hx(ids),ptr=hx(ptr))
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    task,ref,proof,sig=context(m,s,a)
    assert not c.dest(1140,m,s,a).exists()
    out=c.folder(1140,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,None);initial=color.initial(r)
    assert initial==sig["initial"] and read(out/"environment.json")["device"]==sig["device"]
    rows,ids,ptr,info=prepare(q.r.CachedSize(r.tok),task,proof,sig)
    print(m,a,info["cost"],len(ids),initial,flush=True)
    start=time.monotonic();bill=l.train(r,rows);trained=color.initial(r)
    assert initial!=trained
    finish=time.monotonic()
    raw=[]
    for j in range(0,len(ids),1600):
        raw.extend(l.generate(r,ids[j:j+1600],cap=maps.CAP))
        print(m,a,len(raw),round(time.monotonic()-tic,2),flush=True)
    assert len(raw)==len(ids)
    put(out/"predictions.json",raw);put(out/"pointers.json",ptr)
    assert sig==context(m,s,a)[3]
    put(out/"sealed.json",dict(sig=sig,job=job,hashes=origin.base.assets(out),initial=initial,trained=trained,
        steps=hx(rows),details=info,bill=bill,seconds=time.monotonic()-tic,train=finish-start,
        peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,ref,proof,sig=context(m,s,a)
    out=c.folder(1140,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["hashes"]==origin.base.assets(out) and seal["job"]==job
    assert seal["initial"]==sig["initial"] and read(out/"environment.json")["device"]==sig["device"]
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,ptr,info=prepare(tk,task,proof,sig)
    assert info==seal["details"] and seal["steps"]==hx(rows)
    assert ptr==read(out/"pointers.json")
    l.checkbill(seal["bill"],rows)
    raw=read(out/"predictions.json")
    assert len(raw)==len(ids)
    panels,images=origin.base.expand(tk,task,ref,raw,ptr)
    body=dict(panels=panels,details=info,padded=seal["bill"]["padded"],
           **{k:seal[k] for k in ("steps","initial","trained","seconds","train")})
    receipt.register(out,1140,job,m,s,a,body,images)

def pre(m):
    task,ref,proof,sig=context(m,SEED,ARMS[0])
    tk=q.r.CachedSize(c.get_tokenizer(m))
    bank0=f.bank(tk,task,proof,sig)
    changed={hx(assign(bank0,dict(sig,arm=a))[0]) for a in ARMS}
    assert len(changed)==5
    assert len(prepare(tk,task,proof,sig)[1])==14400
    print("passed",m,sig["edit"],sig["device"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
