"""Give each edit the same eight verified presentations in both passes, against the 1144 complement."""
import os,sys,time
from pathlib import Path
from collections import Counter
import order1144 as t
from order1144 import c,l,br,q,st,ROOT,origin,sha,read,hx,put,SEED,maps,color,receipt,rate,train
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1147_pre.md"
BLOCK=c.P/"1144/block.json"
ARMS=("RepeatE","RepeatO","RepeatA")

def sequence(a,plan):
    assert a in ARMS
    choices=plan["choices"]
    first="".join(next(h for h in "EO" if choices[h][i]==v) for i,v in enumerate(choices[a[-1]]))
    assert len(first)==64 and (first==a[-1]*64 if a[-1]!="A" else first.count("E")==32)
    return first*2

def context(m,s,a):
    task,ref,tables,sig=t.context(m,s,"BlockE")
    sig["files"].update(c.pins([HERE,DOC,BLOCK]))
    sig.update(study=1147,arm=a,pass_order=sequence(a,sig["plan"]))
    return task,ref,tables,sig

def inputs(tk,task,ref,tables,sig):
    return (*t.inputs(tk,task,ref,tables,sig),sig["plan"],sig["model"])

def common(design):
    return {k:v for k,v in design.items() if k not in ("all_credits","batches")}

def assign(pair,ids,ptr,meta,plan,m,a):
    s=sequence(a,plan)
    rows=[pair[h][0][j%64] for j,h in enumerate(s)]
    assert rows[:64]==rows[64:]
    data=[(k,hx([p,y])) for step in rows for k,p,y,w in step if w]
    groups=sorted(hx(step) for step in rows)
    assert len(data)==1024
    for v,n in [([k for k,h in data],512),([h for k,h in data],512),(groups,64)]:
        assert len(set(v))==n and set(Counter(v).values())=={2}
    assert all(sum(x[3] for x in step)==8 for step in rows)
    cost=l.summarize(rows)
    assert cost["steps"]==128 and cost["n"]==2048 and cost["nonzero"]==cost["mass"]==1024
    fixed=dict(cost=cost,passes=pair["E"][1]["fixed"],rate=rate(),
               targets=hx([v[2] for step in rows for v in step if v[3]]),
               physical=hx([[v[:3] for v in step] for step in rows]),tests=meta,eval=hx(ids),ptr=hx(ptr))
    assert fixed==common(read(BLOCK)["checks"][m]["common"]["design"])
    return rows,ids,ptr,dict(fixed=fixed,pass_order=s,retained=hx(data),all_credits=hx(sorted(data)),batches=hx(groups))

def prepare(tk,*v):
    return assign(*inputs(tk,*v),v[-1]["arm"])

def pre(n,m):
    v=context(m,SEED,ARMS[0])
    tk=q.r.CachedSize(c.get_tokenizer(m))
    mem=inputs(tk,*v);stamps=set()
    for a in ARMS:
        rows,ids,ptr,info=assign(*mem,a)
        if a!="RepeatA":
            side={"RepeatE":"BlockO","RepeatO":"BlockE"}[a]
            other=t.assign(*mem[:4],side)[0]
            assert rows[:64]==other[:64]
            assert all(x!=y for x,y in zip(rows[64:],other[64:],strict=True))
        stamps.add(hx(rows))
    assert len(stamps)==len(ARMS)
    print("checked",m,rate(),info["fixed"]["cost"],flush=True)

def run(n,m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    v=context(m,s,a);sig=v[-1]
    assert not c.dest(n,m,s,a).exists()
    out=c.folder(n,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,None);initial=color.initial(r)
    rows,ids,ptr,info=prepare(q.r.CachedSize(r.tok),*v)
    start=time.monotonic();bill=train(r,rows,sig["rate"]);trained=color.initial(r);finish=time.monotonic()
    assert initial!=trained
    raw=[]
    for j in range(0,len(ids),1600):
        raw.extend(l.generate(r,ids[j:j+1600],cap=maps.CAP))
        print(m,a,len(raw),round(time.monotonic()-tic,2),flush=True)
    assert len(raw)==6400
    put(out/"predictions.json",raw);put(out/"pointers.json",ptr)
    assert context(m,s,a)[-1]==sig
    put(out/"sealed.json",dict(sig=sig,job=job,hashes=origin.base.assets(out),initial=initial,trained=trained,
        steps=hx(rows),details=info,bill=bill,seconds=time.monotonic()-tic,train=finish-start,
        peak=torch.cuda.max_memory_allocated()),True)
def verify(n,job,m,s,a):
    v=context(m,s,a);sig=v[-1]
    out=c.folder(n,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["hashes"]==origin.base.assets(out) and seal["job"]==job
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,ptr,info=prepare(tk,*v)
    assert info==seal["details"] and seal["steps"]==hx(rows) and ptr==read(out/"pointers.json")
    assert seal["bill"]["lr"]==sig["rate"]
    l.checkbill(seal["bill"],rows)
    raw=read(out/"predictions.json")
    assert len(raw)==len(ids)
    panels,images=origin.base.expand(tk,v[0],v[1],raw,ptr)
    body=dict(panels=panels,details=info,padded=seal["bill"]["padded"],
           **{k:seal[k] for k in ("steps","initial","trained","seconds","train")})
    receipt.register(out,n,job,m,s,a,body,images)

if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](1147,*sys.argv[2:])
