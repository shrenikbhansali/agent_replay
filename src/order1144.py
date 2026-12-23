"""When the entire approved dataset and semantic curriculum are identical, change credit over time."""
import math,os,sys,time,sqlite3
from pathlib import Path
from collections import Counter
import arrays1137 as f
from arrays1137 import c,l,br,q,st,ROOT,origin,sha,read,hx,put,SEED,maps,color,receipt
from prior1067 import ap
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1144_pre.md"
SOURCE=c.P/"1138/five.json"
STYLES=("Block","Alternate","Runs","Middle")
ARMS=[k+h for k in STYLES for h in "EO"]
def rate():
    return math.fsum(ap.core.adjust(j,128,l.LR) for j in range(128))/128
def sequence(a):
    assert a in ARMS
    name=a[:-1];end=a[-1]
    other={"E":"O","O":"E"}
    if name=="Middle":
        second="EO"*8+end*32+"EO"*8
    else:
        k={"Block":64,"Runs":8,"Alternate":1}[name]
        second="".join(end if (63-i)//k%2==0 else other[end] for i in range(64))
    first="".join(other[v] for v in second)
    s=first+second
    assert Counter(s)=={"E":64,"O":64}
    if name in ("Runs","Alternate"):assert second.count(end)==32
    return s
def context(m,s,a):
    assert m in f.u.STUDENTS and s==SEED
    task,ref,tables,sig=f.context(1138,m,s,"NamedE")
    sig["files"].update(c.pins([HERE,DOC,SOURCE,Path(ap.core.__file__)]))
    sig.update(study=1144,arm=a,pass_order=sequence(a),rate=rate())
    return task,ref,tables,sig
def inputs(tk,task,ref,tables,sig):
    plan=sig["plan"]
    bank=f.bank(1138,tk,task,tables,plan)
    pair={h:f.assign(bank,tables,dict(sig,arm="Named"+h)) for h in "EO"}
    assert plan["role"]=="Named" and plan["complete"]==64
    assert pair["E"][1]["fixed"]==pair["O"][1]["fixed"]
    for e,o in zip(pair["E"][0],pair["O"][0],strict=True):
        assert len(e)==len(o)==16
        assert all(x[:3]==y[:3] and x[3]+y[3]==1 for x,y in zip(e,o,strict=True))
        assert [x[2] for x in e if x[3]]==[x[2] for x in o if x[3]]
    ids,ptr,meta=f.prompts(tk,task,"Named")
    return pair,ids,ptr,meta
def assign(pair,ids,ptr,meta,a):
    s=sequence(a)
    rows=[pair[h][0][j%64] for j,h in enumerate(s)]
    data=[(k,hx([p,y])) for step in rows for k,p,y,w in step if w]
    groups=sorted(hx(step) for step in rows)
    assert groups==sorted(hx(z) for h in "EO" for z in pair[h][0])
    assert len(data)==len(set(k for k,h in data))==1024 and len(set(groups))==128
    assert len(set(v for k,v in data))==1024
    assert all(sum(x[3] for x in step)==8 for step in rows)
    cost=l.summarize(rows)
    assert cost["steps"]==128 and cost["n"]==2048 and cost["nonzero"]==cost["mass"]==1024
    fixed=dict(cost=cost,passes=pair["E"][1]["fixed"],all_credits=hx(sorted(data)),rate=rate(),
               batches=hx(groups),targets=hx([v[2] for step in rows for v in step if v[3]]),
               physical=hx([[v[:3] for v in step] for step in rows]),tests=meta,eval=hx(ids),ptr=hx(ptr))
    return rows,ids,ptr,dict(fixed=fixed,pass_order=s,retained=hx(data))
def prepare(tk,*v):
    return assign(*inputs(tk,*v),v[-1]["arm"])
def pre(n,m):
    v=context(m,SEED,ARMS[0])
    tk=q.r.CachedSize(c.get_tokenizer(m))
    mem=inputs(tk,*v);ref=read(SOURCE)["checks"][m]["common"]
    controls={};stamps=set()
    for a in ARMS:
        rows,ids,ptr,info=assign(*mem,a)
        fixed=info["fixed"]
        assert controls.setdefault("fixed",fixed)==fixed
        assert fixed["eval"]==ref["evaluation"] and fixed["ptr"]==ref["indices"] and fixed["tests"]==ref["prompts"]
        stamps.add(hx(rows))
    assert len(stamps)==len(ARMS)
    assert [j for j,(u,v) in enumerate(zip(sequence("MiddleE"),sequence("MiddleO"))) if u!=v]==list(range(16,48))+list(range(80,112))
    print("checked",m,rate(),controls["fixed"]["cost"],flush=True)

def train(r,rows,lr):
    """Training loop of cxlearn938 with a fixed nominal learning rate."""
    import torch
    core=ap.core
    r.opt=None
    opt=torch.optim.AdamW(r.params,lr=lr,weight_decay=.01,fused=True)
    r.net.train()
    bill=l.summarize(rows)
    bill.update(padded=0,loss=[],grad=[],lr=lr)
    assert len(rows)==128 and lr==rate()
    for step in rows:
        batch=[(i,p,a) for i,(k,p,a,w) in enumerate(step)]
        mass=sum(w for _,_,_,w in step)
        assert mass>0
        assert all(g["lr"]==lr for g in opt.param_groups)
        opt.zero_grad(set_to_none=True)
        loss_total=torch.zeros((),device="cuda")
        for micro in core.stepsizes(sorted(batch,key=lambda x:len(x[1])+len(x[2])),tokens=r.budget):
            ids,target,owner,pos=core.pack(r.tok,micro)
            bill["padded"]+=int(ids.numel())
            hidden=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
            logits=l.readout(r,hidden[owner,pos])
            losses=torch.nn.functional.cross_entropy(logits.float(),target,reduction="none")
            weights=torch.tensor([step[i][3]/len(a) for i,p,a in micro],device="cuda",dtype=torch.float32)[owner]
            loss=(losses*weights).sum()/mass
            loss.backward();loss_total+=loss.detach()
            del ids,hidden,logits,losses,loss,weights
        norm=torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True)
        opt.step()
        bill["loss"].append(round(float(loss_total),8))
        bill["grad"].append(round(float(norm),7))
    opt.zero_grad(set_to_none=True)
    r.net.eval()
    return bill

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
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](1144,*sys.argv[2:])
