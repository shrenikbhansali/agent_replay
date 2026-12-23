"""Cross the source of next-wave approvals with the source of the continuing weights."""
import sys,time,sqlite3,os
from pathlib import Path
import next1117 as wave
from next1117 import SEED,ARMS,ROOT,c,sha,hx,st,read,put,l,br,q,ap,geo,d,maps,receipt,color
HERE=Path(__file__).resolve()
DOC=wave.CHANGE
def label(a):
    w,y=a.split("_")
    assert w in ARMS and y in ARMS
    return w,y
def context(m,s,a):
    w,y=label(a);assert s==SEED
    task,ref,files,z,pins=wave.history(m)
    pins.update(c.pins([HERE,DOC,wave.HERE,wave.DOC]))
    return task,ref,files[w],z,dict(model=m,seed=s,arm=a,files=pins,adapter=sha(files[w]),initial=z["initial"][w])
def prepare(tk,task,z):
    raw={a:z["selection"][a] for a in ARMS}
    assert z["design"]==wave.design(tk,task)[1]
    cases=task["wave"]
    idx=sorted(range(128),key=lambda i:hx([1118,cases[i]["key"]]))
    groups=[idx[t:t+4] for t in range(0,128,4)]
    missing={a:[j for j,b in enumerate(groups) if not sum(sum(raw[a]["labels"][i]) for i in b)] for a in ARMS}
    skips=sorted(set(j for v in missing.values() for j in v))
    seq=d.sequence(task,"wave");text=[];locations=[]
    for j,ids in enumerate(groups):
        if j in skips:continue
        batch=[];ix=[]
        for i in ids:
            for k in range(4):
                pos=4*i+k
                x,w,cur,prev=seq[pos]
                assert x==cases[i] and 2*cur+prev==k
                y=d.form(d.intended(x,w,cur));p=d.prompt(x,w,cur,prev)
                assert hx(y)==z["design"]["targets"][pos]
                batch.append((x["key"]+"_"+str(cur)+str(prev),p,y,1.))
                ix.append(pos)
        text.append(batch);locations.append(ix)
    steps=l.tokenize(tk,text)
    assert len(steps)==32-len(skips)>0
    assert all(len(b)==16 for b in steps)
    for i,b in zip(locations,steps,strict=True):
        for pos,(_,p,y,w) in zip(i,b,strict=True):
            x,world,cur,prev=seq[pos]
            assert maps.valid(tk,y)==d.intended(x,world,cur)
            assert y[-1]==tk.eos_token_id and len(p+y)<=4096
    ids,tests=maps.encode(tk,task,geo.PANEL)
    common=dict(skipped=skips,empty=missing,batches=hx(groups),tests=tests,physical=hx(steps),
       prompts=hx([[p for k,p,y,w in b] for b in steps]),unweighted=hx([[y for k,p,y,w in b] for b in steps]))
    variations={}
    constraints={}
    for a in ARMS:
        r=raw[a]
        rows=[];active=[];credit=[];canonical=0
        for loc,b in zip(locations,steps,strict=True):
            row=[];weights=[]
            for pos,(k,x,y,_) in zip(loc,b,strict=True):
                wt=r["labels"][pos//4][pos%4]
                assert wt in (0,1) and bool(wt)==bool(r["canonical"][pos])
                if wt:
                    truth=z["design"]["targets"][pos]
                    assert truth==r["canonical"][pos]
                    active.append(truth);canonical+=int(r["literal"][pos]==truth)
                weights.append(wt);row.append((k,x,y,float(wt)))
            assert sum(weights)>0
            rows.append(row);credit.append(weights)
        cost=l.summarize(rows)
        assert n_active(r,groups,skips)==cost["mass"]==cost["nonzero"]==len(active)
        for key in ("n","steps","inp","out"):assert constraints.setdefault(key,cost[key])==cost[key]
        variations[a]=rows,dict(**common,log=a,cost=cost,observed=r["n"],retained=len(active),
              normalized=len(active)-canonical,credits=credit,answers=hx(active))
    return variations,ids
def n_active(r,groups,skips):
    return r["n"]-sum(sum(r["labels"][i]) for j in skips for i in groups[j])
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    task,ref,file,z,sig=context(m,s,a)
    assert not c.dest(1118,m,s,a).exists()
    out=c.folder(1118,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,file);initial=color.initial(r)
    assert initial==sig["initial"]
    choices,ids=prepare(q.r.CachedSize(r.tok),task,z)
    w,log=label(a);rows,meta=choices[log]
    print(m,s,a,meta["cost"],meta["skipped"],meta["normalized"],initial,flush=True)
    begin=time.monotonic();bill=l.train(r,rows);ap.core.save(r,out/"adapter.safetensors")
    finish=time.monotonic();raw={}
    for k,vec in ids.items():
        raw[k]=l.generate(r,vec,cap=maps.CAP)
        print(k,len(vec),round(time.monotonic()-tic,1),flush=True)
    put(out/"generations.json",raw)
    assert context(m,s,a)[4]==sig
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=maps.assets(out),steps=hx(rows),initial=initial,
          details=meta,bill=bill,seconds=time.monotonic()-tic,train=finish-begin,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,ref,file,z,sig=context(m,s,a)
    out=c.folder(1118,m,s,a,job)
    seal=read(out/"sealed.json")
    assert seal["job"]==job and seal["sig"]==sig and seal["hashes"]==maps.assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    choices,ids=prepare(tk,task,z);rows,meta=choices[label(a)[1]]
    assert seal["details"]==meta and seal["initial"]==sig["initial"] and seal["steps"]==hx(rows)
    l.checkbill(seal["bill"],rows)
    body=dict(cost=l.summarize(rows),padded=seal["bill"]["padded"],
       **{k:seal[k] for k in ("details","steps","initial","seconds","train","peak")})
    panels,img=maps.collect(tk,task,ref,ids,read(out/"generations.json"))
    receipt.register(out,1118,job,m,s,a,dict(**body,panels=panels),img)
def pre(m):
    task,ref,file,z,sig=context(m,SEED,"Min_Min")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    assert wave.history(m,tk)[3]==z
    choices,ids=prepare(tk,task,z)
    prior=read(c.dest(1095,m,SEED,"G_olmo7")/"summary.json")
    for key,(rows,meta) in choices.items():
        assert meta["tests"]==prior["details"]["tests"]
        assert meta["observed"]==meta["retained"] or meta["skipped"]
        print(m,key,meta["cost"],meta["skipped"],meta["normalized"],hx(rows),flush=True)
    print("passed",m,flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
