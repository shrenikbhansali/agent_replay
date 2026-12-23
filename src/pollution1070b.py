"""Different assignments of the weak but actually wrong GetMap calls, in the exact same batches."""
import sqlite3,sys,os,tempfile,time
from pathlib import Path
from collections import Counter
import prior1067 as old
from prior1067 import q,br,l,c,d,server,maps,ap,receipt,hx,sha,read,put,ROOT,CAP,PANEL
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1070_pre.md"
ARMS=("Bad","Gold","Omit","Repeat","Observed")
def context(m,s,a):
    assert a in ARMS
    task,ref,src,path,base=old.context(m,s,"Weak_T")
    return task,ref,src,path,dict(base,arm=a,files={**base["files"],**c.pins([HERE,DOC])})
def slots(tk,task,bank):
    weak=bank["weak"];good={k:(offers,y,accepted) for k,offers,y,accepted in bank["exact"]}
    data={x["key"]:x for x in task["practice"]}
    assert list(good)==[k for k,*_ in weak]
    cases=[];issues=[];synth=[];counter=Counter()
    for j,(key,offers,mask,commands) in enumerate(weak):
        stock,truth,accepted=good[key];assert offers==stock and accepted
        if j%4==0:cases.append([])
        for cur,prev,ans in commands:
            i=2*cur+prev
            if truth[i]:
                assert [cur,prev,ans] in accepted
                cases[-1].append((key,[(offers[i],ans)],1))
                continue
            assert maps.valid(tk,ans)!=d.intended(data[key],0,cur) and mask[i]
            candidates=[e for e in accepted if e[0]==cur]
            have=bool(candidates)
            c1,p1,y1=candidates[0] if candidates else accepted[0]
            if have:
                assert (c1,p1)==(cur,1-prev)
                y2=y1
            else:
                sentence=d.prompt(data[key],0,cur,prev)
                target=d.form(d.intended(data[key],0,cur))
                _,pi,y2,_=l.tokenize(tk,[[(key,sentence,target,1.)]])[0][0]
                assert pi==offers[i] and len(y2)<=CAP
                synth.append([key,i])
            assert maps.valid(tk,y2)==d.intended(data[key],0,cur)
            assert maps.valid(tk,y1)==d.intended(data[key],0,c1)
            assert y2!=ans and len(offers[i])+len(y2)<=4096
            variants=[(offers[i],ans),(offers[i],y2),(offers[2*c1+p1],y1)]
            cases[-1].append((key,variants,int(have)))
            issues.append([key,i,2*c1+p1,len(ans),len(y2)])
            counter["same_tokens"]+=int(len(ans)==len(y2))
            counter["same_client"]+=int(c1==cur)
    return cases,dict(items=issues,synth=synth,donors=dict(counter),questions=len(weak),rows=hx(cases))
def assign(cases,a):
    rows=[];credit=[];active=[]
    for batch in cases:
        on=[];ghost=[];status=[]
        for k,versions,have in batch:
            chosen=0 if len(versions)==1 else {"Omit":-1,"Repeat":2,"Bad":0,"Gold":1,"Observed":have}[a]
            status.append(chosen)
            for i,(pi,y) in enumerate(versions):
                ghost.append((k,pi,y,float(i==chosen)))
                if i==chosen:on.append((k,pi,y))
        assert on;rows.append(ghost);credit.append(status);active.append(on)
    cost=l.summarize(rows)
    assert cost["mass"]==cost["nonzero"]
    return rows,dict(credit=hx(credit),active=hx(active),active_inputs=hx([[(k,pi) for k,pi,y in t] for t in active]),
          in_tokens=sum(len(pi) for step in active for k,pi,y in step),
          out_tokens=sum(len(y) for step in active for k,pi,y in step))
def expand(bank,s,a):
    t,_=old.allocate(bank["weak" if a=="Bad" else "exact"],s,"T")
    return hx([[(k,pi,y) for k,pi,y,w in step if w] for step in t])
def prep(tk,m,s,a,task,ref,src,path):
    items,ids,info=old.bank(tk,m,s,task,ref,src,path)
    cases,j=slots(tk,task,items)
    assert len(j["items"])==info["counts"]["weak"]-info["counts"]["exact"]>0
    rows,q0=assign(cases,a)
    assert l.summarize(rows)["mass"]==info["counts"]["exact" if a=="Omit" else "weak"]
    if a in ("Bad","Omit"):assert q0["active"]==expand(items,s,a)
    return rows,ids,dict(**info,**j,**q0)
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    task,ref,src,path,sig=context(m,s,a)
    assert not c.dest(1070,m,s,a).exists()
    folder=c.folder(1070,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,src/"adapter.safetensors")
    tk=q.r.CachedSize(engine.tok)
    rows,ids,meta=prep(tk,m,s,a,task,ref,src,path)
    print(m,s,a,l.summarize(rows),len(meta["items"]),meta["synth"],flush=True)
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
    folder=c.folder(1070,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==maps.assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,meta=prep(tk,m,s,a,task,ref,src,path)
    assert z["steps"]==hx(rows) and z["design"]==meta
    l.checkbill(z["bill"],rows)
    table,rendered=maps.collect(tk,task,ref,ids,read(folder/"generations.json"))
    receipt.register(folder,1070,job,m,s,a,dict(details=meta,panels=table,train=z["train"],seconds=z["seconds"],
        peak=z["peak"],cost=l.summarize(rows),padded=z["bill"]["padded"]),rendered)
def pre(m,s="106601"):
    task,ref,src,path,sig=context(m,s,"Bad")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    items,ids,info=old.bank(tk,m,s,task,ref,src,path)
    cases,stats=slots(tk,task,items)
    print(m,info["counts"],len(stats["items"]),stats["donors"],stats["synth"],flush=True)
    stamps={}
    for a in ARMS:
        rows,j=assign(cases,a)
        meta=dict(**info,**stats,**j)
        assert meta['donors']==stats['donors']
        if a in ("Bad","Omit"):assert j["active"]==expand(items,s,a)
        if a in ("Bad","Gold","Observed"):
            assert stamps.setdefault("same",j["active_inputs"])==j["active_inputs"]
        costs=l.summarize(rows)
        for k in ("steps","inp","out","n"):assert stamps.setdefault(k,costs[k])==costs[k]
        assert costs["nonzero"]==info["counts"]["exact" if a=="Omit" else "weak"]
        print(m,a,costs["mass"],j["in_tokens"],j["out_tokens"],flush=True)
    old.tempverify(tk,task,ref)
    print("passed",m,s,flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

