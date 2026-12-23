"""Budget-matched trial allocation, retention of mass per approval, same 730 test prompts."""
import os,sys,time,sqlite3
from pathlib import Path
from collections import Counter
import numpy as np
import update1011 as swap
from update1011 import w10,f,u,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,CAP,dump,parse
from filter1000 import NAMES,chosen,canonical
DOC=ROOT/"notes/1027_pre.md"
POLICIES=("T","I","U","Switch","OneT","OneMenu","OneU","OneCross")
def design(a):
    amount,policy=a.split("_");assert policy in POLICIES
    n=int(amount);one=policy.startswith("One")
    assert n in ((192,384,732) if one else (192,384,732,1464,2932))
    return n,policy,"One" if one else "Four",n if one else n//4
def context(m,s,a):
    design(a)
    b,w,book,d,sig=u.context(m,s,"T")
    files=[Path(__file__),DOC,Path(swap.__file__),swap.D2]
    return b,w,book,d,dict(sig,arm=a,files={**sig["files"],**c.pins(files)})
def stats(Y):
    votes=np.array(Y,float)
    assert votes.shape==(len(Y),4) and np.isin(votes,[0,1]).all()
    n=votes.sum(1);mask=n>0
    a,b,c0,d=votes.T
    total=(a+d).sum()
    divisor=np.where(mask,n,1.)
    independent=np.stack([(a+b)*(a+c0),(a+b)*(b+d),(c0+d)*(a+c0),(c0+d)*(b+d)],axis=1)/divisor[:,None]
    loss=a+d-independent[:,0]-independent[:,3]
    assert np.allclose(loss,2*(a*d-b*c0)/divisor)
    assert np.allclose(independent.sum(1),n)
    table=Counter("".join(str(int(u)) for u in label) for label in votes)
    patterns={format(i,"04b"):table[format(i,"04b")] for i in range(16)}
    failed=independent*(1-votes)
    return dict(by_view=dict(zip(NAMES,votes.sum(0).astype(int).tolist())),patterns=patterns,
          diagonal=float(total),share=float(total/max(n.sum(),1)),removed=float(loss.sum()),
          diagonal_i=float(total-loss.sum()),share_i=float((total-loss.sum())/max(n.sum(),1)),
          changes=int((np.abs(loss)>1.e-8).sum()),n_more=int((loss< -1e-8).sum()),
          n_less=int((loss>1e-8).sum()),support_i=int((independent>0).sum()),
          failed_credit=float(failed.sum()),failed_by_view=dict(zip(NAMES,failed.sum(0).tolist())))

def select(tk,b,book,ids,choices,gens,s,mode,ordered):
    books=[b["books"]["0"],book]
    lookup=[{t["action"]:k for k,t in y.items()} for y in books]
    assert all(len(z)==23 for z in lookup)
    rows=[];items=[];inputs=outputs=0;seen=[];kept=[]
    for i,x in enumerate(ordered):
        labels=[0]*4;targets=set()
        assert choices[mode][i]==chosen(x,s,mode)
        for j in choices[mode][i]:
            index=4*i+j
            inputs+=len(ids[index]);outputs+=len(gens[index])
            assert ids[index] is not None and gens[index] is not None
            text=parse(l.answer(tk,gens[index],cap=CAP))
            goal=v.shift(x,books[j//2])
            success=bool(text[0]==goal["action"] and text[1] is not None and dump(text[1])==dump(goal["args"]))
            labels[j]=int(success);seen.append(index)
            if success:
                recovered=canonical(text,books[j//2],lookup[j//2])
                assert recovered is not None
                assert recovered==x["action"]+" "+dump(x["args"])
                targets.add(recovered)
        if targets:
            assert len(targets)==1
            target=targets.pop()
            items.append((x,labels,target))
            kept.append((x["key"],target))
        rows.append(labels)
    items.sort(key=lambda z:hx(["944order",int(s),"shared",z[0]["key"]]))
    assert len(seen)==len(set(seen))==len(ordered)*(4 if mode=="Four" else 1)
    return items,dict(mode=mode,observed=len(seen),indices=hx(seen),inputs=inputs,outputs=outputs,
            covered=len(items),accepted=sum(map(sum,rows)),grades=rows,targets=hx(kept),**stats(rows))


def mask(tk,b,book,d,m,s):
    ids,choices,sig=f.encode(tk,b,book,s)
    assert sig==read(d/"sealed.json")["details"]
    responses=read(d/"generations.json")
    assert len(ids)==len(responses)==733*4
    ref=read(c.dest(1000,m,s,"Grid")/"summary.json")["tables"]
    order=sorted(range(733),key=lambda i:hx(["944order",int(s),"shared",b["wave1"][i]["key"]]))
    def prefix(a):
        budget,policy,mode,n=design(a)
        ix=order[:n];seen=[b["wave1"][i] for i in ix]
        allowed=[choices[mode][i] for i in ix]
        X=[ids[4*i+j] if j in use else None for i,use in zip(ix,allowed) for j in range(4)]
        Y=[responses[4*i+j] if j in use else None for i,use in zip(ix,allowed) for j in range(4)]
        assert sum(z is not None for z in Y)==sum(z is not None for z in X)==budget
        items,info=select(tk,b,book,X,{mode:allowed},Y,s,mode,seen)
        assert info["grades"]==[ref[mode]["grades"][i] for i in ix]
        assert info["observed"]==budget
        info.update(dialogues=len({x["dialogue"] for x in seen}),offers=n,requests=hx(ix),
                    permitted=hx([X,Y]),distinct_approved=len({x["dialogue"] for x,_,_ in items}))
        return items,info
    return prefix

def material(tk,b,book,items,stats,a,s):
    _,policy,mode,n=design(a)
    if policy=="Switch" and stats["patterns"]["1001"]:
        rows,details=swap.trainset(tk,b,book,items,stats,"Switch",s)
    else:
        rows,details=u.trainset(tk,b,book,items,stats,"T" if policy=="Switch" else policy)
    bill=l.summarize(rows)
    assert bill["n"]==4*stats["covered"] and bill["steps"]==(stats["covered"]+3)//4
    assert abs(bill["mass"]-stats["accepted"])<1.e-5
    return rows,details

def panel(tk,b):
    raw,info,_=r.render(b)
    ev={}
    for k in ("X","C","D"):
        views,group=("DL","legacy") if k=="D" else (r.VIEWS,"current")
        texts=raw[group][views.index(k)::len(views)]
        ev[k]=l.inputs(tk,texts)
        assert len(ev[k])==730 and max(map(len,ev[k]))+CAP<=4096
    return ev,info
def prep(tk,b,book,d,m,s,a):
    items,stats0=mask(tk,b,book,d,m,s)(a)
    rows,q0=material(tk,b,book,items,stats0,a,s)
    ev,info=panel(tk,b)
    return rows,ev,info,dict(**q0,eval_hash={k:hx(ids) for k,ids in ev.items()},version=hx(info))
def grade(tk,ev,b,info):
    assert set(ev)==set("XCD")
    result={"D":l.grade(tk,ev["D"],b["dev_eval"],views="D",cap=CAP)["strict"][:,0].tolist()}
    idx={k:v.crosswalk(b["books"][k]) for k in ("2","3")}
    for view in "XC":
        rows=[]
        for x,y,props in zip(b["dev_eval"],ev[view],info,strict=True):
            ver=props["version"];book=b["books"][ver]
            z=l.answer(tk,y,cap=CAP)
            g=dict(zip(v.FIELDS,v.assess(z,x,book,idx[ver]),strict=True))
            name,args=r.f.translate(b,x,ver,parse(z));gold=v.shift(x,book)
            fix=name==gold["action"] and args is not None and dump(args)==dump(gold["args"])
            assert not g["exact"] or fix
            rows.append([int(g["exact"]),int(g["well_formed_schema"]),int(fix),int(g["method"])])
        for name,col in zip(("","valid","aligned","method"),zip(*rows),strict=True):
            result[name+view]=list(col)
    return result
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,book,source,sig=context(m,s,a)
    assert not c.dest(1027,m,s,a).exists()
    folder=c.folder(1027,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,ev,info,details=prep(q.r.CachedSize(engine.tok),b,book,source,m,s,a)
    print(m,a,l.summarize(rows),details["assignment"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("trained",a,round(t1-t0,2),flush=True)
    gens={}
    for k,seqs in ev.items():
        gens[k]=l.generate(engine,seqs,cap=CAP)
        print(k,len(seqs),round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,bill=bill,hashes=r.assets(folder,True),
             seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,w,book,source,sig=context(m,s,a)
    folder=c.folder(1027,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==r.assets(folder,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,info,details=prep(tk,b,book,source,m,s,a)
    assert details==z["details"]
    l.checkbill(z["bill"],rows)
    y=read(folder/"generations.json")
    assert set(y)==set(ev)
    g=grade(tk,y,b,info)
    result=dict(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),seconds=z["seconds"],
             prep_train_s=z["prep_train_s"],padded=z["bill"]["padded"],peak=z["peak"],grades=g,
             inputs=sum(sum(map(len,w0)) for w0 in ev.values()),outputs=sum(sum(map(len,w0)) for w0 in y.values()))
    print(a,{k:round(np.mean(v)*100,2) for k,v in g.items()},flush=True)
    c.certify(folder,c.dest(1027,m,s,a),result,job)

def pre(m,s="94301"):
    b,w,book,d,sig=context(m,s,"732_T")
    tk=q.r.CachedSize(c.get_tokenizer(m));prefix=mask(tk,b,book,d,m,s)
    for n in (192,384,732,1464,2932):
        for a in ("T","OneT"):
            if a.startswith("One") and n>732:continue
            key=str(n)+"_"+a
            items,stats0=prefix(key)
            assert len(items)==stats0["covered"]>0
            if n==732:
                rows,details=material(tk,b,book,items,stats0,key,s)
                if a=="T" and stats0["patterns"]["1001"]:
                    z,_=swap.weights(items,"Switch",s)
                    swap.check_switch(u.arrange(rows,z),items,"Switch",s)
                for other in POLICIES:
                    if other=="Switch" or other.startswith("One")!=a.startswith("One"):continue
                    mode,act=u.split(other)
                    u.validate(u.arrange(rows,u.specific(items,mode,act)),items,mode,act)
            print(m,key,len(items),stats0["accepted"],stats0["patterns"]["1001"],flush=True)
    ev,info=panel(tk,b)
    if c.dest(1001,m,s,"T").joinpath("checked.json").exists():
        folder,_=w10.previous(1001,m,s,"T",u.context(m,s,"T")[-1])
        out=read(folder/"generations.json")
        chosen0={k:out["current"][r.VIEWS.index(k)::len(r.VIEWS)] for k in "XC"}
        chosen0["D"]=out["legacy"][::2]
        g=grade(tk,chosen0,b,info)
        ref=read(c.dest(1001,m,s,"T")/"summary.json")
        for k in "XC":
            d0=ref["current"]["grades"]
            for key0,type0 in [("","exact"),("aligned","reconciled"),("valid","well_formed_schema"),("method","method")]:
                assert g[key0+k]==np.array(d0[type0])[:,r.VIEWS.index(k)].tolist()
        assert g["D"]==np.array(ref["legacy"]["grades"]["strict"])[:,0].tolist()
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
