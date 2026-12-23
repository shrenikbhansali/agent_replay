"""Collect every menu and example pairing before verification on the same practice requests."""
import os,sys,time,sqlite3
from pathlib import Path
from collections import Counter
import numpy as np
import match974 as r
from match974 import h,q,p,c,v,br,ap,l,read,put,ROOT,hx,sha,CAP,parse,dump
DOC=ROOT/"notes/1000_pre.md"
NAMES=("HH","HA","AH","AA")
MODES=("Four","One","New","Past")

def context(m,s,a):
    assert a=="Grid"
    b,d,w,book,src=r.context(m,s,"Human_Agreement")
    assert book==b["books"]["1"]
    return b,d,w,book,dict(src,arm=a,files={**src["files"],**c.pins([DOC,Path(__file__)])})

def chosen(x,s,mode):
    if mode=="Four":return [0,1,2,3]
    if mode=="One":return [int(hx(["1000one",str(s),x["key"]])[:8],16)%4]
    if mode=="New":return [2+int(hx(["1000new",str(s),x["key"]])[:8],16)%2]
    assert mode=="Past"
    return [0]

def design(b,book,s):
    menu=[b["menus"][4],p.declarations(b,4,book)]
    assert menu[0]!=menu[1]
    ps=[]
    choices={j:[] for j in MODES}
    for x in b["wave1"]:
        docs=p.retrieval(b,x,4)
        blocks=[v.block(docs),v.block(docs,book)]
        for i in range(2):
            for j in range(2):
                text="\n\n".join([p.HEAD,menu[i],blocks[j],"Dialogue:\n"+p.history(x)])
                if not i and not j:assert text==p.prompt(b,x,"L")
                ps.append(text)
        for mode in MODES:choices[mode].append(chosen(x,s,mode))
        assert len(set(ps[-4:]))==4
    assert len(ps)==2932
    return ps,choices

def encode(tk,b,book,s):
    ps,choices=design(b,book,s)
    ids=l.inputs(tk,ps)
    assert max(map(len,ids))+CAP<=4096
    return ids,choices,dict(ids=hx(ids),choices=hx(choices),prompt=hx(ps),book=hx(book))

def canonical(prop,book,lookup):
    name,args=prop
    if not name or args is None or name not in lookup:return None
    key=lookup[name]
    inv={v:k for k,v in book[key]["fields"].items()}
    if not set(args)<=set(inv) or not all(isinstance(v,str) for v in args.values()):return None
    result={inv[k]:v for k,v in args.items()}
    assert len(result)==len(args)
    return key+" "+dump(result)

def stats(Y):
    votes=np.array(Y,float)
    assert votes.shape==(733,4) and np.isin(votes,[0,1]).all()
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

def select(tk,b,book,ids,choices,gens,s,mode):
    books=[b["books"]["0"],book]
    lookup=[{t["action"]:k for k,t in y.items()} for y in books]
    assert all(len(z)==23 for z in lookup)
    rows=[];items=[];inputs=outputs=0;seen=[];kept=[]
    for i,x in enumerate(b["wave1"]):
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
    assert len(seen)==len(set(seen))==733*(4 if mode=="Four" else 1)
    return items,dict(mode=mode,observed=len(seen),indices=hx(seen),inputs=inputs,outputs=outputs,
            covered=len(items),accepted=sum(map(sum,rows)),grades=rows,targets=hx(kept),**stats(rows))

def assets(folder):return c.pins([folder/"environment.json",folder/"generations.json"])
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,d,w,book,sig=context(m,s,a)
    assert not c.dest(1000,m,s,a).exists()
    folder=c.folder(1000,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    ids,_,details=encode(q.r.CachedSize(engine.tok),b,book,s)
    print("grid",m,s,len(ids),sum(map(len,ids)),flush=True)
    put(folder/"generations.json",l.generate(engine,ids,cap=CAP))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,hashes=assets(folder),
          seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,d,w,book,sig=context(m,s,a)
    folder=c.folder(1000,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,choices,details=encode(tk,b,book,s)
    assert z["details"]==details
    gens=read(folder/"generations.json")
    assert len(gens)==len(ids)
    old=read(d/"generations.json")["wave1"][3::4]
    legacy=l.grade(tk,old,b["wave1"],views="L",cap=CAP)["strict"][:,0]
    tables={}
    for mode in MODES:
        _,t0=select(tk,b,book,ids,choices,gens,s,mode)
        tables[mode]=t0
        print(mode,{k:t0[k] for k in ("accepted","covered","by_view","diagonal","removed","failed_credit")},flush=True)
        if mode!="Four":
            assert abs(t0["removed"])<1e-7 and t0["accepted"]==t0["covered"]
            for i,view in enumerate(choices[mode]):
                assert sum(t0["grades"][i])==tables["Four"]["grades"][i][view[0]]
    hh=np.array(tables["Four"]["grades"])[:,0]
    assert np.array_equal(hh,l.grade(tk,gens[0::4],b["wave1"],views="L",cap=CAP)["strict"][:,0])
    assert np.array_equal(hh,np.array(tables["Past"]["grades"])[:,0])
    prior=dict(then=int(sum(legacy)),now=int(sum(hh)),flips=int(sum(legacy!=hh)),
                changed_text=sum(a0!=z0 for a0,z0 in zip(old,gens[0::4],strict=True)))
    print("HH",prior,flush=True)
    result=dict(model=m,seed=s,arm=a,details=details,old=prior,tables=tables,seconds=z["seconds"],peak=z["peak"])
    c.certify(folder,c.dest(1000,m,s,a),result,job)

def verified(m,s):
    b,d,w,book,sig=context(m,s,"Grid")
    cert=c.dest(1000,m,s,"Grid")/"checked.json";j=read(cert)
    folder=c.folder(1000,m,s,"Grid",j["gpu"])
    assert j["sealed"]==sha(folder/"sealed.json") and j["summary"]==sha(cert.with_name("summary.json"))
    z=read(folder/"sealed.json")
    assert z["job"]==j["gpu"] and z["sig"]==sig and z["hashes"]==assets(folder)
    return b,w,book,folder,[cert,cert.with_name("summary.json"),folder/"sealed.json",folder/"generations.json"],sig

def pre(m,s="94301"):
    b,d,w,book,sig=context(m,s,"Grid")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,choices,details=encode(tk,b,book,s)
    targets=[v.shift(x,bb)["call"] for x in b["wave1"] for bb in (b["books"]["0"],book)]
    seqs=tk(targets,add_special_tokens=False).input_ids
    raw=[t+[tk.eos_token_id] for t in seqs for _ in range(2)]
    assert max(map(len,raw))<CAP
    for mode in MODES:
        accepted,stat=select(tk,b,book,ids,choices,raw,s,mode)
        assert len(accepted)==733 and stat["observed"]==stat["accepted"]
    test=stats([[int(x) for x in format(i%16,"04b")] for i in range(733)])
    assert test["n_less"]>0 and test["n_more"]>0
    print(m,"passed",len(ids),max(map(len,ids)),flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
