"""Fresh second-wave practice with the acquired parent or a certified updated adapter."""
import os,sys,time,sqlite3
from pathlib import Path
from collections import Counter
import numpy as np
import selection1001 as u
from selection1001 import f,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,CAP,dump,parse
from filter1000 import NAMES,canonical,assets
DOC=ROOT/"notes/1010_pre.md"

def previous(study,m,s,a,sig,verify_assets=True):
    dest=c.dest(study,m,s,a)
    cert=dest/"checked.json";out=dest/"summary.json"
    z=read(cert);folder=c.folder(study,m,s,a,z["gpu"])
    seal=folder/"sealed.json";spec=read(seal)
    assert z["sealed"]==sha(seal) and z["summary"]==sha(out)
    assert spec["job"]==z["gpu"] and spec["sig"]==sig
    assert spec["hashes"]==(r.assets(folder,True) if verify_assets else assets(folder))
    return folder,[cert,out,seal]

def context(m,s,a):
    assert a in ("T","I","U","B","Switch")
    if a=="B":
        b,d,w,book,src=f.context(m,s,"Grid")
        files=[Path(f.__file__),f.DOC,w]
    else:
        module=u
        if a=="Switch":import update1011 as module
        if module is u:
            b,w,book,d,src=u.context(m,s,a)
            fit=1001
        else:
            fit=1012
            b,w,book,d,src=module.context(m,s,a)
        folder,files=previous(fit,m,s,a,src)
        w=folder/"adapter.safetensors"
        files.append(w)
    files.extend([DOC,Path(__file__),Path(u.__file__),u.DOC])
    return b,w,book,dict(model=m,seed=s,arm=a,files={**src["files"],**c.pins(files)})

def encode(tk,b,book):
    menu=[b["menus"][4],p.declarations(b,4,book)]
    ps=[];xs=b["wave2"]
    assert len(xs)==305 and len({x["dialogue"] for x in xs})==130
    assert not ({x["dialogue"] for x in xs}&{x["dialogue"] for k in ("teach","wave1","dev_eval") for x in b[k]})
    for x in xs:
        docs=p.retrieval(b,x,4)
        blocks=[v.block(docs),v.block(docs,book)]
        for i in range(2):
            for j in range(2):
                text="\n\n".join([p.HEAD,menu[i],blocks[j],"Dialogue:\n"+p.history(x)])
                if not i and not j:assert text==p.prompt(b,x,"L")
                ps.append(text)
        assert len(set(ps[-4:]))==4
    ids=l.inputs(tk,ps)
    assert len(ids)==1220 and max(map(len,ids))+CAP<=4096
    return ids,dict(ids=hx(ids),prompt=hx(ps),book=hx(book))

def stats(Y):
    votes=np.array(Y,float)
    assert votes.shape==(305,4) and np.isin(votes,[0,1]).all()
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

def select(tk,b,book,ids,gens,s):
    books=[b["books"]["0"],book]
    lookup=[{t["action"]:k for k,t in y.items()} for y in books]
    assert all(len(z)==23 for z in lookup)
    rows=[];items=[];inputs=outputs=0;seen=[];kept=[]
    assert len(gens)==len(ids)==1220
    for i,x in enumerate(b["wave2"]):
        labels=[0]*4;targets=set()
        for j in range(4):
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
    assert len(seen)==len(set(seen))==1220
    return items,dict(mode="Four",observed=len(seen),indices=hx(seen),inputs=inputs,outputs=outputs,
            covered=len(items),accepted=sum(map(sum,rows)),grades=rows,targets=hx(kept),**stats(rows))


def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,book,sig=context(m,s,a)
    assert not c.dest(1010,m,s,a).exists()
    folder=c.folder(1010,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    ids,details=encode(q.r.CachedSize(engine.tok),b,book)
    print("second",m,s,a,len(ids),sum(map(len,ids)),flush=True)
    put(folder/"generations.json",l.generate(engine,ids,cap=CAP))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,hashes=assets(folder),
          seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,w,book,sig=context(m,s,a)
    folder=c.folder(1010,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,details=encode(tk,b,book)
    assert z["details"]==details
    gens=read(folder/"generations.json")
    items,stats0=select(tk,b,book,ids,gens,s)
    hh=l.grade(tk,gens[0::4],b["wave2"],views="L",cap=CAP)["strict"][:,0]
    assert np.array_equal(np.array(stats0["grades"])[:,0],hh)
    print(a,{k:stats0[k] for k in ("accepted","covered","by_view","diagonal","removed","failed_credit")},flush=True)
    result=dict(model=m,seed=s,arm=a,details=details,table=stats0,seconds=z["seconds"],peak=z["peak"])
    c.certify(folder,c.dest(1010,m,s,a),result,job)

def pre(m,s="94301"):
    b,w,book,sig=context(m,s,"B")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,details=encode(tk,b,book)
    if c.dest(1001,m,s,"I").exists():
        b,w,book,sig=context(m,s,"I")
        assert encode(tk,b,book)[1]==details
    y0=np.tile(np.array([[1.,0.,0.,1.]]),(305,1))
    assert stats(y0)["removed"]==305
    print(m,"passed",len(ids),max(map(len,ids)),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
