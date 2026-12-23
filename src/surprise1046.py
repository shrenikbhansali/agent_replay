"""Predict how much harder a literal exchange makes its already approved target."""
import os,sys,time,sqlite3,itertools,json,math,re
from collections import Counter
from pathlib import Path
import numpy as np
import exchange1030 as lit
import loss1033 as measure
from exchange1030 import f,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,CAP,dump,parse
DOC=ROOT/"notes/1046_pre.md"
def context(m,s,a="NLL"):
    assert a=="NLL"
    b,w,book,d,sig=lit.context(m,s,"One_Block")
    files=[Path(__file__),DOC,Path(lit.__file__),lit.DOC,Path(measure.__file__)]
    return b,w,book,d,dict(model=m,seed=s,arm=a,files={**sig["files"],**c.pins(files)})

def spans(text,method,obj):
    start=len(text)-len(text.lstrip())
    assert text.startswith(method,start)
    intervals=[(start,start+len(method),"method")]
    now=text.index("{",start+len(method))+1
    decoder=json.JSONDecoder()
    def ws(pos):
        while pos<len(text) and text[pos].isspace():pos+=1
        return pos
    now=ws(now);seen={}
    while text[now]!="}":
        assert text[now]=='"'
        key,end=decoder.raw_decode(text,now);assert key and key not in seen
        intervals.append((now+1,end-1,"field"))
        now=ws(end)
        assert text[now]==":"
        now=ws(now+1)
        value,end=decoder.raw_decode(text,now)
        seen[key]=value
        now=ws(end)
        if text[now]==",":now=ws(now+1)
        else:assert text[now]=="}"
    assert dump(seen)==dump(obj) and not text[now+1:].strip()
    return intervals

def names(tk,emitted,examples):
    status=l.answer(tk,emitted,cap=CAP)
    method,obj=parse(status)
    assert method and obj is not None and status["stopped"] and not status["special"]
    text=status["text"]
    intervals=spans(text,method,obj)
    # Invalid partial UTF-8 may place a replacement character in a prefix.
    # Attribute only exact boundaries, leaving any unresolved span in other.
    cuts=[0]
    for i in range(1,len(emitted)):
        pref=c.decoded(tk,emitted[:i])
        cuts.append(len(pref) if text.startswith(pref) else None)
    assert cuts[-1]==len(text)
    tags=[];unknown=0
    for a,b in zip(cuts[:-1],cuts[1:],strict=True):
        if a is None or b is None:
            tags.append("other");unknown+=1;continue
        assert b>=a
        choices={z for start,end,z in intervals if a<end and b>start}
        assert len(choices)<=1
        tags.append(next(iter(choices),"other"))
    tags.append("other")
    assert len(tags)==len(emitted) and "method" in tags
    demo=[]
    for example in examples:
        item=example.rsplit("\nCall: ",1)[-1]
        name,args=parse(dict(text=item,stopped=True,special=False))
        assert name and args is not None
        demo.append(name)
    return tags,unknown,demo.count(method)

def design(tk,b,book,d,m,s):
    evidence=lit.logs(tk,b,book,d,m,s)("One")
    orders,live,admitted=evidence
    before,orig=lit.trainset(tk,evidence,s,"Replay")
    after,alt=lit.trainset(tk,evidence,s,"Block")
    for k in ("collect","targets","order","original","examples","emitted_tokens"):
        assert orig[k]==alt[k]
    order,pairs=lit.batches(orders,s)
    positions={i:j for j,i in enumerate(order)}
    grid,choices,ms=f.encode(tk,b,book,s)
    assert len(grid)==2932
    assert len(pairs)*2==alt["moved"]>0
    steps=[];details=[]
    for i,j in pairs:
        assert positions[i]//4==positions[j]//4
        step=[];records=[]
        for k in (i,j):
            t=orders[k];z=positions[k];idx=t["idx"]
            assert idx%4 in (0,3)
            first=before[z//4][z%4];last=after[z//4][z%4]
            assert first[1]==grid[idx] and last[1]==grid[idx^1]
            assert t["key"]==first[0]==last[0] and first[2]==last[2]==live[k]["emitted"]
            assert first[1]!=last[1]
            tags,unknown,rel=names(tk,first[2],live[k]["examples"])
            records.append(dict(key=t["key"],idx=idx,tags=tags,unknown=unknown,shown=rel))
            step.extend([first,last])
        assert Counter(step[0][1]+step[2][1])==Counter(step[1][1]+step[3][1])
        steps.append(step)
        details.append(dict(left=i,right=j,step=positions[i]//4,records=records))
    return steps,details,dict(observed=orig,exchange=alt,inputs=hx(steps),structure=hx(details),bills=l.summarize(steps))

def score(rows,items,raw):
    stats=[]
    for step,meta,arrays in zip(rows,items,raw,strict=True):
        assert len(step)==len(arrays)==4
        batch=[]
        for i,rec in enumerate(meta["records"]):
            old,other=step[2*i:2*i+2]
            assert old[0]==other[0]==rec["key"] and old[2]==other[2]
            target=old[2];tags=rec["tags"]
            def metrics(raw0):
                assert len(raw0)==len(tags)==len(target)
                nll,val,norm,top=np.asarray(raw0,float).T
                assert np.isfinite(raw0).all() and nll.min()>=0 and np.allclose(nll,norm-val,atol=5.e-5,rtol=1.e-5)
                assert np.all(top>=0) and np.all(top==top.astype(int))
                costs={k:math.fsum(float(x) for x,t in zip(nll,tags,strict=True) if t==k)/len(tags)
                              for k in ("method","field","other")}
                assert abs(sum(costs.values())-float(np.mean(nll)))<1.e-10
                return dict(**costs,nll=math.fsum(nll.tolist())/len(tags),
                          wrong=int(np.count_nonzero(top!=target)),inexact=int(np.any(top!=target)))
            bef,aft=[metrics(r0) for r0 in arrays[2*i:2*i+2]]
            batch.append(dict(key=rec["key"],idx=rec["idx"],before=bef,after=aft,n=len(target),
                      relevant=rec["shown"],unresolved=rec["unknown"]))
        delta={k:math.fsum(z["after"][k]-z["before"][k] for z in batch)
                              for k in ("nll","wrong","method","field","other","inexact")}
        assert abs(sum(delta[k] for k in ("method","field","other"))-delta["nll"])<1.e-9
        stats.append(dict(records=batch,left=meta["left"],right=meta["right"],step=meta["step"],delta=delta,
                  relevant=sum(t["relevant"] for t in batch)))
    return stats

def compute(engine,rows):return measure.compute(engine,rows)
def verify_source(m,s):
    b,w,book,d,sig=context(m,s)
    dest=c.dest(1046,m,s,"NLL")
    cert=read(dest/"checked.json");folder=c.folder(1046,m,s,"NLL",cert["gpu"])
    z=read(folder/"sealed.json")
    assert cert["summary"]==sha(dest/"summary.json") and cert["sealed"]==sha(folder/"sealed.json")
    assert z["job"]==cert["gpu"] and z["hashes"]==f.assets(folder) and z["sig"]==sig
    extra=[dest/"checked.json",dest/"summary.json",folder/"sealed.json",folder/"generations.json"]
    return b,w,book,d,folder,{**sig["files"],**c.pins(extra)}
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,book,d,sig=context(m,s,a)
    assert not c.dest(1046,m,s,a).exists()
    folder=c.folder(1046,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,items,details=design(q.r.CachedSize(engine.tok),b,book,d,m,s)
    raw,pad=compute(engine,rows)
    put(folder/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,padded=pad,hashes=f.assets(folder),
            seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    b,w,book,d,sig=context(m,s,a)
    folder=c.folder(1046,m,s,a,job);z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==f.assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,items,details=design(tk,b,book,d,m,s)
    assert details==z["details"]
    y=read(folder/"generations.json")
    scores=score(rows,items,y)
    result=dict(model=m,seed=s,arm=a,details=details,seconds=z["seconds"],padded=z["padded"],peak=z["peak"],pairs=scores)
    print(m,s,len(scores),"shift",np.mean([t["delta"]["nll"] for t in scores]),flush=True)
    c.certify(folder,c.dest(1046,m,s,a),result,job)
def pre(m,s="94301"):
    b,w,book,d,sig=context(m,s)
    rows,items,z=design(q.r.CachedSize(c.get_tokenizer(m)),b,book,d,m,s)
    for arm,key in [("One_Replay","observed"),("One_Block","exchange")]:
        dest=c.dest(1030,m,s,arm)
        if (dest/"checked.json").exists():
            cert=read(dest/"checked.json")
            assert cert["summary"]==sha(dest/"summary.json")
            parent=read(dest/"summary.json")["details"]
            assert all(parent[k]==v for k,v in z[key].items())
    fake=[[[[float(j%2),4.,float(4+j%2),tok] for tok in y] for j,(k,_,y,w0) in enumerate(step)] for step in rows]
    stats=score(rows,items,fake)
    assert all(np.isclose(t["delta"]["nll"],2.) and t["delta"]["wrong"]==0 for t in stats)
    print(m,"passed",len(items),sum(t["unresolved"] for row in stats for t in row["records"]),z["bills"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
