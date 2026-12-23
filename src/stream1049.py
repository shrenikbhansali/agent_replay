"""One actual trial at a time, five updates on the model's own latest successes."""
import os,sys,time,sqlite3
from collections import Counter
from pathlib import Path
import numpy as np
import exchange1030 as lit
from exchange1030 import f,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,CAP,dump,parse,registry
DOC=ROOT/"notes/1049_pre.md"
STREAMS=("One","Break","Lag")
RULES=("Replay","Block","Slot","Drop","Lookup","Frozen")
def split(a):
    stream,rule=a.split("_");assert stream in STREAMS and rule in RULES
    return stream,rule
def context(m,s,a):
    split(a)
    b,folder,w,book,src=f.context(m,s,"Grid")
    assert w==folder/"parent.safetensors"
    files=[Path(__file__),DOC,Path(lit.__file__),lit.DOC,Path(registry.__file__),registry.DOC]
    return b,w,book,dict(model=m,seed=s,arm=a,files={**src["files"],**c.pins(files)})
def partition(b):
    phase={}
    for service in sorted(p.data.SERVICES):
        ds={x["dialogue"] for x in b["wave1"] if x["service"]==service}
        assert len(ds)==32 and not ds&phase.keys()
        seq=sorted(ds,key=lambda k:hx(["1049wave",k]))
        for j,k in enumerate(seq):phase[k]=j%4
    waves=[[x for x in b["wave1"] if phase[x["dialogue"]]==t] for t in range(4)]+[b["wave2"]]
    assert [len(set(x["dialogue"] for x in seq)) for seq in waves]==[80]*4+[130]
    total=[x for seq in waves for x in seq]
    assert len(total)==len(set(x["key"] for x in total))==1038
    used=set(x["dialogue"] for x in total)
    assert len(used)==450 and not used&set(x["dialogue"] for k in ("teach","dev_eval") for x in b[k])
    return waves
def layout(b,xs,s,stream,t):
    rows=[]
    for x in xs:
        if stream=="Break":
            j=registry.pick(x,s,"Aligned")^int(t==4)
        else:j=registry.pick(x,s,stream)
        docs=tuple(y["key"] for y in p.retrieval(b,x,4))
        assert len(set(docs))==2
        rows.append(dict(key=x["key"],dialogue=x["dialogue"],menu=j//2,lang=j%2,docs=docs))
    return rows
def offer(tk,b,xs,book,positions):
    menus=[b["menus"][4],p.declarations(b,4,book)]
    ps=[]
    for x,z in zip(xs,positions,strict=True):
        assert x["key"]==z["key"]
        docs=p.retrieval(b,x,4);assert tuple(u["key"] for u in docs)==z["docs"]
        ps.append("\n\n".join([p.HEAD,menus[z["menu"]],v.block(docs,book if z["lang"] else None),
                             "Dialogue:\n"+p.history(x)]))
    seq=l.inputs(tk,ps)
    assert max(map(len,seq))+CAP<=4096
    return seq
def setup(tk,b,book,s,a):
    stream,rule=split(a)
    waves=partition(b)
    pos=[layout(b,xs,s,stream,t) for t,xs in enumerate(waves)]
    ids=[offer(tk,b,xs,book,z) for xs,z in zip(waves,pos,strict=True)]
    ev,info=lit.panel(tk,b)
    meta=dict(stream=stream,rule=rule,inputs=hx(ids),layout=hx(pos),eval_hash={k:hx(y) for k,y in ev.items()},
              version=hx(info),questions=hx([[x["key"] for x in xs] for xs in waves]),book=hx(book))
    return waves,pos,ids,ev,info,meta

def outcome(tk,b,book,xs,pos,ids,gens,s):
    assert len(xs)==len(gens)
    orders,logs,labels=lit.admit(tk,dict(b,wave1=xs),book,pos,ids,gens)
    assert len(orders)==len(logs)==sum(labels)>0
    metrics=[]
    lookup=[v.crosswalk(b["books"][str(i)]) for i in (0,1)]
    for x,z,y,ok in zip(xs,pos,gens,labels,strict=True):
        status=l.answer(tk,y,cap=CAP)
        method,args=parse(status)
        expected=v.shift(x,b["books"][str(z["menu"])])
        other=v.shift(x,b["books"][str(1-z["menu"])])
        assert expected["action"]!=other["action"]
        valid=bool(method and args is not None)
        correct=method==expected["action"]
        stale=method==other["action"]
        exact=correct and valid and dump(args)==dump(expected["args"])
        translated=stale and valid and dump(args)==dump(other["args"])
        assert int(exact)==ok
        assert all(type(t)==int and 0<=t<len(tk) for t in y)
        metrics.append([int(j) for j in (valid,correct,stale,exact or translated)])
    census=registry.census(pos,labels,s)
    assert census["total"]==len(orders)
    info=dict(approved=labels,parsed=[u[0] for u in metrics],method=[u[1] for u in metrics],
             other_method=[u[2] for u in metrics],repaired=[u[3] for u in metrics],
             offers=hx(ids),proposals=hx(gens),tokens_in=sum(map(len,ids)),tokens_out=sum(map(len,gens)))
    return (orders,logs,census),info

def lookup(tk,evidence,cache,s,original,orig):
    orders,logs,census=evidence
    for row,data in zip(orders,logs,strict=True):
        for name,text in zip(row["docs"],data["examples"],strict=True):
            assert cache.setdefault((name,row["lang"]),text)==text
    texts=[];moved=0;slots=0;before=0
    for row,data in zip(orders,logs,strict=True):
        examples=[]
        for name,section in zip(row["docs"],data["examples"],strict=True):
            new=cache.get((name,1-row["menu"]),section)
            assert row["menu"]==row["lang"] or new==section
            examples.append(new)
            slots+=int(new!=section);before+=int(row["menu"]!=row["lang"])
        moved+=int(tuple(examples)!=data["examples"])
        texts.append(lit.render(data,examples))
    ids=l.inputs(tk,texts)
    order,_=lit.batches(orders,s)
    rows=[]
    for j,step in enumerate(original):
        rows.append([(key,ids[order[4*j+i]],y,w) for i,(key,_,y,w) in enumerate(step)])
    assert max(len(pi)+len(y) for step in rows for _,pi,y,_ in step)<=4096
    assert sum(t!=q0 for orig0,now in zip(original,rows,strict=True) for t,q0 in zip(orig0,now,strict=True))==moved
    return rows,dict(orig,step_hash=hx(rows),trade=hx(sorted(cache.items())),moved=moved,slots=slots,mismatched=before+slots)
def rehearse(tk,evidence,s,rule,bank):
    orders,logs,census=evidence
    original,orig=lit.trainset(tk,evidence,s,"Replay")
    crossed,block=lit.trainset(tk,evidence,s,"Block")
    for k in ("targets","examples","order","original","emitted_tokens"):
        assert orig[k]==block[k]
    assert l.summarize(original)==l.summarize(crossed)
    assert block["moved"]==census["Block"]["items"] and block["slots"]==2*block["moved"]
    for old,new in zip(original,crossed,strict=True):
        assert [t[::2] for t in old]==[t[::2] for t in new]
        assert Counter(x for row in old for x in row[1])==Counter(x for row in new for x in row[1])
    if rule=="Lookup":rows,details=lookup(tk,evidence,bank,s,original,orig)
    elif rule=="Block":rows,details=crossed,block
    elif rule in ("Replay","Frozen"):rows,details=original,orig
    else:rows,details=lit.trainset(tk,evidence,s,rule)
    assert details["targets"]==orig["targets"] and details["order"]==orig["order"]
    if rule=="Frozen":rows=[]
    if rows:assert l.summarize(rows)["n"]==census["total"]
    return rows,dict(**details,replay=orig["step_hash"],block=block["step_hash"],
                     cost=l.summarize(rows) if rows else None)

def assets(folder):
    paths=[folder/"environment.json",folder/"generations.json"]+[folder/f"round{t+1}.safetensors" for t in range(5)]
    return c.pins(paths)
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    b,w,book,sig=context(m,s,a)
    assert not c.dest(1049,m,s,a).exists()
    folder=c.folder(1049,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w);tk=q.r.CachedSize(engine.tok)
    waves,pos,ids,ev,info,meta=setup(tk,b,book,s,a)
    trace=[];records=[];bank={};probes=[];stream,rule=split(a)
    for t,(xs,asks,seqs) in enumerate(zip(waves,pos,ids,strict=True)):
        gen=l.generate(engine,seqs,cap=CAP)
        evd,results=outcome(tk,b,book,xs,asks,seqs,gen,s)
        steps,details=rehearse(tk,evd,s,rule,bank)
        bill=l.train(engine,steps) if steps else None
        ap.core.save(engine,folder/f"round{t+1}.safetensors")
        records.append(gen)
        before=time.monotonic()
        probes.append(l.generate(engine,ev["X"],cap=CAP))
        trace.append(dict(details=details,results=results,bill=bill,seconds=time.monotonic()-t0,
                          probe_s=time.monotonic()-before))
        print(m,a,t+1,len(xs),len(evd[0]),details["moved"],round(time.monotonic()-t0,2),flush=True)
    final={"X":probes[-1]}
    for k in "CFED":
        final[k]=l.generate(engine,ev[k],cap=CAP)
        print(k,round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",dict(records=records,probes=probes[:-1],final=final))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,meta=meta,trace=trace,hashes=assets(folder),
             seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def probe_grade(tk,b,info,gens):
    lut={k:v.crosswalk(b["books"][k]) for k in ("2","3")}
    return [int(v.assess(l.answer(tk,y,cap=CAP),x,b["books"][row["version"]],lut[row["version"]])[0])
                      for x,row,y in zip(b["dev_eval"],info,gens,strict=True)]
def verify(job,m,s,a):
    b,w,book,sig=context(m,s,a)
    folder=c.folder(1049,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["hashes"]==assets(folder) and z["sig"]==sig
    tk=q.r.CachedSize(c.get_tokenizer(m))
    waves,pos,ids,ev,info,meta=setup(tk,b,book,s,a)
    assert meta==z["meta"]
    raw=read(folder/"generations.json");trace=[];bank={};stream,rule=split(a)
    for t,(xs,asks,seqs,gen,r0) in enumerate(zip(waves,pos,ids,raw["records"],z["trace"],strict=True)):
        evd,results=outcome(tk,b,book,xs,asks,seqs,gen,s)
        steps,details=rehearse(tk,evd,s,rule,bank)
        assert details==r0["details"] and results==r0["results"]
        bill=r0["bill"]
        if rule=="Frozen":assert bill is None and not steps
        else:l.checkbill(bill,steps)
        trace.append(dict(details=details,results=results,seconds=r0["seconds"],probe_s=r0["probe_s"],
                          padded=bill["padded"] if bill else 0))
    grades=lit.grade(tk,raw["final"],b,info)
    allx=[probe_grade(tk,b,info,gens) for gens in raw["probes"]+[raw["final"]["X"]]]
    assert len(allx)==5 and allx[-1]==grades["X"]
    inputs=sum(sum(map(len,seq)) for seq in ev.values())+4*sum(map(len,ev["X"]))
    outputs=sum(sum(map(len,y)) for y in list(raw["final"].values())+raw["probes"])
    result=dict(model=m,seed=s,arm=a,meta=meta,trace=trace,grades=grades,trajectory=allx,inputs=inputs,outputs=outputs,
                seconds=z["seconds"],peak=z["peak"])
    print(m,a,[sum(t["results"]["approved"]) for t in trace],np.mean(allx,axis=1),flush=True)
    c.certify(folder,c.dest(1049,m,s,a),result,job)

def pre(m,s="94301",allrules="1"):
    b,w,book,sig=context(m,s,"One_Block")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    from_grid=f.encode(tk,b,book,s)[0]
    reference={x["key"]:from_grid[4*i:4*i+4] for i,x in enumerate(b["wave1"])}
    for stream in STREAMS if int(allrules) else ("One",):
        bank={}
        waves,pos,ids,ev,info,meta=setup(tk,b,book,s,stream+"_Replay")
        count=[]
        for t,(xs,asks,seqs) in enumerate(zip(waves,pos,ids,strict=True)):
            if t<4:assert all(reference[u["key"]][2*u["menu"]+u["lang"]]==z for u,z in zip(asks,seqs,strict=True))
            # Fabricated success tokens are only for unit tests. Never persist them.
            labels=[v.shift(x,b["books"][str(z["menu"])])["call"] for x,z in zip(xs,asks,strict=True)]
            fake=[y+[tk.eos_token_id] for y in tk(labels,add_special_tokens=False).input_ids]
            assert max(map(len,fake))<=CAP
            evd,rs=outcome(tk,b,book,xs,asks,seqs,fake,s)
            assert all(rs["approved"]) and not any(rs["other_method"])
            record={}
            for rule in RULES:
                rows,k=rehearse(tk,evd,s,rule,bank)
                assert k["replay"] and k["block"] and k["targets"]
                record[rule]=k["moved"]
            count.append((len(xs),record["Block"],record["Slot"],record["Lookup"]))
        print(m,stream,count,flush=True)
    print(m,s,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
