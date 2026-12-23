"""Staged SQL learning and sealed text outputs. Query execution occurs only in verification."""
import os,sys,time,zipfile
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np
import db971 as d
import cxlearn938 as l
import bridge940 as br
from cxlearn938 import c,ROOT,ap,read,put,sha,hx
from db971 import r,raw,CAP

def register(m):
    if m in ("ms24","phi14"):
        import wide956
        wide956.register()

def context(m,s,a):
    register(m)
    assert m in l.MODELS and a in d.ARM and 97101<=int(s)<=97109
    if a=="Cold":assert s=="97101"
    data=d.checked()
    files=[*br.files(m),d.MANIFEST,Path(__file__),Path(d.__file__),d.DOC,Path(r.__file__)]
    return data,dict(model=m,seed=s,arm=a,files=c.pins(files))

def assets(path,a):
    files=[path/"generations.json",path/"environment.json"]
    if a!="Cold":files.append(path/"adapter.safetensors")
    return c.pins(files)

def inputs(tk,data):
    queries,keys=d.design(data)
    assert d.hx([queries,keys])==read(d.MANIFEST)["evaluation"]
    seqs=l.inputs(tk,queries)
    assert max(map(len,seqs))+CAP<=4096
    return seqs,keys

def pre(m):
    data,_=context(m,"97101","Stable")
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    seqs,keys=inputs(tk,data)
    expected=[d.render(db,row,db["maps"][v]) for db in data.values() for row in db["evaluation"] for v in r.REV]
    y=tk(expected,add_special_tokens=False).input_ids
    assert max(map(len,y))<CAP
    print(m,"eval",len(seqs),"tokens",sum(map(len,seqs)),"max",max(map(len,seqs)),max(map(len,y)),flush=True)
    for a in ("Stable","Vary"):
        maxlen=n=0
        for j,stage in enumerate(d.schedule(data,"97101")):
            token=l.tokenize(tk,d.training(data,"97101",j,stage,a))
            maxlen=max(maxlen,max(len(inp)+len(out) for batch in token for k,inp,out,w in batch))
            n+=len(token)
        assert n==88
        print(m,a,"steps",n,"max",maxlen,flush=True)
    print(m,"passed",flush=True)

def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    data,sig=context(m,s,a)
    assert not c.dest(971,m,s,a).exists()
    path=c.folder(971,m,s,a,job);path.mkdir(exist_ok=False)
    engine=br.init(m,s,path,None)
    hashes=[];bills=[]
    if a!="Cold":
        for j,stage in enumerate(d.schedule(data,s)):
            rows=l.tokenize(engine.tok,d.training(data,s,j,stage,a))
            hashes.append(hx(rows))
            bills.append(l.train(engine,rows))
            print(m,a,"stage",j,"steps",len(rows),"loss",round(np.mean(bills[-1]["loss"]),5),
                  "seconds",round(time.monotonic()-t0,2),flush=True)
        ap.core.save(engine,path/"adapter.safetensors")
    seqs,keys=inputs(engine.tok,data)
    responses=l.generate(engine,seqs,cap=CAP)
    put(path/"generations.json",responses)
    assert context(m,s,a)[1]==sig
    put(path/"sealed.json",dict(sig=sig,job=job,steps=hashes,bills=bills,eval_hash=hx(seqs),keys=keys,
         seconds=time.monotonic()-t0,hashes=assets(path,a),peak=torch.cuda.max_memory_allocated()),True)

def statement(tk,toks):
    p=l.answer(tk,toks,cap=CAP)
    return r.guard.stripped(p["text"]) if p["stopped"] and not p["special"] else ""

def evaluation(db,data,arch,gens):
    maps=data["maps"];cross={v:d.mapping(data,v) for v in ("N","R")}
    approved={}
    with r.worlds(arch,db,data["meta"],data["catalog"],maps) as worlds:
        for x in data["evaluation"]:
            ver,truth=r.result(worlds["source"],x["source"])
            assert ver=="ok" and len(truth)==x["nrows"]
            for v in r.REV:
                assert r.evaluate(worlds[v],x["targets"][v],truth,x["ordered"])["exact"]
                if v!="H":assert x["naive"][v]==r.evaluate(worlds[v],x["targets"]["H"],truth,x["ordered"])
            @lru_cache(None)
            def once(version,q):
                return r.evaluate(worlds[version],q,truth,x["ordered"])
            def measure(ver,q):
                y=once(ver,q);past=once("H",q)
                wrong=y["executed"]-y["exact"]
                return dict(y,wrong=wrong,invalid=1-y["executed"],historical=past["exact"],
                            stale=int(past["exact"] and not y["exact"]),
                            silent=int(past["exact"] and wrong),detected=int(past["exact"] and not y["executed"]),
                            text=int(r.normalize(q)==r.normalize(x["targets"][ver])))
            q=gens[x["key"]]
            out={view:measure(view[0],q[view]) for view in d.VIEWS}
            for v in ("N","R"):
                for mode in ("E","C"):
                    view=v+mode
                    use=view if out[view]["executed"] else v+"0"
                    out[view+"retry"]=dict(out[use],extra=int(use!=view))
                for mode in ("0","2"):
                    # Mapping arises solely from displayed table/description matches.
                    y=r.rewrite(cross[v],cross[v],q["H"+mode])
                    # Identity rewriter may normalize casing, never the returned meaning.
                    assert r.normalize(y)==r.normalize(q["H"+mode]) or '"' in q["H"+mode]
                    moved=r.rewrite({k:k for k in cross[v]},cross[v],q["H"+mode])
                    out[v+"compile"+mode]=measure(v,moved)
            for g in out.values():
                assert g["wrong"]+g["invalid"]+g["exact"]==1
                assert g["silent"]+g["detected"]==g["stale"]
            approved[x["key"]]=out
    return approved

def collect(data,gens):
    rows={}
    assert st_zip()==read(d.CENSUS)["zipsha"]
    with zipfile.ZipFile(raw.SRC) as archive:
        for db,rec in sorted(data.items()):
            rows.update(evaluation(db,rec,archive,gens))
    assert set(rows)==set(gens)
    totals={}
    for name in next(iter(rows.values())):
        sub=[res[name] for res in rows.values()]
        assert len(sub)==192
        totals[name]=dict(scores={k:sum(x[k] for x in sub) for k in sub[0] if k!="code"},
                          outcomes=dict(Counter(x["code"] for x in sub)))
    return rows,totals

def st_zip():return sha(raw.SRC)
def test():
    r.checkguard();data=d.checked()
    proposed={x["key"]:{v:x["targets"]["H" if v[1]=="E" else v[0]] for v in d.VIEWS}
                  for rec in data.values() for x in rec["evaluation"]}
    y,z=collect(data,proposed)
    for view,result in z.items():
        g=result["scores"]
        print(view,g["exact"],g["invalid"],g["silent"],flush=True)
        if view not in ("NE","RE","REretry"):assert g["exact"]==192
    assert z["RE"]["scores"]["silent"]==152
    assert z["NE"]["scores"]["detected"]==157
    print("all checks passed",flush=True)

def verify(job,m,s,a):
    r.checkguard()
    data,sig=context(m,s,a)
    path=c.folder(971,m,s,a,job);z=read(path/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(path,a)
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    train=[];lessons=[]
    if a!="Cold":
        assert len(z["steps"])==len(z["bills"])==6
        for j,stage in enumerate(d.schedule(data,s)):
            rows=l.tokenize(tk,d.training(data,s,j,stage,a))
            assert z["steps"][j]==hx(rows)
            l.checkbill(z["bills"][j],rows)
            train.append(l.summarize(rows))
            lessons.append(hx([[(k,w) for k,pr,t,w in step] for step in rows]))
    else:assert z["steps"]==z["bills"]==[]
    seqs,keys=inputs(tk,data)
    texts=read(path/"generations.json")
    assert hx(seqs)==z["eval_hash"] and keys==z["keys"] and len(texts)==len(seqs)
    gens={k:{v:statement(tk,texts[i*len(d.VIEWS)+j]) for j,v in enumerate(d.VIEWS)} for i,k in enumerate(keys)}
    grades,summary=collect(data,gens)
    for v,y in summary.items():
        print(m,s,a,v,{k:y["scores"][k] for k in ("exact","wrong","invalid","stale","silent")},flush=True)
    metadata=dict(model=m,seed=s,arm=a,grades=grades,summary=summary,keys=keys,lessons=lessons,training=train,
        inputs=sum(map(len,seqs)),outputs=sum(map(len,texts)),prompt_ids=z["eval_hash"],
        stopped=sum(l.stopped(tk,ids) for ids in texts),seconds=z["seconds"],peak=z["peak"])
    c.certify(path,c.dest(971,m,s,a),metadata,job)
if __name__=="__main__": {"pre":pre,"test":test,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
