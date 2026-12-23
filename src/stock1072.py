"""Untrained greedy agents and amortized rule extraction on four documented local conventions."""
import sqlite3,os,sys,itertools,time,tempfile
from pathlib import Path
from collections import Counter
import numpy as np
import rehearse957 as old
from rehearse957 import br,c,l,ap,read,put,ROOT,hx,sha,parse,q
import map1004 as letters
import judge955 as judge
import prose1071 as d
import once1072 as once
from prose1071 import service as e
DOC=ROOT/"notes/1072_pre.md"
HERE=Path(__file__).resolve()
TASK="2434d2a4412e8429310c6991cd4d3663851ae8de211e55afe9675dc0ed17c8d4"
MODELS=("o37","gr8","olmo7","olmo13","phi14","ms24","o332")
PANELS=("practice","test","word")
CAP=128
def files(m):
    old.register(m)
    assert sha(d.OUT)==TASK
    return {**d.pins(),**c.pins([HERE,DOC,d.OUT,ROOT/"src/fixture1071.py",ROOT/"src/geoenv1065.py",
                Path(old.__file__),Path(q.r.__file__),ROOT/"src/wide956.py",ROOT/"src/inspect708.py",
                Path(judge.__file__),Path(letters.__file__),once.HERE,*br.files(m)])}
def context(m,s,a):
    assert m in MODELS and s=="107201" and a=="Cold"
    return d.checked(),dict(model=m,seed=s,arm=a,files=files(m))
def assets(f):
    return c.pins([f/t for t in ("options.json","environment.json","generations.json")])
def sequences(fixture,names=PANELS):
    return {p:d.sequence(fixture["groups"],p) for p in names}
def describe(raw,ids):
    return dict(prompts=hx(raw),inputs=hx(ids),n=len(raw),tokens=sum(map(len,ids)),longest=max(map(len,ids)))
def encode_direct(tk,seq):
    ids={};details={}
    for panel,items in seq.items():
        raw=[d.prompt(*t) for t in items];ids[panel]=l.inputs(tk,raw)
        assert len(raw)==len(set(raw))==len(set(map(tuple,ids[panel])))
        assert max(map(len,ids[panel]))+CAP<=4096
        details[panel]=describe(raw,ids[panel])
    return ids,details
def encode(tk,fixture):
    seq=sequences(fixture)
    ids,design=encode_direct(tk,seq)
    hide=[once.blind(t) for t in seq["test"]]
    assert hide==[once.blind(t) for t in seq["word"]]
    uniq={row:i for i,row in enumerate(dict.fromkeys(hide))}
    index=[uniq[row] for row in hide]
    assert len(uniq)==900 and len(set(index))==900
    ids["hide"]=l.inputs(tk,list(uniq))
    assert len(set(map(tuple,ids["hide"])))==len(uniq) and max(map(len,ids["hide"]))+CAP<=4096
    design["hide"]=dict(**describe(list(uniq),ids["hide"]),index=hx(index))
    texts,setup=once.questions()
    prompts,abc=letters.encode(tk,texts)
    design["classify"]=dict(**describe(texts,prompts),labels=hx(setup),abc=abc)
    assert all(fixture["panels"][name]["prompts"]==design[name]["prompts"] for name in PANELS)
    return seq,ids,design,index,(setup,prompts,abc)
def valid(tk,op,y):
    text=l.answer(tk,y,cap=CAP)
    action,a=parse(text)
    if op!=action or not e.valid(op,a):return None
    return a
def outputs(tk,seq,ids,raw):
    assert raw.keys()==ids.keys()
    got={};cost={}
    for name,items in seq.items():
        assert len(raw[name])==len(items)==len(ids[name])
        got[name]=[valid(tk,t[0]["op"],y) for t,y in zip(items,raw[name])]
        cost[name]=[len(v)+len(y) for v,y in zip(ids[name],raw[name])]
    return got,cost
def invoke(fixture,requests):
    distinct={}
    for op,cur,a in requests:
        if a is not None:distinct[e.key(op,cur,a)]=(op,cur,a)
    config,rs=e.dispatch(list(distinct.values()))
    assert config==fixture["config"] and list(distinct)==[r["key"] for r in rs]
    records={r["key"]:r for r in rs}
    for k,v in records.items():
        if k in fixture["records"]:assert fixture["records"][k]==v
    return records
def action(t,a):
    x,world,edit,cur,prev,word=t
    return x["op"],cur,a
def result(t,a,ref,services):
    x,world,edit,cur,prev,word=t
    op=x["op"];goal=d.unpack(x,world,cur,edit)
    old=d.unpack(x,world,prev);literal=d.copy(x,world,prev,edit)
    r=services[e.key(op,cur,a)] if a is not None else None
    truth=ref[d.intended(*t)];other=ref[d.stale(*t)]
    ok=r is not None
    same=ok and r["sha"]==truth["sha"]
    exact=ok and a==goal
    recall=ok and r["object"]==truth["object"]
    edit_ok=ok and r["display"]==truth["display"]
    empty=ok and not r["nonempty"]
    carried=ok and all(a[k]==v for k,v in old.items() if k!=e.FIELD[op])
    precise=ok and r["sha"]==other["sha"]
    assert exact==(recall and edit_ok) and (not exact or same)
    assert (cur==prev)==(truth["sha"]==other["sha"])
    assert op=="UTC" or same==exact
    assert op=="UTC" or precise==(literal==a)
    assert not ok or r["key"]==e.key(op,cur,a)
    out=dict(valid=ok,success=same,approved=exact and same,object=recall,edit=edit_ok,copy=carried,
             stale=precise and cur!=prev,old_edit=ok and r["display"]==old[e.FIELD[op]],
             copied_call=literal==a,empty=empty,wrong=ok and not same,
             nonempty_wrong=ok and not same and not empty,
             weak=ok and edit_ok and not empty,wrong_object=ok and not recall,
             equivalent=same and not exact)
    return {k:int(v) for k,v in out.items()}
def score(seq,calls,cost,fixture,services):
    grades={}
    transactions=[]
    for t,a in zip(seq,calls,strict=True):
        g=result(t,a,fixture["records"],services)
        for k,v in g.items():grades.setdefault(k,[]).append(v)
        transactions.append(e.key(*action(t,a)))
    assert len(cost)==len(transactions)
    return dict(grades=grades,transactions=transactions,budget=cost)
def collect(tk,fixture,info,raw,scores):
    seq,ids,design,index,task=info
    solved=once.solve(*task,scores)
    got,cost=outputs(tk,seq,ids,raw)
    assert len(raw["hide"])==len(ids["hide"])
    unseen=[];omit=[]
    for i,t in zip(index,seq["test"],strict=True):
        unseen.append(valid(tk,t[0]["op"],raw["hide"][i]))
        omit.append(len(ids["hide"][i])+len(raw["hide"][i]))
    calls={"practice":{"Direct":got["practice"]}}
    budgets={"practice":{"Direct":cost["practice"]}}
    for panel in ("test","word"):
        out=calls[panel]={};bill=budgets[panel]={}
        for j,(t,a,h) in enumerate(zip(seq[panel],got[panel],unseen,strict=True)):
            for k,b in once.alternatives(t,a,h,solved).items():
                out.setdefault(k,[]).append(b)
                tokens=0
                if k in ("Direct","KnownDirect","Retry"):tokens+=cost[panel][j]
                if k in ("Hide","OnceHide","KnownHide") or (k=="Retry" and a is None):tokens+=omit[j]
                if k in ("Once","Cycled","OnceHide"):
                    query=once.evaluable(t,solved)["tokens"]
                    reading=(sum(query)+len(query)) if k=="Cycled" else query[0]+1
                    # Each documentation pair is used on exactly 200 requests in its panel.
                    tokens+=reading/200
                bill.setdefault(k,[]).append(tokens)
    records=invoke(fixture,[action(t,a) for n,panel in calls.items() for col in panel.values()
                            for t,a in zip(seq[n],col,strict=True)])
    panels={}
    for n,panel in calls.items():
        panels[n]={k:score(seq[n],col,budgets[n][k],fixture,records) for k,col in panel.items()}
        panels[n]["Direct"]["outputs"]=hx(raw[n])
        if n=="practice":continue
        g=panels[n]
        assert all(g["Known"]["grades"]["approved"]) and sum(g["Copy"]["grades"]["success"])==1600
        assert g["KnownDirect"]["grades"]["approved"]==g["Direct"]["grades"]["edit"]
        assert g["KnownHide"]["grades"]["approved"]==g["Hide"]["grades"]["edit"]
        for a in ("Once","Cycled"):
            qs=[v["tokens"] for v in solved.values() if v["panel"]==n]
            total=sum(costs[0]+1 if a=="Once" else sum(costs)+len(costs) for costs in qs)
            assert abs(sum(g[a]["budget"])-total)<1e-5
    return dict(panels=panels,choices=solved,read_once=once.audit(solved),design=design,hidden=hx(raw["hide"])),records
def receipt(folder,body,records):
    path=folder/("executed_"+os.environ["SLURM_JOB_ID"]+".json")
    assert {key for panel in body["panels"].values() for g in panel.values() for key in g["transactions"] if key}==set(records)
    put(path,records)
    assert read(path)==records
    return c.pins([path])
def register(folder,study,job,m,s,a,body,records):
    pin=receipt(folder,body,records)
    c.certify(folder,c.dest(study,m,s,a),dict(model=m,seed=s,arm=a,executed=pin,calls=len(records),**body),job,dict(executed=pin))
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    fixture,sig=context(m,s,a)
    assert not c.dest(1072,m,s,a).exists()
    folder=c.folder(1072,m,s,a,job);folder.mkdir(exist_ok=False)
    eng=br.init(m,s,folder,None)
    seq,ids,design,index,task=encode(q.r.CachedSize(eng.tok),fixture)
    _,prompts,abc=task
    start=time.monotonic()
    scores=judge.predict(eng,prompts,abc)
    put(folder/"options.json",scores);t1=time.monotonic()
    print(m,"options",len(scores),"elapsed",round(t1-t0,2),flush=True)
    raw={};timing={}
    for name,rows in ids.items():
        t=time.monotonic()
        raw[name]=l.generate(eng,rows,cap=CAP)
        timing[name]=time.monotonic()-t
        print(m,name,len(rows),round(timing[name],2),sum(map(len,raw[name])),flush=True)
    put(folder/"generations.json",raw)
    assert sig["files"]==files(m)
    put(folder/"sealed.json",dict(job=job,sig=sig,design=design,hashes=assets(folder),timing=timing,
           seconds=time.monotonic()-t0,record=t1-start,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    fixture,sig=context(m,s,a);folder=c.folder(1072,m,s,a,job)
    seal=read(folder/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==job and seal["hashes"]==assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    info=encode(tk,fixture)
    assert info[2]==seal["design"]
    body,records=collect(tk,fixture,info,read(folder/"generations.json"),read(folder/"options.json"))
    for n,panel in body["panels"].items():
        print(n,{k:round(100*np.mean(r["grades"]["success"]),2) for k,r in panel.items()},flush=True)
    body.update({k:seal[k] for k in ("seconds","peak","timing","record")})
    register(folder,1072,job,m,s,a,body,records)
def pre(m):
    fixture,sig=context(m,"107201","Cold")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    info=encode(tk,fixture)
    seq,ids,design,index,(setup,prompts,abc)=info
    print(m,{k:(v["n"],v["longest"]) for k,v in design.items()},flush=True)
    counts={}
    for row in seq["test"]:
        key=hx(once.description(row[0]["op"],row[3],row[4],row[5]))
        counts[key]=counts.get(key,0)+1
    assert set(counts.values())=={200}
    gold={}
    for op,v,(c1,r) in itertools.product(d.OPERATIONS,[0,1],d.PROFILES):
        gold[hx(once.description(op,c1,r,v))]=once.choice(op,c1,r)
    scores=np.zeros((len(setup),len(abc)))
    for j,row in enumerate(setup):scores[j,row["columns"].index(gold[row["key"]])]=10
    raw={}
    for panel,items in seq.items():
        target=[d.truth(*t) for t in items]
        raw[panel]=[y+[tk.eos_token_id] for y in tk(target,add_special_tokens=False).input_ids]
        assert max(map(len,raw[panel]))<=CAP
    idx={i:j for j,i in enumerate(index)}
    raw["hide"]=[raw["test"][idx[k]] for k in range(len(idx))]
    body,records=collect(tk,fixture,info,raw,scores.tolist())
    assert all(all(u["Direct"]["grades"]["approved"]) for u in body["panels"].values())
    assert all(all(body["panels"][name][mode]["grades"]["approved"]) for name in ("test","word") for mode in ("Once","Cycled"))
    assert set(records)<=set(fixture["records"])
    with tempfile.TemporaryDirectory(dir=ROOT/"runs") as tmp:
        pin=receipt(Path(tmp),body,records)
        assert len(pin)==1
    print("passed",m,len(records),flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
