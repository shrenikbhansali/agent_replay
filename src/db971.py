"""971 interface release protocol. No access to model outcomes."""
import os,sys,zipfile,re,json
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import reused970 as r
from reused970 import hx,ROOT,load,st,raw
DOC=ROOT/"notes/971_pre.md"
OUT=st.RESULTS/"971";CENSUS=r.OUT/"census.json"
CENSUS_SHA="0c69941d0628019e1ffe7633755e8286f5fc9dc288d979f5e99aca8ae5cc8310"
MANIFEST=OUT/"A.json"
VIEWS=("H0","H2","N0","NE","NC","R0","RE","RC")
ARM=("Stable","Vary","Cold")
CAP=256
SYS="You write SQLite queries for a data analyst. Do not execute them."
HEAD=("Return one SQLite SELECT query only. No explanation, Markdown, or comments. "
      "Use the exact table names and column codes in the current catalog. The words after = explain the codes. "
      "Preserve the requested order of returned columns. Use single quotes for text values.")

def corpus():
    assert st.sha(CENSUS)==CENSUS_SHA
    c=load(CENSUS)
    assert r.pins()==c["sources"]
    return c

def panel(c):
    ids=sorted((d for d,y in c["report"].items() if y.get("shapes",0)>=24),key=lambda d:hx(["970_db",d]))
    assert len(ids)==51
    queries=set();data={};skipped=[]
    for db in ids:
        d=c["accepted"][db]
        candidates=[];shapes=set();local=set()
        for x in d["rows"]:
            q=r.normalize(x["question"])
            if x["shape"] in shapes or q in queries or q in local:continue
            candidates.append(x);shapes.add(x["shape"]);local.add(q)
            if len(candidates)==24:break
        if len(candidates)<24:
            skipped.append(db);continue
        assert len(local)==len(shapes)==24
        queries.update(local)
        data[db]={**{k:v for k,v in d.items() if k!="rows"},**{label:candidates[i:i+8] for label,i in
                    (("teach",0),("practice",8),("evaluation",16))}}
        if len(data)==24:break
    assert len(data)==24 and len(queries)==576
    return data,skipped

def stats(data):
    report={}
    for split in ("teach","practice","evaluation"):
        xs=[x for d in data.values() for x in d[split]]
        assert len(xs)==192
        report[split]=dict(n=len(xs),affected=sum(x["affected"] for x in xs),
            diagnostic=sum(x["changed_and_rejected"] for x in xs),joins=sum(x["joins"]>1 for x in xs),
            empty=sum(x["empty"] for x in xs),ordered=sum(x["ordered"] for x in xs))
    return report

def public_map(a,b):
    """Recover the code mapping from two independently unordered sets of public entries."""
    def index(rows):
        keys={}
        for s in rows.splitlines():
            name,cols=s.split("(",1)
            for field in cols[:-1].split(", "):
                alias,gloss=field.split(" = ",1)
                assert (name,gloss) not in keys
                keys[name,gloss]=alias
        return keys
    h=index(a);n=index(b)
    assert set(h)==set(n)
    joint={}
    for k in sorted(h):
        assert joint.setdefault(h[k],n[k])==n[k]
    assert len(set(joint.values()))==len(joint)
    return joint

def mapping(d,ver):
    docs=[r.declarations(d["catalog"],d["maps"][v]) for v in ("H",ver)]
    got=public_map(*docs)
    historical=d["maps"]["H"]
    assert {k:got[v] for k,v in historical.items()}==d["maps"][ver]
    return got

def render(d,row,alias):
    return r.rewrite(d["maps"]["H"],alias,row["targets"]["H"])

def archive(d,row):
    return [x for x in d["teach"][:3] if x["key"]!=row["key"]][:2]

def retrieve(d,row):
    def bow(txt):return frozenset(re.findall("[a-z0-9]+",txt.lower()))
    q=bow(row["question"])
    def order(x):
        w=bow(x["question"])
        return -len(q&w)/len(q|w),x["key"]
    a=sorted(archive(d,row),key=order)
    assert len(a)==2 and all(x["key"]!=row["key"] for x in a)
    return a

def prompt(d,row,labels,eg=None):
    parts=[HEAD,"Current catalog:\n"+r.declarations(d["catalog"],labels)]
    if eg is not None:
        demos=["Question: "+x["question"]+"\nSQL: "+render(d,x,eg) for x in retrieve(d,row)]
        parts.append("Examples:\n"+"\n\n".join(demos))
    parts.append("Question: "+row["question"])
    return [dict(role="system",content=SYS),dict(role="user",content="\n\n".join(parts))]

def design(data):
    inputs=[];keys=[]
    for db,d in sorted(data.items()):
        for row in d["evaluation"]:
            keys.append(row["key"])
            for v in VIEWS:
                cur=d["maps"][v[0]]
                examples={"0":None,"2":cur,"E":d["maps"]["H"],"C":cur}[v[1]]
                inputs.append(prompt(d,row,cur,examples))
    assert len(keys)==len(set(keys))==192 and len(inputs)==192*len(VIEWS)
    return inputs,keys

def schedule(data,seed):
    dbs=sorted(data,key=lambda db:hx(["971release",int(seed),db]))
    stages=[]
    for j in range(6):
        new=sorted((x for db in dbs[j*4:j*4+4] for x in data[db]["teach"]),
                   key=lambda x:hx(["971order",int(seed),j,x["key"]]))
        assert len(new)==32
        prior=[x for db in dbs[:j*4] for x in data[db]["teach"][:2]]
        replay=[]
        while j and len(replay)<32:
            n=len(replay)
            replay+=sorted(prior,key=lambda x:hx(["971archive",int(seed),j,n,x["key"]]))
        m=2 if j else 4
        batches=[new[i:i+m]+replay[i:i+m] for i in range(0,32,m)]
        assert all(len(step)==4 for step in batches)
        stages.append(batches)
    return stages

def labels(d,seed,j,i,idx,x,arm):
    assert arm in ("Stable","Vary")
    prior=d["maps"]["H"]
    if arm=="Stable":return prior
    codes=sorted(prior.values(),key=lambda a:hx(["971random",seed,j,i,idx,x["key"],a]))
    return dict(zip(sorted(prior),codes,strict=True))

def training(data,seed,j,stage,arm):
    steps=[]
    for i,chunk in enumerate(stage):
        rows=[]
        for idx,x in enumerate(chunk):
            d=data[x["db"]]
            alias=labels(d,seed,j,i,idx,x,arm)
            y=render(d,x,alias)
            assert r.rewrite(alias,d["maps"]["H"],y)==x["targets"]["H"]
            for view in ("0","2"):
                key=f"{j}_{i}_{idx}_{x['key']}_{view}"
                rows.append((key,prompt(d,x,alias,None if view=="0" else alias),y,.5))
        steps.append(rows)
    return steps

def parts(data):
    return {db:{k:[x["id"] for x in d[k]] for k in ["teach","practice","evaluation"]} for db,d in data.items()}

def assemble():
    r.checkguard()
    corpus0=corpus()
    d,skipped=panel(corpus0)
    print("selection",stats(d),"skipped",skipped,flush=True)
    # Verify all selected public crosswalks, reference programs, execution boundaries and the planned old exposures.
    assert st.sha(raw.SRC)==corpus0["zipsha"]
    with zipfile.ZipFile(raw.SRC) as archive0:
        for db,rec in sorted(d.items()):
            for v in r.REV:mapping(rec,v)
            with r.worlds(archive0,db,rec["meta"],rec["catalog"],rec["maps"]) as stores:
                for split in ("teach","practice","evaluation"):
                    for x in rec[split]:
                        assert x["db"]==db
                        status,result=r.result(stores["source"],x["source"])
                        assert status=="ok"
                        for v in r.REV:
                            target=render(rec,x,rec["maps"][v])
                            assert target==x["targets"][v] and r.evaluate(stores[v],target,result,x["ordered"])["exact"]
                            if v!="H":assert r.evaluate(stores[v],x["targets"]["H"],result,x["ordered"])==x["naive"][v]
    ids=parts(d)
    assert set(ids).isdisjoint(skipped)
    assert len({key for m in ids.values() for ls in m.values() for key in ls})==576
    prompts,keys=design(d)
    for seed in ("97101","97102","97103"):
        for j,stage in enumerate(schedule(d,seed)):
            prev=training(d,seed,j,stage,"Stable");other=training(d,seed,j,stage,"Vary")
            assert [[(k,w) for k,pr,t,w in s] for s in prev]==[[(k,w) for k,pr,t,w in s] for s in other]
    st.export(MANIFEST,dict(job=os.environ["SLURM_JOB_ID"],pins={**corpus0["sources"],
            **{str(f.relative_to(ROOT)):st.sha(f) for f in (Path(__file__),DOC,CENSUS)}},stats=stats(d),content=hx(d),
            evaluation=hx([prompts,keys]),ids=ids,skipped=skipped))

def checked():
    m=load(MANIFEST)
    for k,h in m["pins"].items():assert st.sha(ROOT/k)==h
    data,_=panel(corpus())
    assert hx(data)==m["content"] and m["ids"]==parts(data)
    return data
if __name__=="__main__":assemble()
