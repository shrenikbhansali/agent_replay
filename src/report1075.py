"""Amortized rule extraction with no access to model execution correctness at prediction time."""
import os,sys,itertools,sqlite3
from pathlib import Path
import numpy as np
import meaning1075 as w
import report1072 as b
from report1072 import c,st,hx,sha,d,e,once,read
HERE=Path(__file__).resolve()
def rulebook(m,pins):
    arm="Read";s="107501"
    r=st.check(1075,m,s,arm,pins);proof=read(c.dest(1075,m,s,arm)/"checked.json")
    folder=c.folder(1075,m,s,arm,proof["gpu"])
    prompts,labels,direct,sig=w.context(m,s,arm)
    z=read(folder/"sealed.json")
    assert z["job"]==proof["gpu"] and sha(folder/"sealed.json")==proof["sealed"]
    assert z["sig"]==sig and z["hashes"]==w.assets(folder)
    pins.update({**z["hashes"],**c.pins([folder/"sealed.json"])})
    assert (r["model"],r["arm"],r["seed"])==(m,arm,s)
    for a,res in r["result"].items():
        for name,table in res.items():
            for op,row in table.items():
                assert row["answers"]==[once.choice(op,c1,r1) for c1,r1 in d.PROFILES]
                assert row["correct"]==sum(a1==a2 for a1,a2 in zip(row["choices"],row["answers"]))
    return r
def convert(seq,panel,hidden,rulebook,name):
    calls={};budget={}
    for j,t in enumerate(seq):
        x,world,edit,cur,prev,v=t;op=x["op"]
        assert v==int(name=="word")
        before=d.unpack(x,world,prev);display=once.request(op,x["users"][edit]);assert display==x["edits"][edit]
        k=panel["Hide"]["transactions"][j]
        assert int(bool(k))==panel["Hide"]["grades"]["valid"][j]
        if k:
            obs=hidden[k];assert obs["operation"]==op and obs["client"]==cur
        for method,policy in rulebook.items():
            row=policy[name][op];i=d.PROFILES.index((cur,prev));rule=row["choices"][i]
            reading=(row["tokens"]+row["passes"])/800
            chosen=once.transform(op,before,rule,display)
            assert (chosen==d.unpack(x,world,cur,edit))==(row["answers"][i]==rule)
            calls.setdefault(method,[]).append(chosen)
            budget.setdefault(method,[]).append(reading)
            via=once.transform(op,before,rule,hidden[k]["display"]) if k else None
            calls.setdefault(method+"Hide",[]).append(via)
            budget.setdefault(method+"Hide",[]).append(reading+panel["Hide"]["budget"][j])
    return calls,budget
def main(tag,mm):
    models=mm.split(",");assert len(set(models))==len(models) and models
    src={**b.pins(),**c.pins([HERE,w.HERE,w.DOC])}
    fixture=d.checked();xs=fixture["groups"]["test"]
    seq=w.stock.sequences(fixture,("test","word"))
    fits=[];bins={};bills={};trace={};cache={};supplement={}
    shared=rulebook("o332",src)["result"]["Rotated"]
    for m in models:
        fits.append(m)
        table=b.load(1072,m,"107201","Cold",src)
        hidden=read(w.ROOT/next(iter(table["executed"])))
        for k,v in hidden.items():assert cache.setdefault(k,v)==v
        analysis=bills[m]=rulebook(m,src)
        choices=dict(**analysis["result"],Shared=shared)
        selected=trace[m]={}
        for name,items in seq.items():
            tab=table["panels"][name]
            calls,budget=convert(items,tab,hidden,choices,name)
            missing={}
            for key,proposals in calls.items():
                for t,answer in zip(items,proposals,strict=True):
                    if answer is None:continue
                    action=w.stock.action(t,answer)
                    j=e.key(*action)
                    if j not in cache and j not in fixture["records"]:missing[j]=action
                    elif j not in cache:cache[j]=fixture["records"][j]
            if missing:
                more=w.stock.invoke(fixture,list(missing.values()));assert set(more)==set(missing)
                cache.update(more);supplement.update(more)
            data={k:w.stock.score(items,proposals,budget[k],fixture,cache) for k,proposals in calls.items()}
            selected[name]={key:hx(col["transactions"]) for key,col in data.items()}
            for method,policies in choices.items():
                total=sum(t["correct"] for t in policies[name].values())
                assert sum(data[method]["grades"]["approved"])==total*200
                assert np.isclose(sum(data[method]["budget"]),sum(r["passes"]+r["tokens"] for r in policies[name].values()))
                assert data[method+"Hide"]["grades"]["valid"]==tab["Hide"]["grades"]["valid"]
            for k in ("Direct","Once","Cycled","Known","KnownHide","OnceHide"):data[k]=tab[k]
            pairs=[(k,"Once") for k in choices]+[(k,"Direct") for k in ("Neutral","Rotated","Shared","SharedHide","Joint")]
            features=b.rows(xs,data,pairs)
            for a,y in features.items():bins.setdefault(name,{}).setdefault(a,[]).append(y)
            print(m,name,len(missing),{k:np.mean(features[k]["success_all"]) for k in choices},flush=True)
    job=os.environ["SLURM_JOB_ID"];path=st.RESULTS/"1075"/("supplement_"+job+".json")
    c.put(path,supplement);src.update(c.pins([path]))
    report={n:b.bootstrap(xs,v) for n,v in bins.items()}
    st.export(path.parent/(tag+".json"),dict(job=job,pins=src,models=models,report=report,bills=bills,
                 shared=shared,extra=len(supplement),traces=trace))
if __name__=="__main__":main(*sys.argv[1:])
