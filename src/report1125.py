"""Conditional contrasts at matched restart boundaries around one changed approval."""
from pathlib import Path
import sys,os,sqlite3
import numpy as np
import timing1125 as f
import report1122 as resume
from timing1125 import read,sha,hx,c,st,SEED,q,cut,geo,ROOT
from report1122 import p,b,FIELDS
HERE=Path(__file__).resolve()
def examine(tab,images):
    seq=tab["transactions"]
    assert len(seq)==1600
    assert np.asarray(tab["grades"]["valid"]).ravel().tolist()==list(map(bool,seq))
    ok=[bool(x and images[x]["foreground"]) for x in seq]
    assert np.asarray(tab["grades"]["nonempty"]).ravel().tolist()==ok
    feat=b.features(tab,"Dual")
    return {k:feat[k] for k in FIELDS}
def dataset(m,a,pins,tk):
    source,sig,seal,fits=f.context(m,SEED,a)
    study,parent,arm,which=f.parse(a)
    rows,tests,meta=f.prepare(tk,source,sig,seal,fits)
    u=st.check(study,m,SEED,a,pins)
    proof=read(c.dest(study,m,SEED,a)/"checked.json")
    out=c.folder(study,m,SEED,a,proof["gpu"])
    record=read(out/"sealed.json")
    assert proof["sealed"]==sha(out/"sealed.json") and record["sig"]==sig
    assert record["job"]==proof["gpu"] and record["hashes"]==cut.assets(out)
    assert proof["registration"]==c.pins([geo.receipt.HERE,geo.receipt.DOC])
    assert record["meta"]==u["meta"]==meta and u["initial"]==record["initial"]==seal["initial"]
    assert record["prefix"]==u["prefix"] and u["prefix"]["moments"]["n"]==17
    txn=out/("executed_"+proof["cpu"]+".json");images=read(txn)
    assert u["executed"]==proof["executed"]==c.pins([txn])
    assert len(images)==u["calls"] and set(images)=={x for v in u["panels"].values() for x in v["transactions"] if x}
    pins.update(sig["files"]);pins.update(record["hashes"]);pins.update(proof["registration"])
    pins.update(c.pins([out/"sealed.json",txn]))
    train=read(out/"training.json");raw=read(out/"generations.json")
    assert f.validate(train,raw,rows,sig,fits)
    x={}
    for name,tr in train.items():
        tab=u["panels"][name]
        if name[1:]=="17":assert tr["before"]==u["prefix"]
        assert tab["outputs"]==tr["output"]
        x[name]=examine(tab,images)
    if study==1126:
        base=st.check(parent,m,SEED,arm,pins)
        ck=read(c.dest(parent,m,SEED,arm)/"checked.json")
        d=c.folder(parent,m,SEED,arm,ck["gpu"]);tx=d/("executed_"+ck["cpu"]+".json")
        assert ck["executed"]==base["executed"]==c.pins([tx])
        pins.update(c.pins([tx]));proofs=read(tx)
        responses=read(d/"generations.json")
        for w,i in zip("AO",which,strict=True):
            tab=base["fits"][i]["panel"]
            assert tab["outputs"]==hx(responses[i])==fits[w]["outputs"]
            x[w+"Continue"]=examine(tab,proofs)
    return x,dict(gpu=proof["gpu"],cpu=proof["cpu"],steps=meta["steps"],question=sig["change"],
        prefix=record["prefix"],initial=record["initial"],times=sig["times"],control=sig["ref"])
def diff(a,b):
    assert set(a)==set(b)
    return {k:v-b[k] for k,v in a.items()}
def comparisons(x):
    names=[k[1:] for k in x if k.startswith("A")]
    assert set(names) in ({"17","18","Continue"},{"17","18","19","21","28","Continue"})
    for name in names:x[name]=diff(x["O"+name],x["A"+name])
    for name in names:
        if name=="Continue":continue
        x[name+"-Continue"]=diff(x[name],x["Continue"])
        if name!="18":x["18-"+name]=diff(x["18"],x[name])
    return x
def average(parts):
    assert all(set(v)==set(parts[0]) for v in parts)
    return {arm:{k:np.mean([v[arm][k] for v in parts],axis=0) for k in arm0} for arm,arm0 in parts[0].items()}
def fit(m,study,pins):
    tk=q.r.CachedSize(c.get_tokenizer(m));record={}
    if study==1125:
        ref,record["original"]=resume.load(m,pins)
        cells={w+tag:ref[w+name] for name,tag in (("Continue","Continue"),("Resume","18")) for w in "AO"}
        base=st.check(1119,m,SEED,"Adam",pins)
        for arm in ("Near","Far"):
            more,info=dataset(m,arm,pins,tk)
            assert info["prefix"]==base["prefix"] and info["initial"]==base["initial"]
            assert all(info["steps"][k]==base["design"]["steps"][k]["steps"] for k in "AO")
            assert not set(more)&set(cells)
            cells.update(more);record[arm]=info
        return comparisons(cells),record
    assert study==1126
    parts=[]
    for arm in ("R1","R2","R3"):
        more,info=dataset(m,arm,pins,tk);comparisons(more)
        info["metrics"]={a:{k:float(v.mean()*100) for k,v in val.items()} for a,val in more.items()}
        record[arm]=info;parts.append(more)
    assert len(set(r["question"] for r in record.values()))==3
    return average(parts),record
def main(study,tag,mm):
    study=int(study);models=mm.split(",")
    assert study in (1125,1126) and len(models)==len(set(models))
    pins=c.pins([HERE,f.HERE,f.DOC[study],resume.HERE,resume.old.HERE,Path(b.__file__),Path(p.__file__),Path(st.__file__)])
    task,_=geo.d.checked();units=[v["key"] for v in task["Dual"]]
    checks={};values={}
    for m in models:
        x,checks[m]=fit(m,study,pins)
        for k,v in x.items():values.setdefault(k,[]).append(v)
        print(m,[(k,round(-100*v["copy_X"].mean(),2),round(100*v["pixel_all"].mean(),2)) for k,v in x.items()
             if k in ("Continue","17","18","19","21","28")],flush=True)
    report={k:p.batch(units,np.ones(200,bool),p.combine(v),seed=study*10000+2026) for k,v in values.items()}
    st.export(c.P/str(study)/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,students=models,
         checks=checks,report=report))
def test():
    x={k:dict(y=np.array([v,v*v])) for k,v in zip(["AContinue","OContinue","A17","O17","A18","O18"],[6,3,5,2,5,4],strict=True)}
    y=comparisons(x)
    assert np.allclose(y["18-17"]["y"],[2,12]) and np.allclose(y["18-Continue"]["y"],[2,18])
    assert np.allclose(average([x,y])["18"]["y"],[-1,-9])
    print("passed")
if __name__=="__main__":{"main":main,"test":test}[sys.argv[1]](*sys.argv[2:])
