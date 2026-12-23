"""Repeated order contrasts. Resample geography jointly, keep order and model effects descriptive."""
import os,sys,sqlite3
from pathlib import Path
import numpy as np
import orders1127 as f
from orders1127 import c,st,q,geo,sha,hx,read,SEED,ROOT,NAMES,ORDERS
import report1125 as earlier
from report1125 import p,diff,average,examine
HERE=Path(__file__).resolve()
def fit(m,a,pins,fixed):
    v=f.context(m,SEED,a);sig=v[3]
    histories,tests,meta=f.prepare(q.r.CachedSize(c.get_tokenizer(m)),*v)
    u=st.check(1127,m,SEED,a,pins)
    proof=read(c.dest(1127,m,SEED,a)/"checked.json")
    out=c.folder(1127,m,SEED,a,proof["gpu"]);record=read(out/"sealed.json")
    assert proof["sealed"]==sha(out/"sealed.json") and record["hashes"]==f.g.assets(out)
    assert record["job"]==proof["gpu"] and record["initial"]==u["initial"]
    assert record["fits"]==u["fits"] and u["meta"]==meta
    assert proof["registration"]==c.pins([geo.receipt.HERE,geo.receipt.DOC])
    assert u["device"]==read(out/"environment.json")["device"]
    raw=read(out/"generations.json")
    assert f.audit(histories,tests,meta,record,sig,raw)
    txn=out/("executed_"+proof["cpu"]+".json");images=read(txn)
    assert u["executed"]==proof["executed"]==c.pins([txn])
    assert len(images)==u["calls"] and set(images)=={x for r in u["panels"].values() for x in r["transactions"] if x}
    pins.update(sig["files"]);pins.update(record["hashes"]);pins.update(proof["registration"])
    pins.update(c.pins([out/"sealed.json",txn]))
    for key,val in dict(literal=meta["literal"],tests=meta["inputs"],initial=u["initial"]).items():
        assert fixed.setdefault(key,val)==val
    base=st.check(1107,m,SEED,"P00",pins)
    assert base["initial"]==u["initial"]
    assert base["checks"]["base"]==meta["records"]["Agree"]["original"]
    assert base["fits"][1]["steps"]==meta["records"]["One"]["original"]
    coin=st.check(1095,m,SEED,"G_ms24",pins)
    assert coin["steps"]==meta["records"]["Coin"]["original"]
    rows={};silent={}
    for name in NAMES:
        tab=u["panels"][name]
        assert tab["outputs"]==record["fits"][name]["outputs"]
        rows[name]=examine(tab,images)
        silent[name]=np.array(tab["grades"]["other_pixel"]).reshape(200,2,4)[:,:,[1,2]].reshape(200,4)
        assert np.array_equal(silent[name].mean(1),rows[name]["other_pixel_X"])
    for name in NAMES[1:]:rows[name+"-Agree"]=diff(rows[name],rows["Agree"])
    rows["Fresh-Coin"]=diff(rows["Fresh"],rows["Coin"])
    scores={k:{j:round(float(arr.mean()*100),6) for j,arr in x.items()} for k,x in rows.items()}
    return rows,silent,dict(gpu=proof["gpu"],cpu=proof["cpu"],device=u["device"],scores=scores,
        step=sig["plan"]["step"],n=sig["plan"]["choices"]["Fresh"]["n"],seconds=u["seconds"])
def stability(arr):
    x=np.stack(arr)
    assert x.shape[1:]==(200,4) and np.isin(x,[0,1]).all()
    count=x.sum(0)
    return {"wrong_"+str(i):(count==i).mean(1) for i in range(len(x)+1)}
def main(tag,mm,order="K1,K2,K3,K4"):
    models=mm.split(",");arms=order.split(",")
    assert len(models)==len(set(models)) and arms==list(ORDERS[:len(arms)])
    pins=c.pins([HERE,f.HERE,f.DOC,f.LOCK,earlier.HERE,Path(st.__file__),Path(earlier.b.__file__),Path(p.__file__)])
    task,_=geo.d.checked();units=[v["key"] for v in task["Dual"]]
    checks={};combined={};grouped={}
    for m in models:
        fixed={};parts=[];errors=[];checks[m]={}
        for a in arms:
            rows,wrong,checks[m][a]=fit(m,a,pins,fixed)
            parts.append(rows);errors.append(wrong)
            for k,val in rows.items():grouped.setdefault(a,{}).setdefault(k,[]).append(val)
            print(m,a,checks[m][a]["step"],[round(x["other_pixel_X"].mean()*100,2) for name,x in rows.items() if name in NAMES],flush=True)
        pooled=average(parts)
        for name in NAMES:pooled[name].update(stability([v[name] for v in errors]))
        for k,val in pooled.items():combined.setdefault(k,[]).append(val)
    def report(v):return {k:p.batch(units,np.ones(200,bool),p.combine(u),seed=11272026) for k,u in v.items()}
    st.export(c.P/"1127"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],students=models,orders=arms,
        pins=pins,checks=checks,report=report(combined),schedules={k:report(v) for k,v in grouped.items()}))
def test():
    x=np.arange(800).reshape(200,4)%2
    a=stability([x,x,1-x,x])
    assert all(np.allclose(v,.5 if k in ("wrong_1","wrong_3") else 0.) for k,v in a.items())
    print("passed")
if __name__=="__main__":{"test":test,"main":main}[sys.argv[1]](*sys.argv[2:])
