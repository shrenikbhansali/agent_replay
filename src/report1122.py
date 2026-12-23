"""Reconstruct matched resumption tests from original and modified moment histories."""
import numpy as np
import os,sys,sqlite3
from pathlib import Path
import resume1122 as f
from resume1122 import st,c,cut,hx,sha,read,q,SEED,geo,t,ARMS
import report1119 as old
from report1119 import p,b
HERE=Path(__file__).resolve()
FIELDS=old.earlier.FIELDS
def load(m,pins):
    z,data,w,sig,texts,units,source,reference,base=f.context(m,SEED,"Resume")
    rows,tests,probes,design=cut.prepare(q.r.CachedSize(c.get_tokenizer(m)),z,data,texts,units,source)
    u=st.check(1122,m,SEED,"Resume",pins)
    cert=read(c.dest(1122,m,SEED,"Resume")/"checked.json")
    out=c.folder(1122,m,SEED,"Resume",cert["gpu"])
    seal=read(out/"sealed.json");txn=out/("executed_"+cert["cpu"]+".json")
    assert seal["job"]==cert["gpu"] and seal["sig"]==sig and cert["sealed"]==sha(out/"sealed.json")
    assert seal["hashes"]==cut.assets(out) and seal["design"]==u["design"]==design
    assert cert["registration"]==c.pins([geo.receipt.HERE,geo.receipt.DOC])
    assert c.pins([txn])==u["executed"]==cert["executed"]
    pins.update(c.pins([txn,out/"sealed.json"]));pins.update(seal["hashes"]);pins.update(sig["files"])
    pins.update(cert["registration"])
    raw=read(out/"generations.json");train=read(out/"training.json")
    assert f.audit(train,raw,design,rows,base,reference)
    images=read(txn)
    assert len(images)==u["calls"] and set(images)=={v for tab in u["panels"].values() for v in tab["transactions"] if v}
    prev,info=old.load(m,pins)
    v={k+"Continue":prev[k+k] for k in "AO"}
    for code in ARMS:
        assert train[code]["before"]==base["final"][code[0]]
        assert u["pref"][code]=={k:t.measures(a,design) for k,a in train[code]["probes"].items()}
        tab=u["panels"][code]
        assert tab["outputs"]==hx(raw[code]) and len(tab["transactions"])==1600
        assert np.asarray(tab["grades"]["valid"]).ravel().tolist()==list(map(bool,tab["transactions"]))
        ok=[bool(x and images[x]["foreground"]) for x in tab["transactions"]]
        assert np.asarray(tab["grades"]["nonempty"]).ravel().tolist()==ok
        values=b.features(tab,"Dual")
        v[code]={k:values[k] for k in FIELDS}
    return v,dict(earlier=info,preferences=u["pref"],gpu=cert["gpu"],cpu=cert["cpu"],
                  cuts={key:train[key]["cut"] for key in ARMS})
def effects(x):
    def sub(a,b):
        return {k:v-b[k] for k,v in a.items()}
    # Gap always means One minus Agree. A positive change in copy gap implies a weaker reduction.
    x["Continue"]=sub(x["OContinue"],x["AContinue"])
    for k in ("Resume","Omit"):
        x[k]=sub(x["O"+k],x["A"+k])
        x[k+"_change"]=sub(x[k],x["Continue"])
        for h in "AO":x[h+k+"_change"]=sub(x[h+k],x[h+"Continue"])
        for h,v in x[k+"_change"].items():
            assert np.allclose(v,x["O"+k+"_change"][h]-x["A"+k+"_change"][h])
    return x
def main(tag,models):
    models=models.split(",");assert len(models)==len(set(models))
    pins=c.pins([HERE,f.HERE,f.DOC,old.HERE,old.earlier.HERE,Path(b.__file__),Path(p.__file__),Path(st.__file__)])
    task,_=geo.d.checked();units=[item["key"] for item in task["Dual"]]
    rows={};checks={}
    for m in models:
        x,checks[m]=load(m,pins);effects(x)
        for k,r in x.items():rows.setdefault(k,[]).append(r)
        print(m,[(k,round(x[k]["copy_X"].mean()*100,2),round(x[k]["pixel_all"].mean()*100,2)) for k in ("Continue","Resume","Omit")],flush=True)
    report={key:p.batch(units,np.ones(200,bool),p.combine(tabs),seed=11222026) for key,tabs in rows.items()}
    st.export(c.P/"1122"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,students=models,checks=checks,report=report))
def test():
    x={a:dict(y=np.array([v,v*v])) for a,v in zip(["AContinue","OContinue",*ARMS],[8,1,6,5,8,3],strict=True)}
    effects(x)
    assert np.allclose(x["Resume_change"]["y"],[6,52])
    assert np.allclose(x["Omit_change"]["y"],[2,8])
    print("passed")
if __name__=="__main__":{"main":main,"test":test}[sys.argv[1]](*sys.argv[2:])

