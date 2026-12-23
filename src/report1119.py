"""Verify both optimizer transplants against original repeats, with cluster-level paired intervals."""
import os,sys,sqlite3
from pathlib import Path
import numpy as np
import adam1119 as f
from adam1119 import c,t,st,q,g,SEED,sha,read,hx,ROOT,ARMS,PROBE
import report1066 as b
from report1066 import p
import report1107 as earlier
HERE=Path(__file__).resolve()
def load(m,pins):
    s=SEED;a="Adam"
    z,data,w,sig,texts,units,source=f.context(m,s,a)
    rows,tests,probes,design=f.prepare(q.r.CachedSize(c.get_tokenizer(m)),z,data,texts,units,source)
    body=st.check(1119,m,s,a,pins)
    pr=read(c.dest(1119,m,s,a)/"checked.json")
    out=c.folder(1119,m,s,a,pr["gpu"])
    seal=read(out/"sealed.json")
    assert pr["sealed"]==sha(out/"sealed.json") and seal["hashes"]==f.assets(out)
    assert pr["gpu"]==seal["job"] and seal["sig"]==sig
    for key in ("design","initial","prefix","seconds","peak"):assert body[key]==seal[key]
    assert body["design"]==design and body["initial"]==source["initial"]
    log=out/("executed_"+pr["cpu"]+".json")
    assert pr["executed"]==body["executed"]==c.pins([log])
    pins.update(sig["files"]);pins.update(seal["hashes"]);pins.update(c.pins([out/"sealed.json",log]))
    raw=read(out/"generations.json");h=read(out/"training.json");tx=read(log)
    assert f.audit(h,raw,source,design,rows)
    assert len(tx)==body["calls"] and set(tx)=={id0 for tab in body["panels"].values() for id0 in tab["transactions"] if id0}
    v={};series={}
    rep=st.check(1107,m,s,"P00",pins)
    assert rep["checks"]==design["common"]
    for code in ARMS:
        tab=body["panels"][code];seq=tab["transactions"]
        assert tab["outputs"]==hx(raw[code]) and len(seq)==1600
        assert np.asarray(tab["grades"]["valid"]).ravel().tolist()==list(map(bool,seq))
        assert np.asarray(tab["grades"]["nonempty"]).ravel().tolist()==[bool(x and tx[x]["foreground"]) for x in seq]
        if code in ("AA","OO"):
            for orig in rep["fits"][int(code=="OO")::2]:
                assert orig["trained"]==body["final"][code]["weights"]
                assert orig["panel"]==tab
        assert body["final"][code]==h[code]["end"]
        assert body["pref"][code]=={j:t.measures(val,design) for j,val in h[code]["probes"].items()}
        series[code]={k:[body["pref"][code][str(j)][k] for j in (PROBE if len(code)==2 else (18,))]
                      for k in body["pref"][code]["18"]}
        r=b.features(tab,"Dual")
        v[code]={k:r[k] for k in earlier.FIELDS}
    return v,dict(gpu=pr["gpu"],cpu=pr["cpu"],trajectory=series,
               weights={k:h[k]["end"]["weights"] for k in ARMS},calls=len(tx),
               probes=design["probes"]["choices"],observed={k:h[k]["bill"]["grad"][17] for k in ("A","O")})
def contrasts(x):
    def diff(a,b):return {k:v-b[k] for k,v in a.items()}
    def avg(a,b):return {k:(v+b[k])/2 for k,v in a.items()}
    # Keep all signs in the original measurement units. A negative copy change is a reduction.
    for key,u,v in (("immediate","O","A"),("total","OO","AA"),("optimizer_A","AO","AA"),
                  ("optimizer_O","OO","OA"),("weights_A","OA","AA"),("weights_O","OO","AO")):
        x[key]=diff(x[u],x[v])
    for key in ("optimizer","weights"):x[key]=avg(x[key+"_A"],x[key+"_O"])
    x["interaction"]=diff(x["optimizer_O"],x["optimizer_A"])
    x["difference"]=diff(x["optimizer"],x["weights"])
    x["after"]=diff(x["total"],x["immediate"])
    for k,r in x["total"].items():
        assert np.allclose(r,x["weights"][k]+x["optimizer"][k])
        assert np.allclose(x["interaction"][k],x["weights_O"][k]-x["weights_A"][k])
    return x
def main(tag,models):
    models=models.split(",");assert len(set(models))==len(models)
    pins=c.pins([HERE,f.HERE,f.DOC,earlier.HERE,Path(b.__file__),Path(p.__file__),Path(st.__file__)])
    task,_=f.geo.d.checked();units=[item["key"] for item in task["Dual"]]
    rows={};checks={}
    for m in models:
        v,checks[m]=load(m,pins);x=contrasts(v)
        for name,r in x.items():rows.setdefault(name,[]).append(r)
        print(m,[(key,round(x[key]["copy_X"].mean()*100.,2)) for key in ARMS],flush=True)
    report={key:p.batch(units,np.ones(200,bool),p.combine(r),seed=11192026) for key,r in rows.items()}
    st.export(c.P/"1119"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,students=models,checks=checks,report=report))
def test():
    x={k:dict(y=np.array([h,h*h],float)) for h,k in enumerate(ARMS)}
    z=contrasts(x)
    for k,v in (("optimizer",[1,7]),("weights",[2,14]),("total",[3,21]),("interaction",[0,4]),("after",[2,20])):
        assert np.allclose(z[k]["y"],v)
    print("passed")
if __name__=="__main__":{"main":main,"test":test}[sys.argv[1]](*sys.argv[2:])

