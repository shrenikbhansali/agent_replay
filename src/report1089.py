"""Reconstruct merged generations and confirm outcomes on each actual version."""
import os,sys,sqlite3,itertools
from pathlib import Path
import numpy as np
import bare1089 as task
import report1066 as b
from report1066 import c,read,hx,sha,d,st,acq
HERE=Path(__file__).resolve()
def audit(m,s,a,src):
    prior=b.load(1067,m,s,"Strong_"+a,src)
    z=st.check(1089,m,s,a,src)
    proof=read(c.dest(1089,m,s,a)/"checked.json")
    f=c.folder(1089,m,s,a,proof["gpu"])
    h=read(f/"sealed.json")
    assert proof["sealed"]==sha(f/"sealed.json") and h["job"]==proof["gpu"]
    assert proof["registration"]==c.pins([task.receipt.HERE,task.receipt.DOC])
    assert z["details"]==h["design"] and h["hashes"]==task.assets(f)
    groups,ref,w,sig=task.context(m,s,a)
    assert h["sig"]==sig
    src.update(h["hashes"]);src.update(proof["registration"])
    log=f/("executed_"+proof["cpu"]+".json")
    assert proof["executed"]==z["executed"]==c.pins([log])
    src.update(c.pins([log,f/"sealed.json",w/"generations.json",w/"adapter.safetensors"]))
    rec=read(log);old=read(w/"generations.json")
    new=read(f/"predictions.json");ptr=read(f/"pointers.json")
    details=z["details"]
    assert len(new)==details["new"] and details["positions"]==hx(ptr) and details["original"]==hx(old)
    raw=[r for p in task.old.PANEL for r in old[p]]+new
    assert len(raw)==details["n"] and set(range(len(raw)))=={v for u in ptr.values() for v in u}
    assert len(rec)==z["calls"] and set(rec)=={v for t in z["panels"].values() for v in t["transactions"] if v}
    result={};costs={}
    for view in task.VIEWS:
        panels={};cost=dict(input=0,output=0,fetch=0,entries=0)
        for name in task.old.PANEL:
            k=view+"_"+name;tab=z["panels"][k];spec=details["plans"][k]
            assert tab["outputs"]==hx([raw[i] for i in ptr[k]])
            cost["input"]+=spec["total"];cost["output"]+=tab["out"]
            cost["fetch"]+=spec["borrowed"];cost["entries"]+=spec["n"]
            assert tab["out"]==sum(len(raw[i]) for i in ptr[k])
            if view=="Full":assert tab==prior["panels"][name]
            if view in ("Dictionary","COnly") and name!="Alias":assert tab==prior["panels"][name]
            for i,key in enumerate(tab["transactions"]):
                n=4 if name=="Single" else 8
                assert bool(key)==tab["grades"]["valid"][i//n][i%n]
                assert bool(key and rec[key]["foreground"])==tab["grades"]["nonempty"][i//n][i%n]
            panels[name]=tab
        if view in ("Dictionary","Bare","Plain"):
            for field in ("pixel","exact","display","valid"):
                # For AC, CA the action equals AA, and for BC, CB it equals BA, AB.
                x=np.asarray(panels["Dual"]["grades"][field]).reshape(200,2,4)
                y=np.asarray(panels["Alias"]["grades"][field]).reshape(200,2,4)
                assert np.array_equal(x[:,:,[0,0,2,1]],y)
            out=b.combine(panels)
            assert np.array_equal(out["Dual"]["pixel_all16"],out["Dual"]["pixel_all"])
        result[view]=dict(panels=panels);costs[view]=cost
    return result,dict(gpu=proof["gpu"],seconds=z["seconds"],peak=z["peak"],calls=z["calls"],
           design=details,costs=costs)
def main(tag,mm,ss="106601",method="I"):
    models=mm.split(",");seeds=ss.split(",")
    assert all(t and len(t)==len(set(t)) for t in (models,seeds))
    src={**b.pins(),**c.pins([HERE,task.HERE,task.DOC,task.old.HERE,task.old.DOC,task.order.HERE,task.order.DOC])}
    groups,ref=d.checked();bins={};checks={};fits=[]
    pairs=[(v,"Full") for v in task.VIEWS if v!="Full"]
    pairs+= [("Bare","Code"),("Earlier","Current"),("Plain","Bare"),("Dictionary","Bare"),("Plain","Rewrite")]
    for m,s in itertools.product(models,seeds):
        label=m+"_"+s;fits.append([m,s])
        tables,checks[label]=audit(m,s,method,src)
        b.evaluate(tables,bins,pairs)
        print(label,checks[label]["calls"],checks[label]["design"]["new"],flush=True)
    report=b.summaries(groups,bins)
    st.export(st.RESULTS/"1089"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
           fits=fits,checks=checks,method=method,report=report))
if __name__=="__main__":main(*sys.argv[1:])
