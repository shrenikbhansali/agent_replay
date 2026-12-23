"""Effect of caller-provided syntax on approval coverage and ambiguous actions."""
import os,sys,itertools,sqlite3
from pathlib import Path
import numpy as np
import header1078 as task
import report1072 as b
from report1072 import w,c,d,st,p,read,hx,sha
HERE=Path(__file__).resolve()
def origin(m,src):
    z=b.load(1078,m,"107801","Stem",src,task)
    proof=read(c.dest(1078,m,"107801","Stem")/"checked.json")
    f=c.folder(1078,m,"107801","Stem",proof["gpu"])
    seal=read(f/"sealed.json")
    assert all(z[k]==seal[k] for k in ("heads","info","design"))
    return z,f
def practice(items,doc):
    y=doc["grades"]
    g={k:np.array(val,float).reshape(-1,2) for k,val in y.items()}
    cols={k:v.mean(1) for k,v in g.items()}
    cols.update(two=g["approved"].min(1),any=g["approved"].max(1),tokens=np.array(doc["budget"]).reshape(-1,2).mean(1)/100,
                U1=cols["success"]-cols["wrong"])
    return cols
def compare(log):
    keys=list(log)
    assert len(keys)==2
    return {k:y-log[keys[0]][k] for k,y in log[keys[1]].items()}
def main(tag,mm):
    models=mm.split(",")
    assert models and len(set(models))==len(models)
    src={**b.pins(),**c.pins([HERE,task.HERE,task.DOC])}
    fixture=d.checked();seq=w.sequences(fixture)
    bins={};hist={};inventory={};bills={};fits=[]
    xs=fixture["groups"]["test"]
    for m in models:
        stock=b.load(1072,m,"107201","Cold",src)
        stem,f=origin(m,src);fits.append([m,"107801"])
        assert all(t==stock["design"][k] for k,t in stem["design"].items())
        bills[m]={k:stem[k] for k in ("heads","info","calls","timing","seconds","peak")}
        logs={};rec=inventory[m]={}
        for arm,z in (("Free",stock),("Stem",stem)):
            top=z["panels"]["practice"]["Direct"]
            rec[arm]=b.logstats(seq["practice"],top);logs[arm]=practice(seq["practice"],top)
        logs["Stem-Free"]=compare(logs)
        for key,v in logs.items():hist.setdefault(key,[]).append(v)
        for name in ("test","word"):
            inputs={a:z["panels"][name]["Direct"] for a,z in (("Free",stock),("Stem",stem))}
            data=b.rows(xs,inputs,[("Stem","Free")])
            for key,v in data.items():bins.setdefault(name,{}).setdefault(key,[]).append(v)
        print(m,[x["all"]["total"] for x in rec.values()],rec["Stem"]["all"]["eligible"],flush=True)
    groups=fixture["groups"]["practice"]
    keys=[x["key"] for x in groups];assert len(keys)==len(set(keys))==512
    logresult={a:{op:p.batch(keys,np.array([x["op"]==op or op=="all" for x in groups]),p.combine(vals),seed=10782026)
                      for op in ("Window","Swatch","all")} for a,vals in hist.items()}
    report={n:b.bootstrap(xs,obs) for n,obs in bins.items()}
    st.export(st.RESULTS/"1078"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
            bills=bills,practice=inventory,report=report,coverage=logresult))
if __name__=="__main__":main(*sys.argv[1:])
