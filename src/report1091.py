"""Audit each pre-generation checkpoint decision and compare native map execution."""
import os,sys,itertools,sqlite3
from pathlib import Path
from collections import Counter
import numpy as np
import choose1091 as t
import report1066 as b
from report1066 import c,read,sha,hx,d,p,st,ROOT
HERE=Path(__file__).resolve()
def audit(m,s,a,src):
    method,salt=t.split(a)
    prior=b.load(1067,m,s,"Strong_"+method,src)
    orig=t.order.baseline(m,s,method)[1]
    z=st.check(1091,m,s,a,src)
    proof=read(c.dest(1091,m,s,a)/"checked.json")
    f=c.folder(1091,m,s,a,proof["gpu"])
    seal=read(f/"sealed.json")
    assert seal["job"]==proof["gpu"] and sha(f/"sealed.json")==proof["sealed"]
    assert proof["registration"]==c.pins([t.receipt.HERE,t.receipt.DOC])
    assert seal["hashes"]==t.assets(f) and seal["sig"]==t.context(m,s,a)[-1]
    info=z["details"]
    assert info["order"]==seal["steps"] and info["base"]==prior["details"]
    positions=list(range(64))
    if salt=="Reverse":positions.reverse()
    elif salt!="Original":positions=sorted(positions,key=lambda j:hx(["1091",salt,j]))
    assert info["reference"]==orig["steps"] and info["positions"]==positions
    assert z["cost"]==prior["cost"] and z["padded"]==prior["padded"]
    dec=read(f/"decision.json")
    assert seal["lock"]==sha(f/"decision.json") and dec["sig"]==seal["sig"] and dec["job"]==seal["job"]
    t.validate(dec,info)
    assert z["prediction"]==dec["forecast"] and dec["weights"]==z["sizes"]
    choice=z["prediction"]["choices"]
    for k,file in (("Mask","adapter.safetensors"),("End","end.safetensors")):
        assert sha(f/file)==dec["weights"][str(choice[k])]
    log=f/("executed_"+proof["cpu"]+".json")
    assert proof["executed"]==z["executed"]==c.pins([log])
    src.update(proof["registration"]);src.update(seal["hashes"]);src.update(c.pins([f/"sealed.json",log]))
    raw=read(f/"generations.json");rec=read(log)
    assert len(rec)==z["calls"] and set(rec)=={u for tab in z["panels"].values() for u in tab["transactions"] if u}
    assert set(raw)==set(z["panels"])=={str(j)+"_"+name for j in t.POINTS for name in t.old.PANEL}
    outputs={}
    for step in t.POINTS:
        panels={}
        for name in t.old.PANEL:
            key=str(step)+"_"+name
            tab=z["panels"][key]
            valid=np.asarray(tab["grades"]["valid"]).reshape(-1)
            fg=np.asarray(tab["grades"]["nonempty"]).reshape(-1)
            assert valid.tolist()==[bool(j) for j in tab["transactions"]]
            assert fg.tolist()==[bool(j and rec[j]["foreground"]) for j in tab["transactions"]]
            assert hx(raw[key])==tab["outputs"] and len(raw[key])==len(valid)
            panels[name]=tab
        group=b.combine(panels)
        y=group["Alias"];x=group["Dual"]
        outputs[step]=dict(all16=x["pixel_all16"],each=x["pixel_mean16"],AB=x["pixel_all"],C=y["pixel_all"],
             AC=y["pixel_allM"],BC=y["pixel_allX"],Single=group["Single"]["pixel_all"],
             wrong=(x["wrong_nonempty"]+y["wrong_nonempty"])/2,invalid=(x["parse_fail"]+y["parse_fail"])/2,
             opposite=(x["other_pixel"]+y["other_pixel"])/2,otherAC=y["other_pixel_M"],otherBC=y["other_pixel_X"])
    prob={step:float(v["all16"].mean()) for step,v in outputs.items()}
    best=max(prob,key=prob.get)
    detail=dict(proof=proof,decided=choice,oracle=best,agreement=best==choice["Mask"],forecast=z["prediction"]["metrics"],
                rows=info["order"],batch=info["batches"],initial=seal["sig"]["initial"],mask=dec["weights"][str(choice["Mask"])],
                curve=[100*prob[i] for i in t.POINTS],padded=z["padded"],cost=z["cost"],peak=z["peak"],
                tokens={k:v*len(t.POINTS) for k,v in info["probes"]["tokens"].items()},
                seconds=z["seconds"],fit=z["train"],checkpoint_seconds=sum(z["times"].values()))
    view={**choice,"Oracle":best,**{"S"+str(i):i for i in t.POINTS}}
    stats={}
    for measure in outputs[64]:
        values={k:outputs[v][measure] for k,v in view.items()}
        values["Average"]=np.mean([out[measure] for out in outputs.values()],axis=0)
        for k,v in values.items():stats[measure+"_"+k]=v
        for left,right in [("Mask",k) for k in values if k!="Mask"]+[("Likelihood","End"),("Full","End"),("Half","End"),("Oracle","End")]:
            stats[measure+"_"+left+"-"+right]=values[left]-values[right]
    return stats,detail
def main(tag,mm,ss="106601",orders="Cedar,Elm",rule="I"):
    models,seeds,arms=[t0.split(",") for t0 in (mm,ss,orders)]
    assert all(v and len(set(v))==len(v) for v in (models,seeds,arms))
    src={**b.pins(),**c.pins([HERE,t.HERE,t.DOC,t.order.HERE,t.order.DOC,t.old.HERE,t.old.DOC,
                               t.bare.HERE,t.bare.DOC,t.sense.HERE,t.sense.DOC])}
    groups,ref=d.checked()
    ids=[u["key"] for u in groups["Dual"]]
    single=[u["key"] for u in groups["Single"]]
    bins=[];checks={};fits=[];common={};positions=set()
    for m,s,order in itertools.product(models,seeds,arms):
        a=rule+"_"+order;label="_".join((m,s,a))
        scores,z=audit(m,s,a,src)
        checks[label]=z;bins.append(scores);fits.append([m,s,a])
        for k in ("initial","batch","padded"):
            assert common.setdefault((m,s,k),z[k])==z[k]
        assert (m,s,z["rows"]) not in positions
        positions.add((m,s,z["rows"]))
        print(label,z["decided"],z["curve"],flush=True)
    x=p.combine(bins);report={}
    for name,keys in (("paired",ids),("single",single)):
        take={k:v for k,v in x.items() if k.startswith("Single_")==bool(name=="single")}
        report[name]=p.batch(keys,np.ones(len(keys),bool),take,seed=10912026)
    fixed=max(t.POINTS,key=lambda i:report["paired"]["levels"]["all16_S"+str(i)]["mean"])
    dist={key:dict(Counter(u["decided"][key] for u in checks.values())) for key in next(iter(checks.values()))["decided"]}
    st.export(st.RESULTS/"1091"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
          fits=fits,checks=checks,report=report,fixed=fixed,selections=dist))
if __name__=="__main__":main(*sys.argv[1:])
