"""How many minority responses suffice? Paired, fitted comparisons on the same underlying objects."""
import sys,os,sqlite3,itertools
from pathlib import Path
import numpy as np
import minority1097 as t
import report1093 as base
from report1093 import c,b,st,hx,sha,read,p
HERE=Path(__file__).resolve()
def controls():
    return {**b.pins(),**c.pins([HERE,base.HERE,t.HERE,t.DOC,t.train.HERE,t.train.DOC,t.paired.HERE,t.old.HERE,
                 t.old.DOC,t.stem.HERE,t.stem.DOC,t.paired.st.RESULTS/"1092/primary.json",t.paired.st.RESULTS/"1092/raw.json"])}
def audit(m,s,a,src,data,common,f,seq,xs):
    z=b.load(1097,m,s,a,src,t)
    proof=read(c.dest(1097,m,s,a)/"checked.json")
    folder=c.folder(1097,m,s,a,proof["gpu"]);seal=read(folder/"sealed.json")
    assert seal["initial"]==z["initial"] and seal["steps"]==z["steps"] and seal["details"]==z["details"]
    assert seal["sig"]["model"]==m and seal["sig"]["seed"]==s and seal["sig"]["arm"]==a
    assert seal["sig"]["files"]["src/minority1097.py"]==sha(t.HERE)
    for k in ("cost","initial","padded"):assert common.setdefault(k,z[k])==z[k]
    d=z["details"]
    for k in ("hist","tests","prefix","physical","answers","targets","selected","approvals","design"):
        assert common.setdefault(k,d[k])==d[k]
    assert z["cost"]["n"]==1828 and z["cost"]["nonzero"]==z["cost"]["mass"]==914 and z["cost"]["steps"]==115
    role,n,alt=t.split(a);items=t.train.select(data,"Swatch",s)
    assert hx(items)==d["selected"] and len(items)==457 and d["n"]==len(items)
    assert (role,n,alt)==(d["role"],d["exceptions"],d["draw"])
    order=t.order((items,),alt);flip=set(order[:n])
    assert d["rank"]==hx(order)
    assert d["indices"]==[i for i,item in enumerate(items) if item["key"] in flip]
    assignments=[(r["key"] in flip)^(role=="R") for r in items]
    assert hx(assignments)==d["sources"] and sum(assignments)==d["conversions"] and hx(list(map(float,assignments)))==d["credit"]
    assert len({r["object"] for r in items})==d["objects"]==243
    assert len({r["object"] for r in items if r["key"] in flip})==d["objects_changed"]
    rec=read(folder/("executed_"+proof["cpu"]+".json"));result={}
    for name in t.PANEL:
        tab=base.add(f,seq[name],z["panels"][name]["Direct"],rec)
        result[name]=b.features(xs,tab)
    return result,dict(gpu=proof["gpu"],cpu=proof["cpu"],flips=n,objects=d["objects_changed"],indices=d["indices"],
        train=z["train"],seconds=z["seconds"],steps=z["steps"],targets=d["targets"],conversions=d["conversions"])
def pieces(tables):
    tags=list(tables)
    out=dict(tables)
    for k,tab in tables.items():
        if k in ("L0","R0"):continue
        anchor=k[0]+"0"
        if anchor in tables:out[k+"-"+anchor]={m:v-tables[anchor][m] for m,v in tab.items()}
        if "_" in k and k.split("_")[0] in tables:
            ref=k.split("_")[0]
            out[k+"-"+ref]={m:v-tables[ref][m] for m,v in tab.items()}
    for k in tags:
        if not k.startswith("L"):continue
        r="R"+k[1:]
        if r not in tags:continue
        x=tables[k];y=tables[r]
        avg={m:(x[m]+y[m])/2 for m in x}
        avg.update(majority=(x["success_M"]+y["success_X"])/2,minority=(x["success_X"]+y["success_M"])/2)
        out["Mean"+k[1:]]=avg
        out[k+"-"+r]={m:x[m]-y[m] for m in x}
        if k!="L0" and "L0" in tags and "R0" in tags:
            base0={m:(tables["L0"][m]+tables["R0"][m])/2 for m in tables["L0"]}
            base0.update(majority=(tables["L0"]["success_M"]+tables["R0"]["success_X"])/2,
                        minority=(tables["L0"]["success_X"]+tables["R0"]["success_M"])/2)
            out["Mean"+k[1:]+"-Mean0"]={m:avg[m]-base0[m] for m in avg}
    return out
def main(tag,ms,aa,ss="107301"):
    models,arms,seeds=[x.split(",") for x in (ms,aa,ss)]
    assert all(x and len(set(x))==len(x) for x in (models,arms,seeds))
    f,data,info=t.context(models[0],seeds[0],arms[0])
    xs=[x for x in f["groups"]["test"] if x["op"]=="Swatch"]
    assert len(xs)==100;groups=[x["key"] for x in xs]
    seq={n:[r for r in t.d.sequence(f["groups"],n) if r[0]["op"]=="Swatch"] for n in t.PANEL}
    src=controls();fits=[];audits={};bins={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        same={};mix={};checks={}
        for a in arms:
            metrics,checks[a]=audit(m,s,a,src,data,same,f,seq,xs)
            for name,dct in metrics.items():mix.setdefault(name,{})[a]=dct
        audits[m+"_"+s]=dict(fixed=same,checks=checks)
        for n,tables in mix.items():
            for key,v in pieces(tables).items():bins.setdefault(n,{}).setdefault(key,[]).append(v)
        print(m,s,[(a,round(100*mix["test"][a]["success_all"].mean(),3)) for a in arms],flush=True)
    report={n:{a:p.batch(groups,np.ones(len(xs),bool),p.combine(entries),seed=10972026) for a,entries in tables.items()}
        for n,tables in bins.items()}
    st.export(st.RESULTS/"1097"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,report=report,checks=audits))
if __name__=="__main__":main(*sys.argv[1:])
