"""Compare old-action migration on identical retail units. All 4 edits travel with their customer."""
import os,sys,json
from pathlib import Path
import numpy as np
import cxstats as st
import cxpanel as p
import outcome952 as metric
from outcome952 import r
CRITERIA=("success","wrong","silent","exact","strict","valid","parser","write","executed","state","reply","same_current")
METHODS=("prior","write2_16","effect2_16","effect1_16","effect2_2","effect2_4","effect2_8","effect2_64","effect8_64")

def main(tag,modelstring,models_plans="lexical,o37,olmo7,gr8"):
    models=modelstring.split(",");plans=models_plans.split(",")
    assert len(set(models))==len(models) and len(set(plans))==len(plans)
    src=metric.pins()
    for path in (Path(__file__),Path(st.__file__),Path(p.__file__)):src[str(path.relative_to(st.ROOT))]=st.sha(path)
    rows=r.usable("evaluation")
    users={x["key"]:x["customer"] for x in rows}
    old={x["key"]:x["old"] for x in rows}
    assert len(rows)==len(users)==229 and len(set(users.values()))==84
    meta=None
    def read(plan):
        folder=958 if plan in ("Describe","Express") else 954
        path=st.RESULTS/str(folder)/"score"/(plan+".json")
        x=json.loads(path.read_bytes())
        src[str(path.relative_to(st.ROOT))]=st.sha(path)
        assert x["model"]==plan
        for k,h in x["pins"].items():
            if k not in src:src[k]=st.sha(st.ROOT/k)
            assert src[k]==h
        return x
    a=read("lexical")
    meta=a["info"]
    keys=[(q["version"],q["key"]) for q in meta]
    assert len(keys)==len(set(keys))==916 and set(keys)=={(v,k) for v in ["nest","merged","deprec","behavior"] for k in users}
    assert all(q["op"]==old[q["key"]].name for q in meta)
    customers=[users[k] for v,k in keys]
    op=[q["op"] for q in meta];version=[q["version"] for q in meta]
    def columns(scores):
        assert len(scores)==len(meta)
        mat={key:np.array([x[key] for x in scores],float) for key in CRITERIA}
        for extra in ("lenient","selected"):
            if extra in scores[0]:mat[extra]=np.array([x[extra] for x in scores],float)
        assert (mat["success"]<=mat["write"]).all() and (mat["success"]+mat["wrong"]<=1.).all()
        return mat
    scores={"as_is":columns([metric.grade(v,k,old[k]) for v,k in keys]),
            "published":columns([metric.grade(v,k,r.official(v,old[k])) for v,k in keys])}
    assert scores["published"]["success"].sum()==916
    cost={};curves={}
    for plan in [*plans,"Express","Describe"]:
        x=read(plan)
        assert meta==x["info"]
        curves[plan]={nm:row["all"] for nm,row in x["report"].items()}
        for test in METHODS:
            method=plan+"/"+test
            scores[method]=columns(x["scores"][test])
            cost[method]={k:curves[plan][test][k] for k in ("queries","programs")}
    reference={k:x["success"] for k,x in scores.items()}
    full={}
    for m in models:
        each={}
        for display in ("F","O","C"):
            y=st.check(953,m,"95301",display,src)
            assert y["info"]==meta
            label=m+"/"+display
            scores[label]=columns(y["grades"])
            cost[label]={k:y[k] for k in ["seconds","inputs","outputs"]}
            each[display]=scores[label]["success"]
            each[display+"_lenient"]=scores[label]["lenient"]
        full[m]=each
    def summary(variables):
        z=p.batch(customers,np.ones(len(meta),bool),variables,seed=9532026)
        z["version"]=p.bygroup(version,variables)
        z["op"]=p.bygroup(op,variables)
        z["cross"]=p.bygroup([v+"/"+a for v,a in zip(version,op,strict=True)],variables)
        return z
    counts={k:{col:int(x.sum()) for col,x in v.items()} for k,v in scores.items()}
    panels={}
    pairs=[("O","F"),("C","F"),("lexical/effect2_16","F"),("lexical/effect2_16","C"),
           ("lexical/effect2_16","C_lenient"),("lexical/effect2_16","lexical/prior"),
           ("Express/effect2_16","Express/write2_16"),("Describe/effect2_16","Describe/write2_16"),
           ("Describe/effect2_16","Describe/prior"),("Describe/effect2_16","C"),("Describe/prior","F")]
    short={k:v for k,v in reference.items() if k in {"as_is","published"} or (k.split("/")[0] in
           ("lexical","Describe","Express") and k.split("/")[1] in ("prior","effect2_16","write2_16"))}
    def paired(rec):return p.contrasts({**short,**rec},pairs,counts=False)
    for name in models+["equal_model"]:
        cells=models if name=="equal_model" else [name]
        z=panels[name]=summary(p.combine([paired(full[m]) for m in cells]))
        print(name,{k:round(z["levels"][k]["mean"],2) for k in ["F","O","C","C_lenient","C-F","lexical/effect2_16-C"]},flush=True)
    separate=summary({k:v[None,:] for k,v in reference.items()})
    st.export(st.RESULTS/"953"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,models=models,plans=plans,
        totals=counts,cost=cost,panels=panels,curves=curves,grammar=separate))
if __name__=="__main__":main(*sys.argv[1:])
