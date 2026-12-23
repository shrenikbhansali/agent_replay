"""Keep the issued letter and change its meaning or its source positions."""
from pathlib import Path
import os,sys,itertools
import numpy as np
import orders1042 as worker
import report1041 as base
from report1041 import task,panel,st,extract

def comparisons(arms):
    pairs=[("Full","Keep"),("Cross","Aligned"),("Full","Aligned"),("Full","Cross"),("Positions","Rename"),
           ("Cross","Keep"),("Aligned","Keep"),("Positions","Keep"),("Rename","Keep"),("Full","Rename"),("Full","Positions")]
    pairs.extend((a,"B") for a in arms if a!="B")
    return [(a,b) for a,b in pairs if a in arms and b in arms]

def prove(obs):
    signature=None;logs={};aligned={}
    for a,z in obs.items():
        if a=="B":continue
        d=z["details"]
        shared={k:v for k,v in d.items() if k not in ("w","positive","fractions","weighted_inp")}
        if signature is None:signature=shared
        assert signature==shared
        assert z["arm"]==a and d["w"]==worker.weights(a)
        assert d["positive"]==d["n"]*sum(int(t>0) for t in d["w"])
        if a in ("Cross","Aligned","Full"):assert d["fractions"][:3]==[.5]*3
        if a in ("Cross","Aligned"):
            assert d["fractions"][3]==(a=="Aligned")
            for k in ("positive","weighted_inp","tokenproof","sourceproof"):
                assert aligned.setdefault(k,d[k])==d[k]
        if "B" in obs:assert obs["B"]["details"]==d["eval"]
        assert worker.hx(d["sources"])==d["sourcehash"] and len(d["sources"])==d["n"]
        logs[a]=dict(details={k:v for k,v in d.items() if k!="sources"},seconds=z["seconds"],
                     peak=z["peak"],train=z["prep_train_s"],loss=z["loss"])
    return logs

def main(tag,mm,ss,aa):
    models,seeds,arms=[q.split(",") for q in (mm,ss,aa)]
    assert all(q and len(q)==len(set(q)) for q in (models,seeds,arms))
    assert all(a=="B" or a in worker.ARMS for a in arms)
    src=task.c.pins([Path(__file__),Path(base.__file__),Path(worker.__file__),worker.DOC,
                     Path(st.__file__),Path(panel.__file__),Path(task.__file__),task.DOC,
                     Path(task.agent.__file__),task.agent.DOC,task.agent.p.data.OUT/"checked.json"])
    xs=task.agent.followups(task.agent.p.benchmark(seeds[0]),False)
    fits=[];bins={};bills={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);key=m+"_"+s
        obs={a:st.check(1041 if a=="B" else 1042,m,s,a,src) for a in arms}
        assert all(z["eval"]["ids"]==[x["key"] for prev,x in xs] for z in obs.values())
        bills[key]=prove(obs)
        y={a:extract(z) for a,z in obs.items()}
        for a,b in comparisons(arms):y[a+"-"+b]={k:v-y[b][k] for k,v in y[a].items()}
        if all(a in arms for a in ("Full","Positions","Rename","Keep")):
            y["interaction"]={k:v-y["Rename-Keep"][k] for k,v in y["Full-Positions"].items()}
        for k,v in y.items():bins.setdefault(k,[]).append(v)
    st.export(st.RESULTS/"1042"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
               arms=arms,bills=bills,report=base.report(bins,xs,10422026)))
if __name__=="__main__":main(*sys.argv[1:])
