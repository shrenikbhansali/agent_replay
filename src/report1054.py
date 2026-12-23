"""Within-dialogue contrast of source preference and conditional source use."""
import sys,os,itertools,sqlite3
from pathlib import Path
import numpy as np
import authority1054 as w
from report974 import st,p,data
def values(g):
    z={}
    for form in w.FORMS:
        def get(k,n):return np.asarray(g[form+k][n],float)
        q={}
        for k in w.SOURCES:
            q[k]=get(k,"exact")
            for n in ("method","repaired","other","choiceM","choiceE","targetM","targetE"):
                q[n+"_"+k]=get(k,n)
            assert np.all(q[k]<=q["method_"+k]) and np.all(q[k]<=q["repaired_"+k])
            assert np.all(q["choiceM_"+k]+q["choiceE_"+k]<=1)
        q["mixture"]=(q["M"]+q["E"])/2
        q["paired"]=q["M"]*q["E"]
        q["neither"]=(1-q["M"])*(1-q["E"])
        q["methods"]=q["method_M"]*q["method_E"]
        q["repairs"]=q["repaired_M"]*q["repaired_E"]
        q["respond"]=q["choiceM_M"]-q["choiceM_E"]
        q["follow"]=q["choiceM_M"]*q["choiceE_E"]
        q["reverse"]=q["choiceE_M"]*q["choiceM_E"]
        q["both_menu"]=q["choiceM_M"]*q["choiceM_E"]
        q["both_examples"]=q["choiceE_M"]*q["choiceE_E"]
        assert np.all(q["follow"]>=q["methods"]) and np.all(q["methods"]>=q["paired"])
        for k,x in q.items():z[(form+"_" if form!="late" else "")+k]=x
    return z
def main(tag,ms,ss,aa):
    models,seeds,arms=[v.split(",") for v in (ms,ss,aa)]
    assert all(len(t)==len(set(t)) for t in [models,seeds,arms]) and len(seeds)==1
    src=w.c.pins([Path(__file__),Path(w.__file__),w.DOC,Path(p.__file__),Path(st.__file__),data.OUT/"checked.json"])
    bins={};fits=[];bills={}
    b=w.p.benchmark(seeds[0]);xs=b["dev_eval"]
    _,meta=w.render(b);mask={"all":np.ones(730,bool)}
    for k in ("shown","covered","both"):mask[k]=np.array([d[k] for d in meta],bool)
    mask["uncovered"]=~mask["covered"]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);bill=bills[m+"_"+s]={}
        labels={};sig=None
        for a in arms:
            z=st.check(1054,m,s,a,src)
            assert (z["model"],z["seed"],z["arm"])==(m,s,a)
            if sig is None:sig=z["design"]
            assert sig==z["design"] and sig["parts"]==w.hx(meta)
            labels[a]=values(z["grades"])
            bill[a]=dict(inputs=sig["tokens"],generated=z["outputs"],seconds=z["seconds"],peak=z["peak"])
        for a,k in [("One_Block","One_Replay"),("One_Block","B"),("One_Replay","B"),("One_Block","One_Drop"),
                    ("I","T"),("U","T"),("I","B"),("T","B"),("U","I"),("Switch","T")]:
            if a in labels and k in labels:labels[a+"-"+k]={v:t-labels[k][v] for v,t in labels[a].items()}
        for a,y in labels.items():bins.setdefault(a,[]).append(y)
    clusters=[x["dialogue"] for x in xs]
    assert len(set(clusters))==320
    report={}
    for name,hist in bins.items():
        z=p.combine(hist)
        report[name]={q:p.batch(clusters,ma,z,seed=10542026) for q,ma in mask.items() if ma.any()}
        level=report[name]["covered"]["levels"]
        print(name,{k:round(level[k]["mean"],2) for k in ["M","E","paired","respond","mixture","methods","both_menu"]},flush=True)
    st.export(st.RESULTS/"1054"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
                      arms=arms,report=report,bills=bills))
if __name__=="__main__":main(*sys.argv[1:])
