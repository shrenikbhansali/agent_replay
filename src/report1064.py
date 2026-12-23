"""Matched interventions on 3-way successes, including feasibility and evidence against the prediction."""
from pathlib import Path
import os,sys,itertools
import numpy as np
import credit1064 as task
import report1063 as prev
from report1063 import st,p,c,route,EVEN,ODD,hx
def verify(tables,prior,name,m,s):
    stats,vals=prev.census(prior)
    ref=tables["T"];raw=ref["details"]["raw8"]
    y=np.asarray(prior["grades"]["exact"])
    half=[task.approved(t) for t in y]
    num=stats["unique"]
    assert num==sum(map(bool,half))
    chosen=np.array([[int(i in group) for i in range(8)] for group in half])
    source=chosen if name=="Only" else y
    assert raw==(source.sum(0)*8).tolist()
    bill=dict(stats=stats)
    for a,x in tables.items():
        assert (m,s,name+"_"+a)==(x["model"],x["seed"],x["arm"])
        z=x["details"];cost=x["cost"]
        for k in ("physical","positions","grid","raw8","selected","requests","frozen","evaluation"):
            assert z[k]==ref["details"][k]
        for k in ("inp","out","mass","n","steps"):
            assert cost[k]==ref["cost"][k]
        assert x["padded"]==ref["padded"]
        assert z["grid"]==hx(y.tolist()) and z["selected"]==source.sum()==cost["mass"]
        assert z["requests"]==(num if name=="Only" else stats["covered"])
        assert (z["even"],z["odd"])==(stats["even_only"],stats["odd_only"])
        want={"T":0,"Switch":32*num,"Half":16*num,"Low":4*num,"High":28*num,
              "Soft":4*(num+6*(num//2)),"Split":32*(num//2),"Free":int(4*source.sum()),
              "Equal":int(sum(4*(8-y[j].sum()) for j,g in enumerate(half) if g))}
        assert z["moved8"]==want[a]
        assert sum(z["totals8"])==sum(raw)
        diff=(np.asarray(z["totals8"])-np.asarray(raw)).reshape(2,2,2)
        if a!="Free":
            assert z["tokens8"]==ref["details"]["tokens8"]
            assert all((diff.sum(k)==0).all() for k in range(3))
        else:assert (diff.sum(1)==0).all()
        if a in ("T","Switch","Split"):
            assert z["hist"]==ref["details"]["hist"] and cost["nonzero"]==z["selected"]
            if name=="Only":assert z["unique"]==z["selected"]
        if a in ("Low","High","Soft","Half","Equal"):
            assert cost["nonzero"]==z["selected"]+4*num
        assert 0<=z["failed8"]<=z["moved8"]
        bill[a]=dict(details=z,cost=cost,padded=x["padded"],seconds=x["seconds"],train=x["train"],peak=x["peak"])
    return bill
def main(tag,name,mm,ss,aa):
    models,seeds,arms=[x.split(",") for x in (mm,ss,aa)]
    assert all(t and len(t)==len(set(t)) for t in (models,seeds,arms))
    assert "T" in arms
    for a in arms:assert task.split(name+"_"+a)==(name,a)
    groups=route.checked();src=prev.pins()
    src.update(c.pins([Path(__file__),Path(task.__file__),task.DOC]))
    store={k:{} for k in ("A","Natural")};bills={};cache={};fits=[]
    pairs=[(a,"T") for a in arms if a!="T"]
    pairs+=[(a,b) for a,b in (("T","Switch"),("Half","Switch"),("Half","Free"),
                 ("High","Low"),("Equal","Half"),("Soft","Half")) if a in arms and b in arms]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);pure=st.check(1063,m,s,"Grid",src)
        tabs={a:st.check(1064,m,s,name+"_"+a,src) for a in arms}
        bills[m+"_"+s]=verify(tabs,pure["panels"]["practice"],name,m,s)
        data={a:z["panels"] for a,z in tabs.items()}
        data["Start"]=pure["panels"]
        prev.comparison(data,store,cache,pairs)
        print(m,s,name,arms,flush=True)
    report=prev.summaries(groups,store,cache)
    st.export(st.RESULTS/"1064"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],name=name,pins=src,
            fits=fits,bills=bills,report=report))
if __name__=="__main__":main(*sys.argv[1:])
