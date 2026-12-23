"""Compare 987 adapters to 974 across legacy and revised interfaces."""
import os,sys,itertools
from pathlib import Path
import numpy as np
import report985 as mem
import report974 as basic
from report974 import st,p,data
def main(tag,ms,ss,aa):
    models,seeds,arms=[q.split(",") for q in [ms,ss,aa]]
    assert all(len(x)==len(set(x)) for x in [models,seeds,arms])
    files=[Path(__file__),Path(mem.__file__),Path(basic.__file__),Path(st.__file__),Path(p.__file__),
          st.ROOT/"notes/986_pre.md",data.OUT/"checked.json"]
    src={str(f.relative_to(st.ROOT)):st.sha(f) for f in files}
    xs=data.verified()["dev_eval"]
    fits=[];bins={};cost={};info=None
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);ev=None;y={}
        for a in arms:
            z=st.check(987 if mem.study(a)==985 else 974,m,"94301" if a=="Cold" else s,a,src)
            if info is None:info=z["current"]["info"]
            assert info==z["current"]["info"]
            if ev is None:ev=z["details"]["eval_hash"]
            assert ev==z["details"]["eval_hash"]
            cost["_".join([m,s,a])]=dict(seconds=z["seconds"],inputs=sum(z[k]["inputs"] for k in ("current","legacy")),
                                         outputs=sum(z[k]["outputs"] for k in ("current","legacy")))
            y[a]=basic.metrics(z)
        for a,b in mem.comparisons(arms):y[a+"-"+b]=basic.transitions(y[a],y[b])
        for a,q in y.items():bins.setdefault(a,[]).append(q)
    result={}
    for a,t in bins.items():
        v=result[a]=p.all_panels(xs,p.combine(t),seed=9742026,subset=basic.FOCUS)
        print(a,{k:round(v["all"]["levels"][k]["mean"],2) for k in ("D","L","X","C","F","joint","alignedX")},flush=True)
    st.export(st.RESULTS/"987"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,report=result,cost=cost))
if __name__=="__main__":main(*sys.argv[1:])
