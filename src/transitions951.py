"""Pointwise decomposition of retrieval and self-training differences."""
import json,sys,os
from pathlib import Path
import numpy as np
import cxstats as st, cxpanel as p
import dialog942 as corpus

ORDER=["unrecovered","reconciled_only","direct"]
def flags(tr,v):
    g=tr["columns"]
    y=np.asarray(g[v+"/exact"],int)
    z=np.asarray(g[v+"_Oracle/exact"],int)
    old=np.asarray(g[v+"/old_exact"],int)
    assert len(y)==730 and (y+old<=z).all()
    return y,z,old

def transition(left,right):
    b,x,ob=left
    a,y,oa=right
    code0=b+x;code1=a+y
    paid0=x-b;paid1=y-a
    assert (a-b==y-x-(paid1-paid0)).all()
    ans=dict(raw=a-b,reconciled=y-x,binding=paid1-paid0,old=oa-ob,mixed=(paid1-oa)-(paid0-ob),
             lost=b*(1-a),won=(1-b)*a,hidden_loss=b*(1-a)*y,revealed_win=(1-b)*x*a,
             still_right=b*a,new_recovered=(1-x)*y,lost_recovered=x*(1-y),
             lost_and_gained=b*(1-a)*(1-x)*y)
    assert not np.any(ans["lost_and_gained"])
    for j in range(3):
        for k in range(3):
            ans[f"cell{j}{k}"]=((code0==j)&(code1==k)).astype(int)
    assert np.all(sum(v for k,v in ans.items() if k.startswith("cell"))==1)
    assert np.array_equal(ans["hidden_loss"],ans["cell21"])
    return ans

def main(tag,ms,ss="94301",arms="B"):
    models=ms.split(",");seeds=ss.split(",");arms=arms.split(",")
    assert all(len(set(x))==len(x) for x in [models,seeds,arms])
    src={}
    for f in (Path(__file__),Path(st.__file__),Path(p.__file__),corpus.OUT/"checked.json"):
        src[str(f.relative_to(st.ROOT))]=st.sha(f)
    xs=corpus.verified()["dev_eval"]
    samples={};common=None;fit=[]
    for m in models:
        for s in seeds:
            split={}
            fit.append([m,s])
            for a in arms:
                f=st.RESULTS/"951"/"traces"/m/s/(a+".json")
                tr=json.loads(f.read_bytes())
                src[str(f.relative_to(st.ROOT))]=st.sha(f)
                assert tr["model"]==m and tr["arm"]==a and str(tr["seed"])==s
                for k,h in tr["pins"].items():
                    if k not in src:src[k]=st.sha(st.ROOT/k)
                    assert src[k]==h
                ident=(tr["matched"],tr["versions"],tr["retrieval"])
                if common is not None:assert common==ident
                common=ident
                split[a]={v:flags(tr,v) for v in "FECW"}
                for lo,hi in ["FE","EC","FC","EW"]:
                    samples.setdefault(a+"/"+hi+"-"+lo,[]).append(transition(split[a][lo],split[a][hi]))
            for lo,hi in ["TU","BT","BU"]:
                if lo not in arms or hi not in arms:continue
                for v in "FECW":
                    samples.setdefault(hi+"-"+lo+"/"+v,[]).append(transition(split[lo][v],split[hi][v]))
    masks=p.masks(xs);match=np.array(common[0],bool)
    masks.update(match=match,mismatch=~match)
    result={}
    for k,v in samples.items():
        a=p.combine(v)
        z=result[k]=p.all_panels(xs,a,masks,seed=951331)
        print(k,{j:round(z["all"]["levels"][j]["mean"],2) for j in ["raw","binding","reconciled","lost","won","hidden_loss"]},flush=True)
    st.export(st.RESULTS/"951"/("switch_"+tag+".json"),dict(pins=src,job=os.environ["SLURM_JOB_ID"],fits=fit,
             order=ORDER,panels=result))
if __name__=="__main__":main(*sys.argv[1:])
