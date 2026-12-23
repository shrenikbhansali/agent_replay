"""Paired literal exchanges. Compare correct launches, retained historical skills and cheap remedies."""
import sys,os,sqlite3,itertools
from pathlib import Path
import numpy as np
import exchange1030 as work
import report974 as ref
from report974 import st,p,data
import policy984 as policy
def study(a):
    if a=="B":return 974
    if a=="Switch":return 1012
    return 1030 if "_" in a else 1001
def features(z,a):
    cols=["D"]+[prefix+k for k in work.TEST for prefix in ("","valid","aligned","method","keys","values")]
    raw=ref.metrics(z) if study(a)!=1030 else z["grades"]
    y={k:np.array(raw[k],float) for k in cols}
    assert all(t.shape==(730,) and np.isin(t,[0,1]).all() for t in y.values())
    y.update(XC=y["X"]*y["C"],joint=y["X"]*y["C"]*y["E"]*y["F"],
             XCD=y["X"]*y["C"]*y["D"],binding=y["alignedX"]-y["X"],gap=y["C"]-y["X"])
    for t in "XCE":
        assert np.all(y[t]<=y["valid"+t]) and np.all(y[t]<=y["aligned"+t])
        y[t+"_extra"]=1-y["valid"+t]
        y[t+"_retry"]=y[t]+y[t+"_extra"]*y["F"]
    return y
def comparisons(arms):
    pairs=[]
    for a in arms:
        if study(a)!=1030:continue
        src,method=work.split(a)
        pairs.extend((a,q) for q in ("B","T","I","Switch","U"))
        pairs.extend((a,src+"_"+q) for q in ("Replay","Block","Drop","Warn","SwapOrder","Half","Slot"))
        if src=="One":pairs.extend((a,q) for q in ("OneT","OneU","OneMenu","OneCross"))
    return [x for x in dict.fromkeys(pairs) if x[1] in arms and x[0]!=x[1]]
def verify(m,s,obs,counts):
    common={};ids=None;historic=None;out={}
    for a,z in obs.items():
        if study(a)!=1030:continue
        d=z["details"];stat=d["collect"];src,method=work.split(a)
        assert all(stat[k]==v for k,v in counts[src].items())
        assert sum(stat["attempts"])==733
        bill=z["cost"];n=stat["total"]
        assert bill["n"]==bill["nonzero"]==bill["mass"]==n and bill["out"]==d["emitted_tokens"]
        assert bill["steps"]==(n+3)//4
        group=[d[k] for k in ("collect","targets","order","original","examples","emitted_tokens")]
        assert common.setdefault(src,group)==group
        if method in ("Block","Slot","Any","Reverse"):
            key=method if method!="Reverse" else "BlockReverse"
            assert d["moved"]==stat[key]["items"] and d["slots"]==stat[key]["changed"]
        if method=="Replay":assert d["moved"]==d["slots"]==0
        if method not in ("Drop","SwapOrder","Warn"):
            assert common.setdefault(src+"_cost",bill)==bill
        if ids is None:ids=d["eval_hash"];historic=d["version"]
        assert ids==d["eval_hash"] and historic==d["version"]
        out[a]=dict(**bill,**d,seconds=z["seconds"],prep_train_s=z["prep_train_s"],padded=z["padded"],
                   eval_in=z["inputs"],eval_out=z["outputs"])
    return out
def main(tag,ms,ss,aa):
    models,seeds,arms=[v.split(",") for v in (ms,ss,aa)]
    assert all(len(z)==len(set(z)) and z for z in [models,seeds,arms])
    src=work.c.pins([Path(__file__),Path(work.__file__),work.DOC,work.registry.DOC,Path(work.registry.__file__),
          Path(ref.__file__),Path(p.__file__),Path(st.__file__),Path(policy.__file__),data.OUT/"checked.json"])
    bins={};fits=[];bills={}
    xs=work.p.benchmark(seeds[0])["dev_eval"]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        b=work.p.benchmark(s)
        info,flags=policy.detector(b)
        assert flags["X"].all() and flags["E"].all() and not flags["C"].any()
        assert [x["key"] for x in xs]==[x["key"] for x in b["dev_eval"]]
        obs={a:st.check(study(a),m,s,a,src) for a in arms}
        tables=st.check(1000,m,s,"Grid",src)["tables"]
        counts={}
        for code in work.registry.SOURCES:
            recs=work.registry.layout(b,s,code)
            y=[tables["Four"]["grades"][x["idx"]//4][x["idx"]%4] for x in recs]
            counts[code]=work.registry.census(recs,y,s)
        bills[m+"_"+s]=verify(m,s,obs,counts)
        labels={a:features(z,a) for a,z in obs.items()}
        for a,k in comparisons(arms):
            y,v=labels[a],labels[k]
            diff={q:u-v[q] for q,u in y.items()}
            for t in "XE":
                diff[t+"_vs_filter"]=y[t]-v["F"]
                diff[t+"_vs_retry"]=y[t]-v[t+"_retry"]
                diff[t+"_vs_repair"]=y[t]-v["aligned"+t]
            diff["won"]=y["X"]*(1-v["X"]);diff["lost"]=v["X"]*(1-y["X"])
            labels[a+"-"+k]=diff
        for a,z in labels.items():bins.setdefault(a,[]).append(z)
    clusters=[x["dialogue"] for x in xs]
    assert len(xs)==730 and len(set(clusters))==320
    masks=p.masks(xs)
    report={}
    for name,hists in bins.items():
        y=p.combine(hists)
        core={k:v for k,v in y.items() if k in ("X","C","E","D","F","X_retry","alignedX","XC","X_vs_retry")}
        panel=report[name]={q:p.batch(clusters,mask,y if q=="all" else core,seed=10302026)
             for q,mask in masks.items() if q in ("all","novel") and mask.any()}
        print(name,{k:round(panel["all"]["levels"][k]["mean"],2) for k in ("X","C","E","D","XC")},flush=True)
    st.export(st.RESULTS/"1030"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
                      report=report,bills=bills))
if __name__=="__main__":main(*sys.argv[1:])
