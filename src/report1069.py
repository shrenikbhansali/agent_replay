"""Audit assignments chosen from visible strings and quantify the utility of delivered decisions."""
import os,sys,itertools,sqlite3
from pathlib import Path
import numpy as np
import shuffle1069 as w
import report1030 as parent
from report1030 import st,p,data
from shuffle1069 import c,reader,ex
def samples(z):
    y=parent.features(z,"One_Block")
    time={k:np.array(t,dtype=float)/100 for k,t in z["budget"].items()}
    assert set(time)==set(ex.TEST)|{"D"} and all(t.shape==(730,) and min(t)>0 for t in time.values())
    assert round(sum(t.sum() for t in time.values())*100)==z["inputs"]+z["outputs"]
    y["error"]=y["validX"]-y["X"]
    y["errorF"]=y["validF"]-y["F"]
    y["error_retry"]=y["error"]+y["X_extra"]*y["errorF"]
    y["blocked"]=y["X_extra"]*(1-y["validF"])
    assert np.array_equal(y["error_retry"]+y["blocked"]+y["X_retry"],np.ones(730))
    for v in (0,1,2):
        y["U"+str(v)]=y["X"]-v*y["error"]
        y["retryU"+str(v)]=y["X_retry"]-v*y["error_retry"]
        y["dropU"+str(v)]=y["F"]-v*y["errorF"]
    y.update(first_cost=time["X"],after_cost=time["X"]+y["X_extra"]*time["F"],omit_cost=time["F"],
             retryCD=y["X_retry"]*y["C_retry"]*y["D"])
    return y
def verify(obs,m,s):
    common={};bills={}
    for a,z in obs.items():
        assert (m,s,a)==(z["model"],z["seed"],z["arm"])
        q=z["details"];cost=z["cost"]
        for k in ("visible","priority","stats","largest","eligible","groups","treated","overlap","fixed_slots","collect","targets","eval_hash","version"):
            assert common.setdefault(k,q[k])==q[k]
        n=q["collect"]["total"];t=q["treated"]
        assert cost["n"]==cost["mass"]==cost["nonzero"]==n and cost["steps"]==(n+3)//4
        assert common.setdefault("out",cost["out"])==cost["out"]
        assert q["moved"]==(t if a not in ("Keep","Drop") else 0)
        assert t==4*min(q["eligible"]//4,q["eligible"]//2-q["largest"]) and sum(q["overlap"])*4==t
        if a!="Drop":
            assert common.setdefault("cost",cost)==cost
            assert q["audit"]["conflicts"]==q["conflicts"]==n-q["compatible"]
            assert common.setdefault("baseline",q["conflicts"]-q["menu_changed"])==q["conflicts"]-q["menu_changed"]
            if a!="Random":
                assert q["menu_changed"]==t*(a in ("Both","Swap"))
                assert q["content_changed"]==t*(a in ("Both","Other"))
        bills[a]={k:z[k] for k in ("cost","details","seconds","prep_train_s","padded","peak","inputs","outputs")}
    return bills
def main(tag,mm,ss,aa):
    models,seeds,arms=[v.split(",") for v in (mm,ss,aa)]
    assert all(t and len(t)==len(set(t)) for t in (models,seeds,arms))
    assert set(arms)<=set(w.ARMS) and "Keep" in arms
    src=c.pins([Path(__file__),w.HERE,w.DOC,reader.HERE,reader.DOC,Path(ex.__file__),Path(parent.__file__),
            Path(p.__file__),Path(st.__file__),data.OUT/"checked.json"])
    first=ex.p.benchmark(seeds[0])["dev_eval"]
    fits=[];bills={};result={}
    pairs=[(a,b) for a,b in itertools.permutations(arms,2) if b=="Keep" or a=="Swap" or (a,b) in
           [("Both","Other"),("Both","Random"),("Random","Drop"),("Both","Drop"),("Other","Drop")]]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        obs={a:st.check(1069,m,s,a,src) for a in arms}
        assert [x["key"] for x in first]==[x["key"] for x in ex.p.benchmark(s)["dev_eval"]]
        bills[m+"_"+s]=verify(obs,m,s)
        vals={a:samples(z) for a,z in obs.items()}
        for a,b in pairs:
            x=vals[a];v=vals[b]
            diff=vals[a+"-"+b]={k:t-v[k] for k,t in x.items()}
            for j in "012":
                diff["retry_vs_filter"+j]=x["retryU"+j]-v["dropU"+j]
                diff["first_vs_retry"+j]=x["U"+j]-v["retryU"+j]
            diff.update(won=x["X"]*(1-v["X"]),lost=v["X"]*(1-x["X"]))
        if {"Swap-Keep","Both-Other"}<=set(vals):
            vals["interaction"]={k:v-vals["Both-Other"][k] for k,v in vals["Swap-Keep"].items()}
        for key,v in vals.items():result.setdefault(key,[]).append(v)
    masks=p.masks(first);cluster=[x["dialogue"] for x in first]
    assert len(cluster)==730 and len(set(cluster))==320
    report={}
    for a,series in result.items():
        y=p.combine(series)
        small={k:v for k,v in y.items() if k in ("X","C","D","F","U1","retryU1","error_retry","X_retry","XCD")}
        panel=report[a]={v:p.batch(cluster,masks[v],y if v=="all" else small,seed=10692026) for v in ("all","novel")}
        print(a,{k:round(panel["all"]["levels"][k]["mean"],2) for k in ("X","F","X_retry","error_retry","retryU1")},flush=True)
    decision=None
    if {"Swap","Drop","Random"}<=set(arms):
        by={}
        for m in models:
            def effect(key):
                vec=report[key]["all"]["levels"]["retryU1"]["by_fit"]
                return float(np.mean([v for v,(f,_) in zip(vec,fits) if f==m]))
            r=effect("Swap-Random");d=effect("Swap-Drop")
            by[m]=dict(random=r,drop=d,pass_both=min(r,d)>=3)
        initial=("o37","gr8","olmo13","ms24")
        decision=dict(by_model=by,threshold=3,arm="Swap",pass_initial=
           sum(by[m]["pass_both"] for m in initial)>=3 if set(initial)<=set(models) else None)
    st.export(st.RESULTS/"1069"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
              report=report,decision=decision,bills=bills))
if __name__=="__main__":main(*sys.argv[1:])
