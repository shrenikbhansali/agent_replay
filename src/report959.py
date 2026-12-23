"""Paired historical and in-context vocabulary contrasts. All effects in percentage points."""
import sys,os
from pathlib import Path
import numpy as np
import cxstats as st, cxpanel as p
import dialog942 as data

LEVELS=["direct","reconciled","legal","binding","mixed","method","method0","method1",
        "method_current","key0","key1","key_current","key_unseen0","key_unseen1","mixed_correct","values"]
BOTH=("method","key","key_any","key_with_method","key_unseen","method_unseen","exact")
def features(records):
    y={}
    for m,z in records.items():
        y[m]={v:{k:np.asarray(q,float) for k,q in fields.items()} for v,fields in z["metrics"].items()}
    sig=None
    for m,x in y.items():
        for v,row in x.items():
            assert all(r.shape==(730,) for r in row.values())
            assert np.all(row["direct"]+row["binding"]==row["reconciled"])
            assert np.all(row["direct"]<=row["legal"])
            assert np.all(row["method0"]+row["method1"]+row["method_current"]==row["method"])
            for k in ("absent_key0","absent_key1","absent_method0","absent_method1","key_eligible0","key_eligible1"):
                assert np.array_equal(row[k],y['H0'][v][k])
    assert records["H0"]["inputs"]["panel"]==records["H1"]["inputs"]["panel"]
    assert records["H0"]["inputs"]["other"]==records["H1"]["inputs"]["other"]
    for z in records.values():
        assert z["info"]==records["H0"]["info"] and all(z["inputs"][k]==records["H0"]["inputs"][k] for k in ("panel","other"))
    x0,x1=y["H0"],y["H1"]
    same=[x0["E0"],x1["E1"]]
    opposite=[x0["E1"],x1["E0"]]
    main={}
    def preference(record,which):
        return record[which+"0"]-record[which+"1"]
    for which in BOTH:
        # Average effect on the probability of the label that was acquired.
        for view in ("F","E0","E1","C"):
            main[f"learn/{view}/{which}"]=.5*(preference(x0[view],which)-preference(x1[view],which))
        main["learn/E/"+which]=.5*(main["learn/E0/"+which]+main["learn/E1/"+which])
        # Average effect of changing only which answers are retrieved.
        main["show/E/"+which]=.25*sum(preference(t["E0"],which)-preference(t["E1"],which) for t in (x0,x1))
        main["opposite/recall/"+which]=.5*(opposite[0][which+"0"]+opposite[1][which+"1"])
        main["opposite/shown/"+which]=.5*(opposite[0][which+"1"]+opposite[1][which+"0"])
        main["same/both/"+which]=.5*(same[0][which+"0"]+same[1][which+"1"])
        main["F/learned/"+which]=.5*(x0["F"][which+"0"]+x1["F"][which+"1"])
        main["F/other/"+which]=.5*(x0["F"][which+"1"]+x1["F"][which+"0"])
        if "Cold" in y:
            ch=y["Cold"]
            main["cold/show/"+which]=.5*(preference(ch["E0"],which)-preference(ch["E1"],which))
            main["show-minus-cold/"+which]=main["show/E/"+which]-main["cold/show/"+which]
    for k in LEVELS:
        for name,rows in [("same",same),("opposite",opposite),("F",[x0["F"],x1["F"]]),("C",[x0["C"],x1["C"]])]:
            main[name+"/"+k]=.5*sum(t[k] for t in rows)
        for hi,lo in [("same","opposite"),("same","F"),("opposite","F"),("C","same"),("C","opposite"),("C","F")]:
            main[f"{hi}-{lo}/"+k]=main[hi+"/"+k]-main[lo+"/"+k]
        if "Cold" in y:
            ch=y["Cold"]
            main["cold/E/"+k]=.5*(ch["E0"][k]+ch["E1"][k])
            main["cold/F/"+k]=ch["F"][k];main["cold/C/"+k]=ch["C"][k]
            main["trained/F/"+k]=main["F/"+k]-ch["F"][k]
            main["trained/E/"+k]=.5*(main["same/"+k]+main["opposite/"+k])-main["cold/E/"+k]
    own=[]
    for m in ("H0","H1"):
        hist=np.asarray(records[m]["history"]["grades"]["strict"],float)
        assert hist.shape==(730,4)
        own.append(hist)
    for j,v in enumerate("DFRL"):
        for i,t in enumerate(own):main["history/H"+str(i)+"/"+v]=t[:,j]
        main["history/H1-H0/"+v]=own[1][:,j]-own[0][:,j]
    values={}
    ratios={}
    for m,z in y.items():
        for v,cols in z.items():
            for k in LEVELS:values[m+"/"+v+"/"+k]=cols[k]
            denom=cols["method"].sum()
            ratios[m+"/"+v]=dict(correct_method=int(denom),
                   by_key=[int(cols[f"key_with_method{j}"].sum()) for j in (0,1)],
                   rates=[round(100*float(cols[f"key_with_method{j}"].sum())/denom,6) if denom else None for j in (0,1)])
    return main,values,ratios

def filters(xs,z):
    out=p.masks(xs)
    m=np.array([x["match"] for x in z["info"]],bool)
    versions=np.array([x["version"] for x in z["info"]])
    out.update(match=m,mismatch=~m,v2=versions=="2",v3=versions=="3")
    for v in ("F","E0","E1"):
        q=z["metrics"][v]
        for role in ("key","method"):
            out[v+"_absent_"+role]=np.array(q["absent_"+role+"0"],bool)&np.array(q["absent_"+role+"1"],bool)
        out[v+"_eligible_key"]=np.array(q["key_eligible0"],bool)&np.array(q["key_eligible1"],bool)
    out["both_absent_key"]=out["E0_absent_key"]&out["E1_absent_key"]
    return {k:v for k,v in out.items() if v.sum()>0}

def main(tag,ms,seeds="94301",cold="0"):
    models=ms.split(",");ss=seeds.split(",")
    xs=data.verified()["dev_eval"]
    src={str(f.relative_to(st.ROOT)):st.sha(f) for f in [Path(__file__),Path(p.__file__),Path(st.__file__),data.OUT/"checked.json"]}
    keep=[];details=[];fits=[];ratios={}
    common=None
    for m in models:
        for s in ss:
            z={a:st.check(959,m,s,a,src) for a in ("H0","H1")}
            if int(cold):z["Cold"]=st.check(959,m,94301,"Cold",src)
            if common is not None:assert common==z["H0"]["info"]
            common=z["H0"]["info"]
            main,detail,cond=features(z)
            keep.append(main);details.append(detail);fits.append([m,s]);ratios[m+"_"+s]=cond
    masks=filters(xs,z["H0"])
    focus=["learn/F/key","learn/F/method","learn/E/key","learn/E/method","show/E/key","show/E/method",
           "opposite/recall/key","opposite/shown/key","F/direct","same/direct","opposite/direct","same-opposite/direct",
           "same-opposite/reconciled","same-F/direct","opposite-F/direct","same-F/reconciled",
           "opposite-F/reconciled","history/H1-H0/D","history/H1-H0/L","learn/E/key_unseen","show/E/key_unseen"]
    if int(cold):focus+=["cold/show/key","cold/show/method","trained/F/direct","trained/E/direct"]
    report=p.all_panels(xs,p.combine(keep),masks,seed=9592026,subset=focus)
    detail=p.batch([x["dialogue"] for x in xs],masks["all"],p.combine(details),seed=9592026)
    for k in focus:
        y=report["all"]["levels"][k]
        print(k,*[round(y[v],2) for v in ("mean","lo","hi")],flush=True)
    st.export(st.RESULTS/"959"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
              report=report,detail=detail,ratios=ratios,cold=bool(int(cold))))
if __name__=="__main__":main(*sys.argv[1:])
