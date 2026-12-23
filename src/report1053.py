"""Audit cheap alternatives at the same exact points in an evolving agent's trajectory."""
import os,sys,sqlite3,itertools
from pathlib import Path
import numpy as np
import report1049 as base
import readback1053 as audit
from report1049 import st,p,data,live
from readback1053 import hx,c
VIEWS=("Issued","Repeat","C","X","F","W")
KEYS=("exact","valid","repair","method","opposite","tokens")
def grade(m,s,stream,rule,src,shared):
    arm=stream+"_"+rule
    z=st.check(1053,m,s,arm,src)
    orig=st.check(1049,m,s,arm,src)
    assert (z["model"],z["seed"],z["arm"])==(m,s,arm)
    assert len(z["trace"])==len(z["design"])==len(orig["trace"])==5
    stats=[];bills=[]
    for t,(obs,a,b) in enumerate(zip(orig["trace"],z["trace"],z["design"],strict=True)):
        for key in ("designs","mismatch","menu","previous"):
            assert shared.setdefault((t,key),b[key])==b[key]
        assert b["previous"]==obs["results"]["offers"] and b["original"]==obs["results"]["proposals"]
        assert sum(b["generated"])==obs["results"]["tokens_out"]
        assert a["scores"]["Issued"]["exact"]==obs["results"]["approved"]
        n=len(b["mismatch"])
        groups={k:{name:np.asarray(a["scores"][k][name],float) for name in KEYS} for k in VIEWS}
        bad=np.array(b["mismatch"],float)
        unit={k:np.array(x["tokens"],float) for k,x in b["designs"].items()}
        unit["Issued"]=bad*unit["X"]+(1-bad)*unit["C"]
        unit["Repeat"]=unit["Issued"]
        assert int(unit["Issued"].sum())==obs["results"]["tokens_in"]
        for k,metric in groups.items():
            for name,q in metric.items():
                assert q.shape==(n,) and np.isfinite(q).all()
                if name!="tokens":assert np.isin(q,[0,1]).all()
                if k=="Issued":assert np.array_equal(q,bad*groups["X"][name]+(1-bad)*groups["C"][name])
            assert np.all(metric["exact"]<=metric["repair"]) and np.all(metric["exact"]<=metric["valid"])
            assert metric["tokens"].min()>0
        out=dict(identical=np.array(a["identical"],float),changing=bad)
        for k in ("X","C","F","Issued","W","Repeat"):
            u=groups[k]
            out[k]=u["exact"]
            out[k+"_map"]=u["repair"]
            out[k+"_method"]=u["method"]
            out[k+"_invalid"]=1-u["valid"]
            out[k+"_legal_wrong"]=u["valid"]-u["exact"]
            out[k+"_cost"]=unit[k]+u["tokens"]
            out[k+"_in"]=unit[k];out[k+"_out"]=u["tokens"]
        for k in ("X","C","Issued"):
            out[k+"_retry"]=out[k]+out[k+"_invalid"]*out["F"]
            out[k+"_retry_cost"]=out[k+"_cost"]+out[k+"_invalid"]*out["F_cost"]
            assert np.max(out[k+"_retry"])<=1
        for k in ("","_cost"):
            out["Issued_filter"+k]=bad*out["F"+k]+(1-bad)*out["C"+k]
            out["Issued_warn"+k]=bad*out["W"+k]+(1-bad)*out["C"+k]
        out["CX"]=out["X"]*out["C"]
        out["flip"]=np.abs(out["Repeat"]-out["Issued"])
        out["invalid_loss"]=out["X_retry"]-out["X"]
        out["benefit"]=out["X"]-out["F"]
        stats.append(out)
        bills.append({k:[int(unit[k].sum()),int(groups[k]["tokens"].sum())] for k in VIEWS})
    result={k:np.concatenate([q[k] for q in stats]) for k in stats[0]}
    assert result["Issued"].shape==(1038,)
    return result,dict(waves=bills,seconds=z["seconds"],peak=z["peak"])
def contrasts(ys,rules):
    for name,before in base.pairs(rules):
        x=ys[name];y=ys[before]
        comp={k:u-y[k] for k,u in x.items()}
        for left,right in (("X","F"),("X","X_retry"),("X","C"),("X","W"),("X","X_map"),
                    ("Issued","Issued_filter"),("Issued","Issued_retry"),("Issued","Issued_warn"),
                    ("Issued","Issued_map"),("Issued","C")):
            comp[left+"_vs_"+right]=x[left]-y[right]
            for lab,operation in (("wins",lambda u,v:u*(1-v)),("losses",lambda u,v:(1-u)*v)):
                if left=="X" and right=="F":comp[lab]=operation(x[left],y[right])
        ys[name+"-"+before]=comp
    return ys
def frontier(ys,mask,rules):
    out={}
    for a,b in base.pairs(rules):
        x,y=[p.combine(ys[k]) for k in (a,b)]
        points={}
        for name,low,high in (("Direct","C","X"),("Filter","C","F"),("Retry","C_retry","X_retry"),
                       ("Warn","C","W"),("Current","C","C"),("Repair","C_map","X_map")):
            d0=100*(x["C"][:,mask]-y[low][:,mask]).mean()
            d1=100*(x["X"][:,mask]-y[high][:,mask]).mean()
            crossing=None if np.isclose(d0,d1) else float(-d0/(d1-d0))
            points[name]=dict(match=st.rounded(d0),stale=st.rounded(d1),
                        crossing=st.rounded(crossing) if crossing is not None and 0<=crossing<=1 else None,
                        share={str(j):st.rounded((1-j/100)*d0+(j/100)*d1) for j in (0,1,5,10,20,50,75,100)})
        out[a+"-"+b]=points
    return out
def analyze(ids,obs,masks,rules):
    # Use one cluster draw for all policies and fits. Prices are counts per request.
    report={};cross={};counts={}
    for j,(group,mask) in enumerate(masks.items()):
        measure=st.Paired(np.asarray(ids),mask,seed=10532026+j,b=10000)
        cross[group]=frontier(obs,mask,rules)
        for key,entries in obs.items():
            y=p.combine(entries)
            metrics={}
            if group in ("wave5","later","all"):
                metrics={k:z for k,z in y.items() if not k.endswith(("_in","_out","_cost"))}
                counts.setdefault(key,{})[group]={k:st.rounded(v[:,mask].mean()) for k,v in y.items()
                                               if k.endswith(("_in","_out","_cost"))}
            else:
                metrics={k:z for k,z in y.items() if k in ("C","X","F","W","Issued","X_vs_F","Issued_vs_Issued_filter",
                      "Issued_filter","X_retry","X_invalid","Issued_retry","Issued_map","X_map","flip","identical")}
            levels={}
            for block in range(0,len(metrics),48):
                keys=list(metrics)[block:block+48]
                mat=np.array([metrics[k][:,mask] for k in keys])*100
                point=mat.mean(2)
                dist=(mat.mean(1)@measure.group)@measure.w.T
                lo,hi=np.quantile(dist,[.025,.975],axis=1)
                for k,name in enumerate(keys):
                    levels[name]=dict(mean=st.rounded(point[k].mean()),lo=st.rounded(lo[k]),hi=st.rounded(hi[k]),
                                      by_fit=st.rounded(point[k]))
            report.setdefault(key,{})[group]=dict(info=measure.info,levels=levels)
    return report,cross,counts
def main(tag,stream,mm,ss,aa):
    models,seeds,rules=[q.split(",") for q in (mm,ss,aa)]
    assert all(len(set(t))==len(t) and t for t in (models,seeds,rules))
    src=c.pins([Path(__file__),Path(audit.__file__),audit.DOC,Path(live.__file__),live.DOC,Path(base.__file__),
                       Path(st.__file__),Path(p.__file__),data.OUT/"checked.json"])
    waves=live.partition(live.p.benchmark(seeds[0]))
    ids=[x["dialogue"] for w in waves for x in w]
    period=np.array([j+1 for j,w in enumerate(waves) for x in w])
    assert len(ids)==1038 and len(set(ids))==450
    fits=[];bins={};costs={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);values={};cache={}
        detail=costs[m+"_"+s]={}
        for a in rules:values[a],detail[a]=grade(m,s,stream,a,src,cache)
        for key,u in contrasts(values,rules).items():bins.setdefault(key,[]).append(u)
    masks={**{"wave"+str(t):period==t for t in range(1,6)},"later":period>1,"all":period>0}
    report,cross,counts=analyze(ids,bins,masks,rules)
    for key,items in report.items():
        print(key,"wave5",{k:round(v["mean"],2) for k,v in items["wave5"]["levels"].items()
              if k in ("Issued","C","X","F","X_retry","X_map","W","X_vs_F","flip")},flush=True)
    st.export(st.RESULTS/"1053"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,stream=stream,
          rules=rules,report=report,counts=counts,frontier=cross,cost=costs))
if __name__=="__main__":main(*sys.argv[1:])

