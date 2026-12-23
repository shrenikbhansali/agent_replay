"""Matched occasion of disagreement on the original natural TicketTalk episodes."""
from pathlib import Path
import os,sys,sqlite3,itertools
import numpy as np
import cxpanel as calc
import cxstats as st
import draft1022 as draft
import report1018 as reference
from report1018 import levels,prepare,r,d,o
def compare(arms):
    order=["Needed","Redundant","Independent","Stale","Same","ShortStale","ShortSame","LongStale","LongSame",
           "OneNeeded","OneRedundant","Observed","Cross","Match","Mix","Original","All","B","Cold"]
    return list(itertools.combinations(sorted(arms,key=order.index),2))

def check_fit(m,s,arms,src):
    parent=st.check(1017,m,s,"B",src)
    old=[a for a in arms if a not in draft.ALL]
    obs,control=reference.check_fit(m,s,old,src) if old else ({},{})
    agreements=None;input_sig=None;physical=None;meta={}
    for a in arms:
        if a not in old:obs[a]=st.check(1022,m,s,a,src)
        z=obs[a];data=z["details"];cost=z["cost"]
        assert (z["model"],z["seed"],z["arm"])==(m,s,a)
        assert data["collect"]==parent["collect"]
        sig=[data[k] for k in ("questions","routes","ids")]
        if input_sig is None:input_sig=sig
        assert input_sig==sig
        if a in old:continue
        coverage=data["coverage"]
        if agreements is None:agreements=coverage
        assert agreements==coverage
        assert all(obs[v]["details"]["coverage"]==coverage["source"] for v in old)
        n=coverage["n"]
        assert cost["steps"]==(n+3)//4 and cost["mass"]==n
        if a in draft.WEIGHTS:
            t=[data["common"],cost["inp"],cost["out"],z["padded"]]
            if physical is None:physical=t
            assert physical==t and cost["n"]==n*4
            assert cost["nonzero"]==n*sum(y>0 for y in draft.WEIGHTS[a])
            assert list(n*np.array(draft.WEIGHTS[a]))==data["choice"]
        else:assert cost["n"]==cost["nonzero"]==n
        meta[a]=dict(cost=cost,assignment=data["choice"],active=data["activated"],
                   **{f:z[f] for f in ("seconds","peak","outputs","inputs","padded","prep_train_s")})
    for arm in ("Redundant","Independent","Stale","Same"):
        if arm in arms and "Needed" in arms:
            assert meta[arm]["active"]==meta["Needed"]["active"]
    return obs,dict(coverage=agreements,matched=meta,older=control,eval=input_sig)

def main(tag,ms,ss,aa):
    models,seeds,arms=[g.split(",") for g in (ms,ss,aa)]
    assert all(len(set(x))==len(x) and x for x in (models,seeds,arms))
    src={**d.pins(),**{str(p.relative_to(st.ROOT)):st.sha(p) for p in
                    (Path(__file__),Path(draft.__file__),draft.DOC,Path(reference.__file__),Path(r.__file__),r.DOC,Path(o.__file__),o.DOC,d.MAN,Path(st.__file__),Path(calc.__file__))}}
    docs=d.checked();xs,masks=prepare(docs)
    groups=[x["dialogue"] for x in xs]
    info={};bins={};fits=[]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        obs,meta=check_fit(m,s,arms,src)
        info[m+"_"+s]=meta;vals={a:levels(z) for a,z in obs.items()}
        for a,b in compare(arms):
            diff={k:v-vals[b][k] for k,v in vals[a].items()}
            for t in r.TYPES:
                curr=vals[a][t+"/exact"];earlier=vals[b][t+"/exact"]
                diff[t+"/won"]=curr*(1-earlier);diff[t+"/lost"]=earlier*(1-curr)
            vals[a+"-"+b]=diff
        cell=["ShortStale","ShortSame","LongStale","LongSame"]
        if set(cell)<=set(arms):
            vals["interaction"]={k:vals[cell[0]][k]-vals[cell[1]][k]-vals[cell[2]][k]+vals[cell[3]][k] for k in vals[cell[0]]}
        for a,v in vals.items():bins.setdefault(a,[]).append(v)
    report={}
    for key,hists in bins.items():
        y=calc.combine(hists)
        core={k:v for k,v in y.items() if k.split("/")[-1] in ("exact","method","both","stale","hidden","edited")}
        report[key]={label:calc.batch(groups,mask,y if label in d.TEST else core,seed=10222026) for label,mask in masks.items() if mask.any()}
        print(key,{q:[round(report[key][q]["levels"][t+"/exact"]["mean"],2) for t in r.TYPES] for q in d.TEST},flush=True)
    st.export(st.RESULTS/"1022"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
       fits=fits,arms=arms,metadata=info,report=report))
if __name__=="__main__":main(*sys.argv[1:])

