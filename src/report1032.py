"""Contrasts in learning to dispatch with equally valid actions."""
import learn1032 as worker
from pathlib import Path
import os,sys,sqlite3,itertools
import numpy as np
import cxstats as st
import cxpanel as stats
import handle1031 as agent


import report1031 as probe
from report1031 import extract,exposure,report

def comparisons(arms):
    pairs=probe.comparisons(arms)
    for a in arms:
        if a.startswith("KL") or a in ("Cross","Match"):
            pairs+=[(a,b) for b in ("T","I","Switch","U") if b in arms]
    if {"Cross","Match"}<=set(arms):pairs.append(("Cross","Match"))
    return pairs
def main(tag,ms,ss,aa):
    models,seeds,arms=[q.split(",") for q in (ms,ss,aa)]
    assert all(len(v)==len(set(v)) and v for v in (models,seeds,arms))
    src=agent.c.pins([worker.DOC,Path(worker.__file__),Path(st.__file__),Path(stats.__file__),agent.DOC,Path(__file__),Path(agent.__file__),
                      agent.p.data.OUT/"checked.json"])
    xs=agent.p.benchmark(seeds[0])["dev_eval"]
    bins={};fits=[];cost={};shown=None;selection={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);obs={};sig=None;common=None
        for a in arms:
            z=st.check(1031 if a=="B" else 1032,m,s,a,src)
            assert z["eval"]["ids"]==[x["key"] for x in xs]
            if sig is None:sig=z["details"]["eval"]
            assert sig==z["details"]["eval"]
            if shown is None:shown=z["eval"]["shown"]
            assert shown==z["eval"]["shown"]
            obs[a]=extract(z)
            if a=="B":selection[m+"_"+s]=exposure(z["practice"])
            if a!="B":
                j=z["details"]
                data={k:j[k] for k in ("common","ids","steps","n","mass","inp","pad","lr")}
                if common is None:common=data
                assert data==common
                if a in ("T","I","Switch","U","Cross","Match"):assert j["coeff"]==0 and not j["xor"]
                if a.startswith("KL") and "T" in obs:
                    assert cost[m+"_"+s+"_T"]["weights"]==j["weights"]
                cost[m+"_"+s+"_"+a]=dict(seconds=z["seconds"],peak=z["peak"],loss=z["loss"],
                         train=z["prep_train_s"],**{k:v for k,v in j.items() if k not in ("eval","practice")})
            else:cost[m+"_"+s+"_"+a]=dict(seconds=z["seconds"],peak=z["peak"])
        for a,b in comparisons(arms):obs[a+"-"+b]={k:v-obs[b][k] for k,v in obs[a].items()}
        for k,v in obs.items():bins.setdefault(k,[]).append(v)
    result=report(bins,xs,shown,10322026)
    st.export(st.RESULTS/"1032"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
                    arms=arms,cost=cost,selection=selection,report=result,units="nll and margin in natural logs, others percentage points"))
if __name__=="__main__":main(*sys.argv[1:])

