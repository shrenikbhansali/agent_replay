"""941 study estimates from paired, prefix-preserving regrades."""
import sys
from pathlib import Path
import probes940 as p
import cxstats as st

def main(dst,modellist,seedlist,armlist):
    models=modellist.split(",");seeds=list(map(int,seedlist.split(",")));arms=armlist.split(",")
    pins={};out={};history=[];checks={}
    for m in models:
        h=[{a:st.check("941b",m,s,a,pins) for a in arms} for s in seeds]
        history+=h
        out[m]=p.summarize941(h)
        checks[m]=[{a:z["forced"] for a,z in row.items()} for row in h]
    out["equal_model"]=p.summarize941(history)
    st.export(dst,dict(models=models,seeds=seeds,arms=arms,pins=pins,reports=out,checks=checks,
              analysis={f.name:st.sha(f) for f in [Path(__file__),Path(st.__file__),Path(p.__file__)]}))
if __name__=="__main__":main(*sys.argv[1:])

