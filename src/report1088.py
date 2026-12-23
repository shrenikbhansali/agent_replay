"""Reconstruct exposure constraints and score native GetMap under direct and indirect coverage."""
import sys,sqlite3,os,itertools
from pathlib import Path
from collections import Counter
import report1079 as prev
import triangle1088 as task
from report1079 import b,c,p,d,read,sha,hx,st
HERE=Path(__file__).resolve()
def audit(m,s,arms,src):
    initial=b.load(1066,m,s,"Matched",src)
    accepted=initial["panels"]["practice"]["grades"]["exact"]
    n=sum(t[0] and t[3] for t in accepted)
    assert n>=4
    fixed={};checks={};result={}
    for a in arms:
        z,r,after,new=prev.artifacts(1088,m,s,a,src)
        assert r["sig"]==task.context(m,s,a)[-1]
        info=z["details"];cost=z["cost"]
        assert n==info["eligible"] and info["rendered"]==6*n
        assert info["active"]==cost["nonzero"]==4*n and cost["mass"]==2*n and cost["steps"]==(n+3)//4
        assert cost["n"]==9*n
        assert all(v==initial["design"][k] for k,v in info["evaluations"].items())
        patterns=task.choose(a,n)
        assert info["patterns"]==dict(Counter(patterns))
        edges=Counter(q for g in patterns for q in task.PATTERNS[g])
        assert info["edges"]==dict(edges)
        for j in (0,1):
            assert {v:sum(edges[q] for q in task.CODES if q[j]==v) for v in "ABC"}==dict(A=n,B=n*2,C=n)
        assert edges["AB"]+edges["CB"]==edges["BA"]+edges["BC"]==edges["BB"]==n
        assert edges["AC"]+edges["CA"]+edges["AA"]+edges["CC"]==n
        if a in ("Chain","Chain2"):
            assert set(edges)==set(["CC","AB","BB","BA","AA","CB","BC"]) and min(edges.values())>0
        if a in ("Old","New","Chain","Chain2","One","Four","Sixteen","SixtyFour"):
            assert edges["AC"]+edges["CA"]==0
        for tag in ("table","counts","evaluations","evidence","order","physical","invariant","answers","prompts","hist"):
            assert fixed.setdefault(tag,info[tag])==info[tag]
        for tag in ("padded","cost"):
            assert fixed.setdefault(tag,z[tag])==z[tag]
        assert fixed.setdefault("parent",r["sig"]["initial"])==r["sig"]["initial"]
        result[a]=z
        checks[a]=dict(weights=after,steps=r["steps"],meta=info,seconds=z["seconds"],train=z["train"])
    return result,dict(common=fixed,agents=checks)
def main(tag,mm,ss,aa):
    agents,seeds,arms=[t.split(",") for t in (mm,ss,aa)]
    assert all(t and len(set(t))==len(t) for t in (agents,seeds,arms))
    assert set(arms)<=set(task.ARMS)
    groups,ref=d.checked()
    src={**b.pins(),**c.pins([HERE,prev.HERE,task.HERE,task.DOC,task.old.HERE,task.old.DOC])}
    fits=[];checks={};bins={}
    pairs=[(a,"Old") for a in arms if a!="Old" and "Old" in arms]
    extra=[("Chain","New"),("Direct","Chain"),("Direct","New"),("Left","Right"),
           ("Chain2","Chain"),("Direct2","Direct"),("Direct2","Chain2"),("Left","Chain"),("Right","Chain")]
    pairs.extend((a,b0) for a,b0 in extra if a in arms and b0 in arms)
    for m,s in itertools.product(agents,seeds):
        label=m+"_"+s;fits.append([m,s])
        tables,checks[label]=audit(m,s,arms,src)
        b.evaluate(tables,bins,pairs)
        print(label,[(a,t["details"]["edges"]) for a,t in tables.items()],flush=True)
    report=b.summaries(groups,bins)
    st.export(st.RESULTS/"1088"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
           fits=fits,checks=checks,arms=arms,report=report))
if __name__=="__main__":main(*sys.argv[1:])
