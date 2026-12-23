"""Matched practice on a positional train service. All approvals and pairings checked from grades."""
import sys,os,sqlite3,itertools
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import order1060 as act
import report1059 as base
from report1059 import st,p,route,c,agent
def study(a):return 1059 if a in agent.ARMS else 1060
def exposure(table,rules):
    totals={};all_shifts={}
    N=sum(map(sum,table))
    for rule in rules:
        total=[F(0) for _ in range(4)];failed=F(0);changed=0
        for y in table:
            if not sum(y):continue
            each=[F(0) for _ in range(4)]
            for idx,(i,j) in enumerate(agent.CELLS):
                if not y[idx]:continue
                probs=act.weights(rule,y,i,j)
                changed+=int(probs[j]!=1)
                for k,t in enumerate(probs):
                    if not y[2*i+k]:failed+=t
                    each[2*i+k]+=t
            if rule=="I":
                assert each==[F((y[2*i]+y[2*i+1])*(y[j]+y[2+j]),sum(y)) for i,j in agent.CELLS]
            if rule=="T":assert list(map(F,y))==each
            if rule in act.FIXED:
                assert all(sum(each[i::2])==sum(y[i::2]) for i in (0,1))
            assert all(sum(each[i:i+2])==sum(y[i:i+2]) for i in (0,2))
            total=[x+y0 for x,y0 in zip(total,each,strict=True)]
        assert sum(total)==N
        totals[rule]=list(map(str,total))
        all_shifts[rule]=(changed,str(failed))
    return totals,all_shifts
def verify(m,s,obs,parent):
    prior=parent["panels"]["practice"];table=prior["grades"]["exact"]
    stats=base.collect(prior);cache={}
    result={"source":stats}
    probs,changes=exposure(table,[a for a in obs if study(a)==1060])
    for a,z in obs.items():
        assert (z["model"],z["seed"],z["arm"])==(m,s,a)
        val=result[a]=dict(seconds=z["seconds"],peak=z["peak"],cost=z["cost"],padded=z["padded"],train=z["train"])
        if study(a)==1059:continue
        j=z["details"];bill=z["cost"]
        val["details"]=j
        assert j["table"]==act.hx(table) and j["approved"]==stats["n"] and j["requests"]==stats["covered"]
        assert (j["changed"],j["failed"])==changes[a] and j["distribution"]==probs[a]
        for k in ("physical","positions","answers","evaluation"):
            assert cache.setdefault(k,j[k])==j[k]
        assert j["evaluation"]=={k:t for k,t in parent["design"].items() if k!="practice"}
        assert bill["n"]==2*j["approved"] and abs(bill["mass"]-j["approved"])<1e-8
        for k in ("n","inp","out","steps"):assert cache.setdefault(k,bill[k])==bill[k]
        assert cache.setdefault("padded",z["padded"])==z["padded"]
        assert cache.setdefault("answers_mass",j["weighted"][1])==j["weighted"][1]
        if a in act.FIXED:
            assert cache.setdefault("exact_masses",j["weighted"])==j["weighted"]
            if a!="I":assert cache.setdefault("hist",j["hist"])==j["hist"] and bill["nonzero"]==j["approved"]
        if a in ("Switch","Reverse","Both"):
            changed=2*sum(stats["patterns"][k] for k in (
                 ["1001","0110"] if a=="Both" else ["1001"] if a=="Switch" else ["0110"]))
            assert j["changed"]==changed
    return result
def main(tag,mm,ss,aa):
    models,seeds,arms=[v.split(",") for v in (mm,ss,aa)]
    assert all(len(set(t))==len(t) and t for t in (models,seeds,arms))
    src=c.pins([Path(__file__),Path(act.__file__),act.DOC,Path(base.__file__),Path(agent.__file__),
           agent.DOC,Path(route.__file__),route.DOC,route.OUT,Path(st.__file__),Path(p.__file__)])
    groups=route.checked();cache={};fits=[];bills={};bins={g:{} for g in ("A","Natural")}
    pairs=[(a,b) for a in act.ARMS for b in ("T","Named","Matched","Uniform","Mixed") if a!=b and (a!="T" or b!="Uniform")]
    pairs+=[("Cross","Aligned"),("Strong","Weak"),("Switch","I"),("Reverse","I"),("Both","I")]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        parent=st.check(1059,m,s,"Matched",src)
        obs={a:st.check(study(a),m,s,a,src) for a in arms}
        bills[m+"_"+s]=verify(m,s,obs,parent)
        for group,b in bins.items():
            labels={}
            for a,z in obs.items():
                data=z["panels"][group]
                assert cache.setdefault(group,data["linked"])==data["linked"]
                labels[a]=base.features(data,group)
            for k,t in base.compare(labels,pairs).items():b.setdefault(k,[]).append(t)
    report=base.analyze(bins,groups,cache)
    st.export(st.RESULTS/"1060"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
              arms=arms,bills=bills,report=report))
if __name__=="__main__":main(*sys.argv[1:])
