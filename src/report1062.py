"""Number and type of actual successful pairs moved per fitted agent. Fixed learner inference."""
import sys,os,sqlite3,itertools
from pathlib import Path
import numpy as np
import dose1062 as d
import report1060 as base
from report1060 import st,p,route,c,agent,act
def check(m,s,arms,prior,tables):
    old={a:z for a,z in tables.items() if a in act.ARMS}
    assert "T" in old
    bill=base.verify(m,s,old,prior)
    n=bill["source"]["patterns"]["1001"]
    total=bill["source"]["n"]
    initial=sum(bill["source"]["by_cell"][1:3])
    identity={}
    for a,obs in tables.items():
        if a in act.ARMS:continue
        level,salt=d.split(a)
        assert (m,s,a)==(obs["model"],obs["seed"],obs["arm"])
        j=obs["details"];cost=obs["cost"];ref=old["T"]["details"]
        for key in ("table","approved","requests","physical","positions","answers","evaluation","weighted"):
            assert ref[key]==j[key]
        for key in ("inp","out","n","steps","mass"):assert old["T"]["cost"][key]==cost[key]
        assert obs["padded"]==old["T"]["padded"]
        if level not in d.SOFT:assert cost["nonzero"]==total and ref["hist"]==j["hist"]
        plan=j["plan"];amount=plan["sum8"]
        assert n==plan["eligible"] and initial==plan["start"] and plan["half"]==n//2
        assert 0<=amount<=8*n and j["changed"]==2*plan["n"]
        assert abs(j["cross"]-(initial+amount/4)/total)<1e-9
        assert identity.setdefault("base",j["reference"])==j["reference"]
        assert identity.setdefault(("salt",salt),plan["rank"])==plan["rank"]
        carry,other,one=plan["retained"]
        assert carry+other==n and 0<=one<=other
        budget=min(carry,other,n//2);assert budget==plan["budget"]
        want={"Eighth":n//8,"Quarter":n//4,"Half":n//2,"Three":3*n//4,
              "Balance":min(range(n+1),key=lambda i:abs(2*(initial+2*i)-total))}
        want.update(dict.fromkeys(("Carry","Other","Random"),budget))
        if level.startswith("N"):want[level]=min(n,int(level[1:]))
        if level in d.SOFT:
            assert plan["n"]==n
            assert amount=={"Low":n,"High":7*n,"Within":4*n,"Split":7*(n//2)+(n-n//2)}[level]
        else:assert amount==8*plan["n"]==8*want[level]
        if level=="Carry":assert plan["carry"]==budget
        if level=="Other":assert plan["carry"]==0
        bill[a]=dict(seconds=obs["seconds"],peak=obs["peak"],cost=cost,padded=obs["padded"],
                     train=obs["train"],details=j)
    return bill
def main(tag,mm,ss,aa):
    models,seeds,arms=[t.split(",") for t in (mm,ss,aa)]
    assert all(len(t)==len(set(t)) and t for t in (models,seeds,arms))
    assert "T" in arms and set(arms)<=set(act.ARMS+d.ARMS)
    src=c.pins([Path(__file__),Path(d.__file__),d.DOC,Path(act.__file__),act.DOC,
          Path(base.__file__),Path(base.base.__file__),Path(agent.__file__),agent.DOC,Path(route.__file__),
          route.DOC,route.OUT,Path(st.__file__),Path(p.__file__)])
    fits=[];bills={};cache={};groups=route.checked();bins={k:{} for k in ("A","Natural")}
    pairs=[(a,"T") for a in arms if a!="T"]
    pairs+=[(a,b) for a,b in (("Half","I"),("Half","Uniform"),("Half","Switch"),("Within","Half"),
             ("Within","I"),("Within","Split"),("High","Low"),("Carry","Other"),("Carry","Random"),("Other","Random"))
           if a in arms and b in arms]
    for m,s in itertools.product(models,seeds):
        prior=st.check(1059,m,s,"Matched",src)
        obs={a:st.check(1060 if a in act.ARMS else 1062,m,s,a,src) for a in arms}
        fits.append([m,s]);bills[m+"_"+s]=check(m,s,arms,prior,obs)
        for group,panel in bins.items():
            vals={}
            for a,z in obs.items():
                info=z["panels"][group];assert cache.setdefault(group,info["linked"])==info["linked"]
                vals[a]=base.base.features(info,group)
            for a,h in base.base.compare(vals,pairs).items():panel.setdefault(a,[]).append(h)
    report=base.base.analyze(bins,groups,cache)
    st.export(st.RESULTS/"1062"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
            arms=arms,bills=bills,report=report))
if __name__=="__main__":main(*sys.argv[1:])

