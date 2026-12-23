"""Estimate transfer through joint exposure, the mean teacher difference and its placement."""
import sys,os,itertools,sqlite3
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import peer1052 as peer
import report1030 as prior
from report1030 import p,st,data
from peer1052 import c,hx
def verify(h,m,s,arms,src):
    tables={t:st.check(1010,h,"94301",t,src)["table"] for t in "TI"}
    # Recover order of mutually successful episode pairs exactly as in 1010.
    b=peer.p.benchmark("94301")
    order=sorted(range(len(b["wave2"])),key=lambda i:hx(["944order",94301,"shared",b["wave2"][i]["key"]]))
    valid=[j for j in order if all(sum(tables[t]["grades"][j]) for t in "TI")]
    votes=[[tables[t]["grades"][j] for t in "TI"] for j in valid]
    keys=[b["wave2"][j]["key"] for j in valid]
    assert len(votes)==len(set(keys))>0
    prior0=st.check(943,m,s,"B",src)
    common={};vals={};bills={}
    for a in arms:
        arm=h+"_"+a
        z=st.check(1052,m,s,arm,src)
        assert (z["model"],z["seed"],z["arm"])==(m,s,arm)
        d=z["details"];bill=z["cost"]
        assert all(d["collect"][t]["table"]==hx(tables[t]) for t in "TI")
        assert d["keys"]==hx(keys) and d["responses"]==hx(votes) and d["n"]==len(votes)
        for k in ("collect","n","common","targets","keys","responses","eval_hash","version","mean","delta_hash","changed"):
            assert common.setdefault(k,d[k])==d[k]
        weights,stats=peer.allocations(votes,a)
        assert all(d[k]==v for k,v in stats.items())
        assert bill["n"]==4*len(keys) and abs(bill["mass"]-len(keys))<1.e-8
        assert bill["steps"]==(len(keys)+3)//4 and bill["nonzero"]==stats["positive"]
        for k in ("n","inp","out","steps"):assert common.setdefault("bill_"+k,bill[k])==bill[k]
        for k in ("padded","inputs"):assert common.setdefault(k,z[k])==z[k]
        if a=="Flat" or a[:-1] in ("Joint","Level","Place"):
            assert d["positive"]==bill["n"] and F(d["minimum"])>0
            assert d["weighted"]==[str(F(bill[k],4)) for k in ("inp","out")]
            assert common.setdefault("token_mass",d["weighted"])==d["weighted"]
        if a.startswith(("Ind","Log")):assert common.setdefault("matched"+a[-1],d["weighted"])==d["weighted"]
        bills[a]=dict(**d,bill=bill,padded=z["padded"],seconds=z["seconds"],train=z["prep_train_s"],peak=z["peak"])
        vals[a]=prior.features(z,"One_Block")
    for s0 in "TI":
        if "Joint"+s0 in bills and "Level"+s0 in bills:
            assert bills["Joint"+s0]["distribution"]==bills["Level"+s0]["distribution"]
    if "PlaceI" in bills and "PlaceT" in bills:
        assert bills["PlaceI"]["distribution"]==bills["PlaceT"]["distribution"]
    return vals,bills
def contrast(vals):
    for g in peer.GROUPS:
        if g+"I" in vals and g+"T" in vals:
            x=vals[g+"I"];t=vals[g+"T"]
            v=vals[g]={k:y-t[k] for k,y in x.items()}
            v["X_vs_retry"]=x["X"]-t["X_retry"]
            v["X_vs_filter"]=x["X"]-t["F"]
    for a,b in (("Joint","Level"),("Log","Ind"),("Joint","Log"),("Joint","Place")):
        if a in vals and b in vals:vals[a+"-"+b]={k:v-vals[b][k] for k,v in vals[a].items()}
    if "Joint-Level" in vals and "Place" in vals:
        vals["Joint-Level-Place"]={k:v-vals["Place"][k] for k,v in vals["Joint-Level"].items() if not k.startswith("X_vs")}
    if "Flat" in vals:
        for a in peer.ARMS:
            if a!="Flat" and a in vals:vals[a+"-Flat"]={k:v-vals["Flat"][k] for k,v in vals[a].items()}
    return vals
def main(tag,mm,ss,aa):
    pairs=[tuple(t.split("/")) for t in mm.split(",")]
    seeds=ss.split(",");arms=aa.split(",")
    assert all(len(set(x))==len(x) and x for x in (pairs,seeds,arms))
    assert set(arms)<=set(peer.ARMS)
    src=c.pins([Path(__file__),Path(peer.__file__),peer.DOC,peer.origin.DOC,Path(peer.origin.__file__),
                Path(peer.w10.__file__),Path(prior.__file__),Path(st.__file__),Path(p.__file__),data.OUT/"checked.json"])
    xs=peer.p.benchmark("94301")["dev_eval"];clusters=[x["dialogue"] for x in xs]
    assert len(xs)==730 and len(set(clusters))==320
    fits=[];bills={};bins={}
    for (h,m),s in itertools.product(pairs,seeds):
        fits.append([h,m,s])
        t,bill=verify(h,m,s,arms,src);bills[h+"_"+m+"_"+s]=bill
        for name,u in contrast(t).items():bins.setdefault(name,[]).append(u)
    report={}
    for name,rows in bins.items():
        y=p.combine(rows)
        core={k:v for k,v in y.items() if k in ("X","C","D","F","E","XCD","X_retry","alignedX")}
        summary=report[name]={q:p.batch(clusters,mask,y if q=="all" else core,seed=10522026)
                     for q,mask in p.masks(xs).items() if q in ("all","novel") and mask.any()}
        print(name,{k:round(summary["all"]["levels"][k]["mean"],2) for k in ("X","C","D","alignedX")},flush=True)
    st.export(st.RESULTS/"1052"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
              arms=arms,bills=bills,report=report))
if __name__=="__main__":main(*sys.argv[1:])

