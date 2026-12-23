"""Equalize physical exposure while changing supervision on weak-only GetMap calls."""
import os,sys,itertools,sqlite3
from pathlib import Path
import pollution1070b as w
import report1066 as b
from report1066 import c,st,d,hx,sha
def verify(prior,known,obs,m,s):
    levels={v:b.evidence(prior["panels"]["practice"],v) for v in ("exact","weak")}
    bad=levels["weak"]["approved"]-levels["exact"]["approved"]
    assert bad>0
    reference={};bills={}
    for a,z in obs.items():
        assert (z["model"],z["seed"],z["arm"])==(m,s,a)
        v=z["details"];cost=z["cost"]
        for t in ("table","counts","evaluations","items","synth","donors","questions","rows"):
            assert reference.setdefault(t,v[t])==v[t]
        assert v["evaluations"]=={k:prior["design"][k] for k in w.PANEL}
        for key,q in levels.items():
            assert v["counts"][key]==q["approved"] and v["table"][key]==q["bits"]
        for key in ("steps","inp","out","n"):
            assert reference.setdefault(key,cost[key])==cost[key]
        assert reference.setdefault("padded",z["padded"])==z["padded"]
        if a in ("Bad","Gold","Observed"):
            for f in ("in_tokens","active_inputs"):
                assert reference.setdefault(f,v[f])==v[f]
        assert v["questions"]==levels["weak"]["questions"]
        assert len(v["items"])==bad==len(v["synth"])+v["donors"].get("same_client",0)
        assert cost["n"]==v["counts"]["exact"]+3*bad
        assert cost["nonzero"]==cost["mass"]==v["counts"]["exact" if a=="Omit" else "weak"]
        bills[a]={k:z[k] for k in ("details","cost","peak","padded","seconds","train","calls")}
    for a,key in (("Weak","weak"),("Strong","exact")):
        assert known[a]["cost"]["mass"]==levels[key]["approved"]
        assert known[a]["details"]["table"]==reference["table"]
    return bills
def main(tag,mm,ss,aa):
    models,seeds,arms=[t.split(",") for t in (mm,ss,aa)]
    assert all(t and len(t)==len(set(t)) for t in (models,seeds,arms))
    assert set(arms)<=set(w.ARMS) and "Bad" in arms
    groups,ref=d.checked()
    src={**b.pins(),**c.pins([Path(__file__),w.HERE,w.DOC,w.old.HERE,w.old.DOC,w.ROOT/"notes/1070_check.md"])}
    pairs=[(x,y) for x,y in (("Gold","Bad"),("Gold","Repeat"),("Gold","Omit"),("Repeat","Omit"),("Bad","Omit"),
         ("Observed","Bad"),("Observed","Repeat"),("Gold","Observed"),("Bad","Weak"),("Omit","Strong"),("Strong","Weak")) 
         if x in arms+["Strong"] and y in arms+["Strong","Weak"]]
    fits=[];bills={};bins={}
    for m,s in itertools.product(models,seeds):
        prior=b.load(1066,m,s,"Matched",src)
        known={gate:b.load(1067,m,s,gate+"_T",src) for gate in ("Weak","Strong")}
        obs={a:b.load(1070,m,s,a,src) for a in arms}
        fits.append([m,s])
        bills[m+"_"+s]=verify(prior,known,obs,m,s)
        b.evaluate({**obs,**known},bins,pairs)
        print(m,s,arms,flush=True)
    report=b.summaries(groups,bins)
    st.export(st.RESULTS/"1070"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,bills=bills,report=report))
if __name__=="__main__":main(*sys.argv[1:])
