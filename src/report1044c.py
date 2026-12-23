"""Addressed record training. Compare success and false carry on the same case pairs."""
import itertools,os,sys
from pathlib import Path
import numpy as np
import accept1044b as learner
import report1043 as base
from report1043 import agent,st,stat,d
def compare(arms):
    pairs=[("I","T"),("Switch","T"),("Uniform","T"),("Cross","Aligned"),("Cross","Uniform"),
           ("I","Uniform"),("Aligned","T"),("Cross","T"),("Uniform","Isolate"),("T","Isolate"),("I","Isolate"),
           ("Switch","I"),("I","Aligned"),("I","Cross")]
    pairs+=[(a,"B") for a in arms if a!="B"]
    return [(a,b) for a,b in pairs if a in arms and b in arms]
def check(obs):
    bills={};same={}
    for arm,z in obs.items():
        assert z["arm"]==arm
        if arm=="B":continue
        info=z["details"];bill=z["cost"]
        for key in ("practice","eval","collect","credit"):
            assert same.setdefault(key,info[key])==info[key]
        assert abs(info["collect"]["n"]-bill["mass"])<1e-9
        assert bill["steps"]==(info["collect"]["covered"]+3)//4
        if arm!="Isolate":
            assert same.setdefault("common",info["common"])==info["common"]
            check=[bill[k] for k in ("n","inp","out","steps")]+[z["padded"]]
            assert same.setdefault("actual",check)==check
            assert sum(info["exposure"])==12*info["collect"]["n"]
            side='original' if arm in ('T','Switch','I') else 'balanced'
            assert same.setdefault(side,info['weighted_token_hash'])==info['weighted_token_hash']
            if arm in ("T","Switch","I"):
                x=np.asarray(info["exposure"]).reshape(2,2)
                for i in range(2):assert same.setdefault(i,x.sum(i).tolist())==x.sum(i).tolist()
            if arm in ("T","Switch"):assert same.setdefault("switch",bill["nonzero"])==bill["nonzero"]
            if arm in ("Aligned","Cross"):assert same.setdefault("swap",bill["nonzero"])==bill["nonzero"]
        if "B" in obs:
            parent=obs["B"]
            assert all(parent["details"][k]==v for k,v in info["eval"].items())
            freq=base.selection(parent["panels"]["practice"])[0]
            pat=info["collect"]["patterns"]
            assert "0000" not in pat
            assert info["collect"]["n"]==freq["approvals"]==sum(k.count("1")*v for k,v in pat.items())
            assert info["collect"]["covered"]==freq["covered"]==sum(pat.values())
            assert freq["patterns"].get("0000",0)+sum(pat.values())==744
            assert pat=={k:v for k,v in freq["patterns"].items() if k!="0000"}
        bills[arm]=dict(**info,cost=bill,padded=z["padded"],seconds=z["seconds"],train=z["prep_train_s"],peak=z["peak"])
    return bills
def main(tag,mm,ss,aa):
    models,seeds,arms=[x.split(",") for x in (mm,ss,aa)]
    assert all(q and len(q)==len(set(q)) for q in (models,seeds,arms))
    assert all(q in learner.ARMS or q=="B" for q in arms)
    pairs=compare(arms)
    pins={**d.pins(),**agent.c.pins([Path(__file__),Path(base.__file__),Path(learner.__file__),learner.DOC,learner.ROOT/'notes/1044_token_check.md',Path(agent.__file__),
                                   Path(st.__file__),Path(stat.__file__),d.MANIFEST])}
    docs=d.checked()
    xs={k:docs[k] for k in ("Natural","A")}
    xs["pooled"]=xs["Natural"]+xs["A"]
    assert sum(bool(d.eligible(r["x"],r["y"])) for r in xs["pooled"])==661
    bins={k:{} for k in xs}
    fits=[];bills={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        obs={a:st.check(1043 if a=="B" else 1044,m,s,a,pins) for a in arms}
        bills[m+"_"+s]=check(obs)
        by={}
        for k,x in xs.items():
            if k=="pooled":
                y={a:{h:np.r_[v,by["A"][a][h]] for h,v in by["Natural"][a].items()} for a in arms}
            else:y={a:base.extract(z["panels"][k],x) for a,z in obs.items()}
            by[k]=y
            for a,b in pairs:y[a+"-"+b]={h:v-y[b][h] for h,v in y[a].items()}
            for a,v in y.items():bins[k].setdefault(a,[]).append(v)
    result={k:base.report(bins[k],x,10442026) for k,x in xs.items()}
    st.export(st.RESULTS/"1044"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,fits=fits,arms=arms,
                  bills=bills,report=result))
if __name__=="__main__":main(*sys.argv[1:])


