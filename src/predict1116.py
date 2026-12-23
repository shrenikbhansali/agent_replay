"""New-order and new-learner checks of the delayed BA score chosen in Study 1103."""
import sys,os,itertools,sqlite3,math
import numpy as np
from collections import Counter
from pathlib import Path
import choices1101 as g
from choices1101 import st,f,t,c,read,hx,sha,RESULTS,ROOT,rep
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1116_pre.md"
ERR=ROOT/"notes/1116_check.md"
TEST={"reverse":(["gr8","phi14"],"Reverse"),"others":(["olmo13","o37","olmo7","ms24","o332"],"Original")}
ALTS={"X","BA","AB","All","LL","X3","BA3","AB3","All3","LL3","Rate","Recent","Scaled","Loss","Count"}
MODE=["B"+format(1<<(4-i),"05b") for i in range(5)]
def source():
    return c.pins([HERE,DOC,ERR,f.HERE,f.DOC,t.HERE,t.DOC,rep.HERE,g.HERE,Path(st.__file__),
           RESULTS/"1103/choices.json",ROOT/"notes/1101_grid_pre.md"])
def lock(tag,kind):
    mm,order=TEST[kind];s=t.SEED;src=source()
    vals={}
    for m in mm:
        z=st.check(1103,m,s,order,src)
        proof=read(c.dest(1103,m,s,order)/"checked.json")
        path=c.folder(1103,m,s,order,proof["gpu"])
        seal=read(path/"sealed.json")
        assert sha(path/"sealed.json")==proof["sealed"] and seal["hashes"]==f.assets(path)
        assert z["design"]==seal["info"] and seal["sig"]==f.reference(m,s,order)[3]
        assert z["model"]==m and z["order"]==order and z["seed"]==s
        coef=f.effects(read(path/"scores.json"),seal["info"])
        assert set(coef)==ALTS and z["forecasts"]==f.forecast(coef)
        assert z["coefficients"]==coef and all(len(v)==5 for v in coef.values())
        assert [i for i,j in z["design"]["pairs"]]==list(t.TIES)
        assert [j for i,j in z["design"]["pairs"]]==([55,60,10,13,30] if order=="Reverse" else [8,3,53,50,33])
        vals[m]=z
        src.update(seal["sig"]["files"]);src.update(seal["hashes"]);src.update(c.pins([path/"sealed.json"]))
        print(m,z["max_abs"],coef["BA3"],flush=True)
    st.export(RESULTS/"1116"/(tag+".json"),dict(pins=src,job=os.environ["SLURM_JOB_ID"],kind=kind,models=mm,values=vals))
def short(y,coef):
    x=np.array(list(itertools.permutations(coef)),float)
    a,b=np.triu_indices(5,k=1)
    wins=g.sign(x[:,a]-x[:,b])*g.sign(y[a]-y[b])
    pick=g.sign(x[0]-x[0].max())==0
    yhat=float(y[pick].mean());regret=float(y.max()-yhat)
    return dict(**g.count(wins[0]),value=yhat,best=float(y.max()),uniform=float(y.mean()),mean_regret=regret,
         chosen=[m for m,r in zip(MODE,pick) if r]),wins.sum(-1).astype(int)
def permutation(vectors):
    tail=Counter({0:1})
    obs=0
    for seq in vectors:
        obs+=int(seq[0]);counts=Counter(map(int,seq));alt=Counter()
        for i,ci in counts.items():
            for j,cj in tail.items():alt[i+j]+=ci*cj
        tail=alt
    assert sum(tail.values())==120**len(vectors)
    return dict(at_least=sum(n for k,n in tail.items() if k>=obs),permutations=sum(tail.values())),obs
def main(tag,locktag,res):
    forecast=RESULTS/"1116"/(locktag+".json");outcome=RESULTS/"1101"/(res+".json")
    z=read(forecast);u=read(outcome)
    src=source()
    assert all(z["pins"][k]==v for k,v in src.items())
    src.update(c.pins([forecast,outcome]));src.update(z["pins"]);src.update(u["pins"])
    assert all(sha(ROOT/h)==v for h,v in src.items())
    kind=z["kind"];mm,order=TEST[kind];grid=kind=="reverse"
    assert mm==z["models"] and u["fits"]==[[m,order] for m in mm]
    assert u["arms"]==(["Last",*t.MODES[5:],"First"] if grid else ["First","Last",*MODE])
    audit={};results={};null={};pooled={}
    for j,m in enumerate(mm):
        pred=z["values"][m];check=u["audits"][m+"_"+order]
        assert check["fixed"]["initial"]==pred["initial"]
        assert all(v["locations"]==pred["design"]["pairs"] for v in check["arms"].values())
        assert check["arms"]["Last"]["steps"]==pred["design"]["base"]
        assert check["arms"]["First"]["steps"]==pred["design"]["changes"]
        data={};results[m]={}
        for key in ("pixel_all","pixel_all16","pixel_X","pixel_M","pixel_AB","pixel_BA","copy_X","valid","other_pixel_X"):
            vs=np.array([u["report"][k]["levels"][key]["by_fit"][j] for k in u["arms"]])
            if grid:
                data[key]=g.analyze(vs)
                for i,d0 in data[key]["edits"].items():
                    assert abs(d0["mean"]-u["report"]["Effect"+i]["levels"][key]["by_fit"][j])<1e-5
            else:data[key]=dict(all_ba=vs[0],all_bb=vs[1],scores=vs[2:].tolist(),effects=(vs[2:]-vs[1]).tolist())
        audit[m]=data;y=np.array(data["pixel_all"]["scores"])
        for name,coef in pred["coefficients"].items():
            info,v=g.rank(y,coef,pred["forecasts"][name]) if grid else short(y,coef)
            null.setdefault(name,[]).append(v);results[m][name]=info
        print(m,results[m]["BA3"]["concordance"],flush=True)
    for name,seq in null.items():
        counts,observed=permutation(seq)
        totals={field:sum(x[name][field] for x in results.values()) for field in ("win","loss","tie")}
        n=sum(totals.values())
        assert n==len(mm)*(110 if grid else 10) and totals["win"]-totals["loss"]==observed
        pooled[name]=dict(**totals,**counts,concordance=(1+observed/n)*.5,
                mean_regret=float(np.mean([x[name]["mean_regret"] for x in results.values()])))
    primary=pooled["BA3"]["concordance"]
    advantage=primary-max(pooled[name]["concordance"] for name in ("Rate","Recent"))
    st.export(RESULTS/"1116"/(tag+".json"),dict(pins=src,job=os.environ["SLURM_JOB_ID"],kind=kind,models=mm,
        grid=audit,results=results,pooled=pooled,primary=dict(concordance=primary,advantage=advantage,
        passed=bool(primary>=.65-1e-12 and advantage>=.05-1e-12))))
def test():
    g.test()
    y=np.arange(5)
    assert short(y,y)[0]["concordance"]==1.
    assert short(y,-y)[0]["concordance"]==0.
    counts,obs=permutation([short(y,y)[1]]*5)
    assert counts["at_least"]==1 and obs==50
    hist=read(RESULTS/"1103/locked.json");vals=read(RESULTS/"1103/choices.json")
    samples=[]
    for m in TEST["reverse"][0]:
        y=np.asarray(vals["grid"][m]["pixel_all"]["scores"])
        d=hist["values"][m]
        auc,perm=g.rank(y,d["coefficients"]["BA3"],d["forecasts"]["BA3"])
        assert auc==vals["results"][m]["BA3"]
        samples.append(perm)
    cnt,_=permutation(samples)
    assert cnt==dict(at_least=6,permutations=14400)
    print("passed",flush=True)
if __name__=="__main__":{"lock":lock,"test":test,"main":main}[sys.argv[1]](*sys.argv[2:])
