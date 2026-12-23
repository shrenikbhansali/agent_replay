"""Evaluate the frozen interaction-gradient forecasts for matched demonstrations."""
from pathlib import Path
from itertools import combinations
import sys,os
import numpy as np
import align1150 as a
from align1150 import c,ROOT,hx,st,sha,read
HERE=Path(__file__).resolve()
PRED=c.P/"1108/all.json"
GEO=c.P/"1107/granite.json"
SAMPLE=c.P/"1107/sample.json"
DIA=c.P/"1132/panel.json"
TARGETS=("otherX","X","validX","legal_error","alignedX","parsedX","other_goldX")

def compare(ds,y):
    # y positive for a better first option and ds positive for selecting the first.
    assert ds.shape==y.shape and y.ndim==2
    assert np.all(np.isfinite(ds)) and np.all(np.isfinite(y))
    signs=np.sign(ds)*np.sign(y)
    good=signs>0;ties=signs==0
    v=np.sign(ds)*y*.5
    return dict(n=int(y.size),wins=int(good.sum()),ties=int(ties.sum()),losses=int((signs<0).sum()),
       concordance=float((good+.5*ties).mean()),improvement=float(v.mean()),ceiling=float(np.abs(y).mean()*.5),
       by_fit=st.rounded((good+.5*ties).mean(1)),by_step=st.rounded(v.mean(0)),gain_by_fit=st.rounded(v.mean(1)))
def dialogue(pred,plan,z):
    rows=[plan["J%02d"%j] for j in z["steps"]]
    assert len(rows)==14 and plan==z["selection"] and z["students"]==list(a.MODELS)
    raw={}
    for score in a.NAMES:
        values=[]
        for m in a.MODELS:
            table=pred[m]["scores"]["D"]["scores"]
            values.append([table[str(step["Large"])][score]-table[str(step["Small"])][score] for step in rows])
        raw[score]=np.asarray(values)
    assert np.all(raw["Shared"]>0)
    results={}
    for filter0 in ("all","other_service"):
        comp=z["report"][filter0]["Small-Large"]
        metrics={}
        # For ranking and choice use the same denominator for both candidates.
        for k in TARGETS:
            gain=1 if k in ("otherX","legal_error","other_goldX") else -1
            diff=np.asarray(comp[k]["individual"],float)*gain
            assert diff.shape==(3,14)
            metrics[k]={key:compare(ds,diff) for key,ds in raw.items()}
            assert np.isclose(metrics[k]["Shared"]["improvement"]*2,comp[k]["mean"]*gain,atol=.00001)
        results[filter0]=metrics
    t=results["all"]["otherX"]
    reached=t["Dot"]["concordance"]>=.65 and t["Dot"]["concordance"]>=t["Shared"]["concordance"]+.05
    return dict(directions={k:np.sign(v).astype(int).tolist() for k,v in raw.items()},report=results,criterion=reached)
def trial(rows,coefs,scores,within):
    y={k:np.array([r["metrics"][k] for r in rows]) for k in ("copy_X","pixel_all","pixel_X","valid")}
    steps=np.array([v["case"]["step"] for v in rows])
    ids=[v["case"]["index"] for v in rows]
    assert 107 not in ids
    pairs=[(i,j) for i,j in combinations(range(len(rows)),2) if not within or steps[i]==steps[j]]
    i,j=np.array(pairs).T
    assert len(i)==(311 if within else 276)
    groups=[np.flatnonzero(steps==h) for h in sorted(set(steps))] if within else [np.arange(len(rows))]
    groups=[g for g in groups if len(g)>1]
    assert len(groups)==(62 if within else 1)
    pred={k:np.array([scores[str(h)][k] for h in ids]) for k in a.NAMES}
    pred.update({k:np.array([coefs[str(h)][k] for h in ids]) for k in ("X3","Loss","Early","first3","margin3")})
    out={}
    for key,truth in y.items():
        sign=-1 if key=="copy_X" else 1
        diff=sign*(truth[i]-truth[j])
        summary={}
        uniform=float(np.mean([truth[g].mean() for g in groups]))
        for name,score in pred.items():
            w=(score[i]-score[j])
            result=compare(w[None,:],diff[None,:])
            # Same tie rule as 1135 in a multi-option step.
            picks=[min(g,key=lambda t:(-score[t],ids[t])) for g in groups]
            choice=float(truth[picks].mean())
            summary[name]=dict(concordance=result["concordance"],ties=result["ties"],choice=choice,
                  gain=sign*(choice-uniform))
        out[key]=dict(n=len(i),steps=len(groups),uniform=uniform,scores=summary,
            best=float(sign*np.mean([(sign*truth[g]).max() for g in groups])))
    return out
def maps(pred,full,sample,probe):
    assert full["results"]["gr8"]["records"][:24]==sample["results"]["gr8"]["records"]
    results={}
    for m in a.MODELS:
        vals=pred[m]["scores"]["G"]["scores"]
        coef=probe["values"][m]["coef"]
        u=sample["results"][m]
        table=trial(u["records"],coef,vals,False)
        for t in ("pixel_all","copy_X"):
            for k in ("X3","Loss","Early","first3","margin3"):
                assert np.isclose(table[t]["scores"][k]["concordance"],u["sampleForecast"][t]["all"]["scores"][k]["concordance"])
        results[m]=table
        if m=="gr8":
            source=full["results"][m]
            grand=trial(source["records"],coef,vals,True)
            for t in ("pixel_all","copy_X"):
                for k in ("X3","Loss","Early","first3","margin3"):
                    assert np.isclose(grand[t]["scores"][k]["concordance"],source["forecast"][t]["within"]["scores"][k]["concordance"])
    return dict(census=grand,sample=results)

def data(extra):
    pins=c.pins([HERE,a.HERE,a.DOC,a.LOCK,a.PRIOR,a.TASK,Path(st.__file__),*extra])
    for path in [a.LOCK,*extra]:
        for key,val in read(path)["pins"].items():
            assert pins.setdefault(key,val)==val
    assert all(sha(ROOT/k)==v for k,v in pins.items())
    y=read(a.LOCK)
    assert y["plan"]==read(a.TASK)["plan"] and set(y["values"])==set(a.MODELS)
    for m in a.MODELS:
        v=y["values"][m]
        cert=read(c.dest(1150,m,a.SEED,a.ARM)/"checked.json")
        assert y["jobs"][m]==[cert["gpu"],cert["cpu"]]
        assert v==st.check(1150,m,a.SEED,a.ARM,pins)
    return y,pins
def analyze(what):
    assert what in ("maps","dialogue")
    y,pins=data([GEO,SAMPLE,PRED] if what=="maps" else [DIA])
    if what=="maps":
        result=maps(y["values"],read(GEO),read(SAMPLE),read(PRED))
    else:
        assert a.LOCK.stat().st_mtime_ns<DIA.stat().st_mtime_ns
        result=dialogue(y["values"],y["plan"],read(DIA))
    st.export(c.P/"1150"/(what+".json"),dict(job=os.environ["SLURM_JOB_ID"],lock=y["job"],
              pins=pins,models=list(a.MODELS),**result))
def test():
    x=np.array([[1,-1,-2,2],[3,4,0,1]])
    y=np.array([[4,-3,1,0],[3,2,-1,-1]])
    z=compare(x,y)
    assert z["wins"]==4 and z["losses"]==2 and z["ties"]==2
    assert np.isclose(z["improvement"],(4+3-1+0+3+2+0-1)/16)
    source=read(GEO);pilot=read(SAMPLE);coef=read(PRED)
    fake={m:dict(scores=dict(G=dict(scores={str(k):{s:0. for s in a.NAMES} for k in range(256)}))) for m in a.MODELS}
    out=maps(fake,source,pilot,coef)
    assert out["census"]["pixel_all"]["scores"]["Dot"]["concordance"]==.5
    plan=read(a.TASK)["plan"]
    examples={}
    for m in a.MODELS:
        table={}
        for d0 in plan.values():
            for h,s in (("Large",1),("Small",0)):table[str(d0[h])]={t:s for t in a.NAMES}
        examples[m]=dict(scores=dict(D=dict(scores=table)))
    block={k:dict(individual=np.ones((3,14)),mean=1.) for k in TARGETS}
    obj=dict(steps=sorted(v["step"] for v in plan.values()),selection=plan,students=list(a.MODELS),
             report={k:{"Small-Large":block} for k in ("all","other_service")})
    ret=dialogue(examples,plan,obj)["report"]["all"]
    assert ret["otherX"]["Dot"]["wins"]==42 and ret["X"]["Dot"]["losses"]==42
    print("pair and direction checks passed")
if __name__=="__main__":
    if sys.argv[1]=="test":test()
    else:analyze(sys.argv[1])
