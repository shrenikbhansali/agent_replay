"""Score frozen forecasts. Assert prediction Slurm IDs precede both treatment submissions."""
import sys,os,itertools,math,json
from pathlib import Path
import numpy as np
import forecast1051b as pred
from forecast1051b import ROOT,OUT,FORECAST,st,c,sha,read,FUTURE

def proof(m,s,job):
    records=[]
    for path in (ROOT/"jobs").glob("cx*.json"):
        for row in read(path):
            if row[3][:4]!=["src/exchange1030.py","run",m,s] or row[3][4] not in ("One_Block","One_Replay"):continue
            receipt=ROOT/"logs/checkin1"/path.stem/"receipts.jsonl"
            lines=[json.loads(t) for t in receipt.read_text().splitlines()]
            assert row in lines[0]["manifest"] and read(path)==lines[0]["manifest"]
            assert lines[0]["files"]["src/exchange1030.py"]==sha(ROOT/"src/exchange1030.py")
            hit=[lines[j+1]["accepted"] for j,z in enumerate(lines) if z.get("request",[])[-5:]==row[3] and "accepted" in lines[j+1]]
            assert hit and min(int(v) for v in hit)>int(job)
            records.append((row[3][4],hit,path,receipt))
    assert {t[0] for t in records}=={"One_Block","One_Replay"}
    return [v for a,hits,p,r in records for v in hits],[v for a,hits,p,r in records for v in (p,r)]
def diagnostic(y,estimate):
    delta=estimate-y
    n=len(y)
    sign=np.sign(y)
    choice=np.where(estimate>0,y,0.)
    concord=[];pairs=0
    for i,j in itertools.combinations(range(n),2):
        if abs(y[i]-y[j])<1.e-10:continue
        pairs+=1
        if abs(estimate[i]-estimate[j])<1.e-10:concord.append(.5)
        else:concord.append(float((y[i]-y[j])*(estimate[i]-estimate[j])>0))
    return dict(n=n,mean_error=st.rounded(delta.mean()),mae=st.rounded(np.abs(delta).mean()),
         rmse=st.rounded(np.sqrt(np.mean(delta**2))),pred=st.rounded(estimate),errors=st.rounded(delta),
         signs=int(np.sum(np.sign(estimate)==sign)),decisions=int(np.sum(estimate>0)),
         ranking=st.rounded(np.mean(concord)) if pairs else None,pair_count=pairs,
         improvement=st.rounded(choice.mean()),regret=st.rounded((np.maximum(y,0)-choice).mean()))
def main(tag,mm,ss):
    models=mm.split(",");seeds=ss.split(",")
    assert all(len(q)==len(set(q)) and q for q in (models,seeds))
    requested=[(m,s) for m,s in itertools.product(models,seeds) if (m,s) in FUTURE]
    assert requested and set(models)=={m for m,s in requested} and set(seeds)=={s for m,s in requested}
    src={**pred.pins(),**c.pins([Path(__file__)])}
    cal,apply=pred.calibrate(src)
    actual=[];entries=[];evidence={};within=[]
    for m,s in requested:
        doc=FORECAST/f"{m}_{s}.json";d=read(doc)
        assert (m,s)==(d["model"],d["seed"]) and json.loads(json.dumps(cal))==d["calibration"]
        assert all(sha(ROOT/t)==h for t,h in d["pins"].items())
        values,obs,jobs=pred.observed(m,s,src)
        assert d["rates"]==obs["rates"] and d["predictions"]==apply(m,obs)
        accepted,paths=proof(m,s,d["job"])
        assert set(jobs)<=set(accepted) and min(int(v) for v in jobs)>int(d["job"])
        src.update(c.pins([doc,*paths]))
        evidence[m+"_"+s]=dict(forecast=d["job"],jobs=jobs,rates=d["rates"])
        actual.append(values);entries.append(d["predictions"])
        before,_,_=pred.observed(m,"94301",src)
        within.append(before)
    results={}
    for endpoint in actual[0]:
        y=np.array([t[endpoint] for t in actual]);start=np.array([b[endpoint] for b in within])
        forecasts={k:np.array([d[k][endpoint] for d in entries]) for k in entries[0]}
        results[endpoint]=dict(history1=st.rounded(start),target=st.rounded(y),change=st.rounded(y-start),
                     mean=st.rounded(y.mean()),methods={k:diagnostic(y,x) for k,x in forecasts.items()},
                     previous=diagnostic(y,start),always_gain=st.rounded(y.mean()),always_regret=st.rounded(np.maximum(-y,0).mean()))
        if endpoint in ("X","D","Equal"):
            print(endpoint,"observed",st.rounded(y),"primary",st.rounded(forecasts["Old"]),
                  "MAE",{k:round(t["mae"],2) for k,t in results[endpoint]["methods"].items()},flush=True)
    st.export(OUT/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=requested,
              evidence=evidence,calibration=cal,report=results))
if __name__=="__main__":main(*sys.argv[1:])


