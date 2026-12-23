"""Paired 1059 state accuracy and database queries. The resampling unit is a dialogue."""
import sys,os,sqlite3,itertools
from pathlib import Path
from collections import Counter
import numpy as np
import route1059 as agent
from route1059 import route,c
from roles981 import st
import cxpanel as p

def collect(x):
    bits=np.asarray(x["grades"]["exact"],int)
    assert bits.shape==(232,4)
    a,b,c0,d=bits.T;n=a+b+c0+d
    denom=np.maximum(1,n)
    matching=a+d
    expected=((a+b)*(a+c0)+(d+b)*(d+c0))/denom
    delta=matching-expected
    assert np.allclose(delta,2*(a*d-b*c0)/denom)
    counts=Counter("".join(map(str,r)) for r in bits)
    return dict(n=int(n.sum()),covered=int(sum(n>0)),matching=int(matching.sum()),
        expected=float(sum(expected)),excess=st.rounded(100*delta.sum()/max(1,n.sum())),
        by_cell=bits.sum(0).tolist(),patterns={format(i,"04b"):counts[format(i,"04b")] for i in range(16)})
def features(tab,panel):
    n=len(tab["linked"]);worlds=2 if panel=="A" else 1
    assert n==200
    values={}
    for key,raw in tab["grades"].items():
        z=np.asarray(raw,float).reshape(n,worlds,4)
        assert np.isin(z,[0,1]).all()
        for name,indices in [("X",[1,2]),("C",[0,3])]:
            t=z[:,:,indices]
            stem="" if key=="exact" else key+"_"
            values[stem+name]=t.mean((1,2))
            values[stem+"every"+name]=t.min((1,2))
            values[stem+"orig"+name]=t[:,0,:].mean(1)
            if key=="exact":
                values["orient0"+name]=t[:,:,0].mean(1)
                values["orient1"+name]=t[:,:,1].mean(1)
                if worlds==2:values["changed"+name]=t[:,1,:].mean(1)
            if key in ("roles","exact","result","opposite","wrong","invert","valid_wrong"):
                values[stem+"every"]=z.min((1,2))
        if key in ("exact","roles","opposite","wrong","result","valid","reversed","invert"):
            values[stem+"X-C"]=values[stem+"X"]-values[stem+"C"]
        if key=="exact" and panel=="A":
            # For each target order, hold the serialized prior fixed by changing world and prior order together.
            values["read_previous"]=np.stack([z[:,0,2*i+j]*z[:,1,2*i+1-j] for i,j in agent.CELLS]).mean(0)
            values["read_current"]=np.stack([z[:,w0,j]*z[:,w0,2+j] for w0,j in agent.CELLS]).mean(0)
    linked=np.asarray(tab["linked"],bool)
    for t in ("C","X"):
        assert np.allclose(values["valid_"+t],values[t]+values["valid_wrong_"+t])
        assert np.all(values["roles_"+t]+values["reversed_"+t]<=1)
        assert np.allclose(linked.astype(float),sum(values[k+"_"+t] for k in ("result","wrong","empty","rejected")))
        assert np.all(values["opposite_"+t]<=values["wrong_"+t])
    return values
def compare(vals,pairs):
    for k,t in pairs:
        if k in vals and t in vals:
            diff=vals[k+"-"+t]={q:z-vals[t][q] for q,z in vals[k].items()}
            for q in ("","every","roles_","result_","wrong_","opposite_","result_every"):
                diff[q+"X_vs_C"]=vals[k][q+"X"]-vals[t][q+"C"]
    return vals
def execution(k):return any(k.startswith(s+"_") for s in agent.EXEC) or k.startswith("flip_") and any(k.startswith("flip_"+s+"_") for s in agent.EXEC)
def analyze(bins,groups,cache):
    report={}
    for panel,arm in bins.items():
        group=groups[panel]
        ids=np.array([q0["dialogue"] for q0 in group]);assert len(set(ids))==200
        sub={panel:np.ones(200,bool),panel+"_train":np.array([e["service"]=="train" for e in group]),
             panel+"_taxi":np.array([e["service"]=="taxi" for e in group]),panel+"_db":np.array(cache[panel],bool)}
        assert sub[panel+"_db"].sum()==(154 if panel=="A" else 96)
        for rule,h in arm.items():
            z=p.combine(h)
            for label,mask in sub.items():
                metrics={k:v for k,v in z.items() if (execution(k)==label.endswith("_db") or label.endswith("_db")
                    and k in ("X","C","everyX","reversed_X","invert_X"))}
                if label.endswith(("_train","_taxi")):
                    metrics={k:v for k,v in metrics.items() if k in ("X","C","everyX","everyC","roles_X","roles_C","valid_X",
                           "other_X","reversed_X","invert_X","origX","edit_X","carry_X","read_previous","read_current")}
                report.setdefault(rule,{})[label]=p.batch(ids,mask,metrics,seed=10592026)
    for name,d in report.items():
        print(name,[(k,m,round(d[k]["levels"][m]["mean"],2)) for k,m in [
            ("A","X"),("A","C"),("A","everyX"),("A_db","result_X"),("A_db","opposite_X"),("Natural","X")]],flush=True)
    return report
def main(tag,ms,ss,aa):
    models,seeds,arms=[q.split(",") for q in (ms,ss,aa)]
    assert all(len(set(t))==len(t) and t for t in (models,seeds,arms))
    src=c.pins([Path(__file__),Path(agent.__file__),agent.DOC,Path(route.__file__),route.DOC,
                    route.OUT,Path(p.__file__),Path(st.__file__)])
    groups=route.checked()
    bins={g:{} for g in ("A","Natural")};cache={};fits=[];bills={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);bill=bills[m+"_"+s]={};design=None
        obs={a:st.check(1059,m,s,a,src) for a in arms}
        for a,z in obs.items():
            assert (z["model"],z["seed"],z["arm"])==(m,s,a)
            if a!="Named":
                if design is None:design=z["design"]
                assert design==z["design"]
            bill[a]=dict(seconds=z["seconds"],train=z["train"],cost=z["cost"],peak=z["peak"],
              generated={k:t["tokens"] for k,t in z["panels"].items()},design=z["design"])
            if a!="Named":bill[a]["practice"]=collect(z["panels"]["practice"])
        for group,b in bins.items():
            labels={}
            for a,z in obs.items():
                t=z["panels"][group]
                assert cache.setdefault(group,t["linked"])==t["linked"]
                labels[a]=features(t,group)
                if a=="Named":assert np.array_equal(labels[a]["X"],labels[a]["C"])
            pairs=[("Matched","Parent"),("Matched","Named"),("Mixed","Matched"),("Mixed","Named"),("Parent","Named")]
            for key,v in compare(labels,pairs).items():b.setdefault(key,[]).append(v)
    report=analyze(bins,groups,cache)
    st.export(st.RESULTS/"1059"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
              arms=arms,bills=bills,report=report))
if __name__=="__main__":main(*sys.argv[1:])
