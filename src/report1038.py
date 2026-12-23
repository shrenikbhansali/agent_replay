"""Routing histories. Joint success and wrong-workspace risk under necessary previous state."""
import os,sys,itertools,sqlite3
from pathlib import Path
import numpy as np
import scope1038 as agent
import cxstats as st
import cxpanel as stats
def extract(z):
    x=z["eval"];raw=x["values"]
    rep=np.array(x["repeat"],bool)
    assert rep.shape==(410,) and rep.sum()==136
    ids={"C":[0,1,6,7],"X":[2,3,4,5],"R":[8,9,10,11],"Resolve":[12,13,14,15],"F":[16,17]}
    cols=("hit","method","wrong","repair","restrict","copy","legal","free","prob","tie","choice")
    v={k:np.array(raw[k],float) for k in cols}
    assert all(d.shape==(410,18) and np.isfinite(d).all() for d in v.values())
    assert np.isin(v["hit"][:,:16],[0,1]).all() and np.all(v["hit"]<=v["method"])
    assert np.all(v["hit"]<=v["restrict"]) and np.array_equal(v["method"],v["repair"])
    assert np.all(v["method"]*(1.-v["wrong"])==v["hit"])
    assert np.all(v["hit"][:,16:]<=.5) and np.all(v["wrong"][:,16:]==.5)
    assert np.array_equal(np.array(raw["used"])[:,ids["X"]],np.array(raw["used"])[:,ids["R"]])
    A=np.array(raw["truth"],object)
    assert (A[:,ids["X"]]!=A[:,ids["R"]]).all()
    for indices in (ids["C"],ids["X"],ids["R"],ids["Resolve"]):
        assert (A[:,indices[::2]]!=A[:,indices[1::2]]).all()
    assert (np.array(raw["used"],object)[rep][:,ids["X"]]!=A[rep][:,ids["X"]]).all()
    y={}
    for k,ii in ids.items():
        for col in cols:
            if col=="choice":continue
            arr=v[col][:,ii]
            y[k+"/"+col]=arr.mean(1)
            if col in ("hit","method","restrict","wrong") and k!="F":
                y[k+"/both_"+col]=arr.reshape(len(x["ids"]),2,2).min(2).mean(1)
        if k!="F":y[k]=y[k+"/both_hit"]
        else:y[k]=np.zeros(410)
    for col in ("hit","method","restrict"):
        paired=np.minimum(v[col][:,ids["X"]],v[col][:,ids["R"]])
        y["XR/"+col]=paired.mean(1)
        y["XR/both_"+col]=paired.reshape(410,2,2).min(2).mean(1)
    y["XR"]=y["XR/both_hit"]
    y["CXR"]=v["hit"][:,:12].min(1)
    y["stuck"]=np.equal(v["choice"][:,ids["X"]],v["choice"][:,ids["R"]]).mean(1)
    y["gap"]=y["C"]-y["X"]
    y["risk"]=y["X/wrong"]-y["C/wrong"]
    y["no_ws"]=y["X"]-y["Resolve"]
    y["wrong_only"]=y["X/method"]-y["X/hit"]
    assert np.all(y["XR"]<=y["X"]) and np.all(y["XR"]<=y["R"])
    return y

def exposure(x):
    result={}
    for field in ("hit","prob"):
        y=np.array(x["values"][field],float)
        assert y.shape==(413,4) and (y>=0).all() and (y<=1).all()
        u,v,w,t=y.T
        n=y.sum(1)
        lost=2*(u*t-v*w)/np.maximum(n,1e-90)
        assert np.allclose(lost,u+t-((u+v)*(u+w)+(w+t)*(v+t))/np.maximum(n,1e-90))
        result[field]=dict(approved=float(n.sum()),total=413*4,share=float((u+t).sum()/n.sum()),
                       excess=float(lost.sum()/n.sum()),by_cell=y.mean(0).tolist(),coverage=int((n>0).sum()),
                       only_matching=int((np.array(y==np.array([1,0,0,1]))).all(1).sum()))
    return result
def pairs(arms):
    comp=[(a,b) for a in arms for b in ("B","T","I","LocalT") if a!=b and b in arms and a!="B" and (a,b)!=("T","I")]
    return list(dict.fromkeys(comp))
def report(bins,xs,seed=10382026):
    groups=[x["dialogue"] for prev,x in xs]
    repeat=np.array([prev["action"]==x["action"] for prev,x in xs],bool)
    assert len(groups)==410 and len(set(groups))==264 and repeat.sum()==136
    res={}
    masks=dict(all=np.ones(len(xs),bool),repeat=repeat,change=~repeat)
    for name,v in bins.items():
        y=stats.combine(v)
        small={k:y[k] for k in ("X","C","R","XR","Resolve","X/hit","X/wrong","X/method","X/restrict","X/copy","stuck","gap")}
        panels=res[name]={k:stats.batch(groups,mask,y if k=="all" else small,seed=seed) for k,mask in masks.items()}
        print(name,{k:round(panels["all"]["levels"][k]["mean"],2) for k in
                      ("X","C","XR","Resolve","X/hit","X/wrong","X/method","X/restrict","X/copy")},flush=True)
    return res

def main(tag,mm,ss,aa):
    models,seeds,arms=[q.split(",") for q in (mm,ss,aa)]
    assert all(q and len(set(q))==len(q) for q in (models,seeds,arms))
    src=agent.c.pins([Path(st.__file__),Path(stats.__file__),agent.DOC,Path(__file__),Path(agent.__file__),
                      agent.p.data.OUT/"checked.json"])
    xs=agent.followups(agent.p.benchmark(seeds[0]),False)
    selection={};fits=[];bins={};cost={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);key=m+"_"+s;obs={};same=None
        for a in arms:
            z=st.check(1038,m,s,a,src)
            assert z["eval"]["ids"]==[x["key"] for prev,x in xs]
            if same is None:same=z["details"]["eval"]
            assert same==z["details"]["eval"]
            obs[a]=extract(z)
            if a=="B":selection[key]=exposure(z["practice"])
            cost[key+"_"+a]=dict(seconds=z["seconds"],peak=z["peak"],inputs=sum(x["inp"] for x in z["details"].values()))
        for a,b in pairs(arms):
            obs[a+"-"+b]={k:v-obs[b][k] for k,v in obs[a].items()}
        for k,y in obs.items():bins.setdefault(k,[]).append(y)
    result=report(bins,xs)
    st.export(st.RESULTS/"1038"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
                arms=arms,cost=cost,selection=selection,report=result))
if __name__=="__main__":main(*sys.argv[1:])
