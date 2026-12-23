"""Workspace routing with row and column reversals. All layouts for a request stay together."""
import itertools,os,sys
from pathlib import Path
import numpy as np
import layout1041 as task
import cxstats as st
import cxpanel as panel

def extract(z):
    x=z["eval"]
    data=x["values"]
    assert len(x["ids"])==410 and len(set(x["ids"]))==410 and sum(x["repeat"])==136
    assert len(x["direction"])==410 and set(x["direction"])=={0,1}
    matrices={k:np.array(v,float) for k,v in data.items()}
    assert all(a.shape==(410,16) and np.isfinite(a).all() for a in matrices.values())
    hit,method,scope,wrong,truth,choice,first,amber,restrict=(matrices[q] for q in
                             ("hit","method","scope","wrong","truth","choice","first","amber","restrict"))
    assert np.all((truth==choice)==hit) and np.all(hit<=restrict)
    assert np.array_equal(hit,method*(1.-wrong))
    assert np.all(amber==1.-scope) and np.all(first[:,:8]==np.where([1,1,0,0]*2,amber[:,:8],1.-amber[:,:8]))
    for k in (0,1):
        assert np.all(truth[:,k:14:2]==truth[:,[k]]) and np.all(truth[:,14+k]==truth[:,1-k])
    assert np.all(truth[:,0]!=truth[:,1])
    assert np.all(matrices["goal_first"][:,:8]==[1,0,0,1,1,0,0,1])
    y={}
    sets={"X":list(range(8)),"Orig":[0,1],"Match":[0,1,6,7],"Cross":[2,3,4,5],"Resolve":[8,9,10,11],
          "C":[12,13],"R":[14,15]}
    for k,ii in sets.items():
        for m in ("hit","method","wrong","copy","amber","first","free","legal","restrict"):
            arr=matrices[m][:,ii]
            y[k+"/"+m]=arr.mean(1)
            if m in ("hit","method","restrict"):
                y[k+"/both_"+m]=arr.reshape(410,-1,2).min(2).mean(1)
            if m=="wrong":y[k+"/both_workspace"]=1.-arr.reshape(410,-1,2).max(2).mean(1)
        y[k]=y[k+"/both_hit"]
        y[k+"/repair"]=y[k+"/method"]
        y[k+"/repair_pair"]=y[k+"/both_method"]
    for metric in ("hit","method","restrict","wrong"):
        x0=matrices[metric][:,:8]
        y["X8/"+metric]=x0.min(1) if metric!="wrong" else 1.-x0.max(1)
    y["X8"]=y["X8/hit"]
    y["XR"]=hit[:,[0,1,14,15]].min(1)
    y["XallR"]=hit[:,[*range(8),14,15]].min(1)
    y["X8C"]=np.minimum(y["X8"],y["C"])
    y["Xgap"]=y["C"]-y["Orig"]
    y["XpairGap"]=y["Cross"]-y["Match"]
    y["hitGap"]=y["Cross/hit"]-y["Match/hit"]
    y["amber_effect"]=amber[:,[0,1,4,5]].mean(1)-amber[:,[2,3,6,7]].mean(1)
    y["amber_old"]=amber[:,:4].mean(1)-amber[:,4:8].mean(1)
    y["amber_resolved"]=amber[:,8:10].mean(1)-amber[:,10:12].mean(1)
    assert np.allclose(y["amber_effect"],2.*y["X/first"]-1.)
    y["ws_effect"]=1.-2.*y["X/wrong"]
    y["method_only"]=y["X/method"]-y["X/hit"]
    for name,src,dst in (("old",range(4),range(4,8)),("column",[0,1,4,5],[2,3,6,7]),("resolve",[8,9],[10,11]),
                         ("reflected",[0,1],[14,15]),("workspace",[0,2,4,6],[1,3,5,7])):
        for what,mat in (("scope",scope),("code",choice)):
            y["switch_"+name+"_"+what]=(mat[:,src]!=mat[:,dst]).mean(1)
    assert np.all(y["X8"]<=y["X"]) and np.all(y["XR"]<=y["Orig"])
    return y

def report(bins,xs,seed=10412026):
    groups=[x["dialogue"] for prev,x in xs]
    repeat=np.array([prev["action"]==x["action"] for prev,x in xs],bool)
    assert len(groups)==410 and len(set(groups))==264 and repeat.sum()==136
    masks=dict(all=np.ones(410,bool),repeat=repeat,change=~repeat)
    keys=("X8","X","C","Orig","R","XR","Resolve","X/hit","X/method","X/wrong","X/copy","X/restrict","X/first",
          "X/amber","XpairGap","amber_effect","amber_resolved","amber_old","switch_column_scope","switch_old_scope")
    res={}
    for a,v in bins.items():
        y=panel.combine(v)
        short={k:y[k] for k in keys}
        panels=res[a]={k:panel.batch(groups,mask,y if k=="all" else short,seed=seed) for k,mask in masks.items()}
        print(a,{k:round(panels["all"]["levels"][k]["mean"],2) for k in keys},flush=True)
    return res

def main(tag,mm,ss,aa):
    models,seeds,arms=[q.split(",") for q in (mm,ss,aa)]
    assert all(q and len(q)==len(set(q)) for q in (models,seeds,arms))
    src=task.c.pins([Path(__file__),Path(st.__file__),Path(panel.__file__),Path(task.__file__),task.DOC,
                     Path(task.agent.__file__),task.agent.DOC,task.agent.p.data.OUT/"checked.json"])
    xs=task.agent.followups(task.agent.p.benchmark(seeds[0]),False)
    fits=[];bins={};checks={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);key=m+"_"+s;obs={};details=None
        for a in arms:
            z=st.check(1041,m,s,a,src)
            assert z["eval"]["ids"]==[x["key"] for prev,x in xs] and np.shape(z["repeats"])==(410,8)
            if details is None:details=z["details"]
            assert z["details"]==details
            obs[a]=extract(z)
            checks[key+"_"+a]=dict(seconds=z["seconds"],peak=z["peak"],unchanged=float(np.mean(z["repeats"])),
                   agreement=np.mean(z["repeats"],axis=0).tolist(),input_tokens=details["inp"])
        for a,b in itertools.product(arms,("B","T","LearnT")):
            if a!=b and b in arms and a!="B":obs[a+"-"+b]={k:v-obs[b][k] for k,v in obs[a].items()}
        for k,v in obs.items():bins.setdefault(k,[]).append(v)
    st.export(st.RESULTS/"1041"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
                               arms=arms,checks=checks,report=report(bins,xs)))
if __name__=="__main__":main(*sys.argv[1:])
