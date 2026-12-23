"""Letter routing. Contrast accuracy and consistency under new valid meanings."""
from pathlib import Path
import os,sys,sqlite3,itertools
import numpy as np
import cxstats as st
import cxpanel as stats
import handle1031 as agent

def extract(z):
    x=z["eval"];t={k:np.array(v,float) for k,v in x["values"].items()}
    assert len(x["ids"])==730 and t["hit"].shape==(730,6)
    assert all(t0.shape==(730,6) and np.isfinite(t0).all() for t0 in t.values())
    # first 4 columns M0/P0 M0/P1 M1/P0 M1/P1, then two no-example menus.
    panels={"C":[0,3],"X":[1,2],"F":[4,5]};y={}
    assert np.all(t["hit"]+t["wrong"]<=1.)
    assert np.array_equal((t["choice"]==np.asarray(x["targets"])[:,[0,0,1,1,0,1]]).astype(float),t["hit"])
    for name,jj in panels.items():
        for k,v in t.items():
            if k=="choice":continue
            y[name+"/"+k]=v[:,jj].mean(1)*(.01 if k in ("margin","nll") else 1)
        y[name]=y[name+"/hit"]
        y[name+"/joint"]=t["hit"][:,jj].min(1)
    for label,j,k in (("clean","C","F"),("penalty","X","F"),("gap","C","X")):
        y[label]=y[j]-y[k]
    mat=t["hit"]
    y["all"]=mat[:,:4].min(1)
    y["any"]=mat[:,:4].max(1)
    y["mean"]=mat[:,:4].mean(1)
    y["all6"]=mat.min(1)
    y["accept_old"]=((t["wrong"][:,1]+t["wrong"][:,2])/2)
    y["unchanged_letter"]=.5*((t["choice"][:,0]==t["choice"][:,2]).astype(float)+(t["choice"][:,1]==t["choice"][:,3]).astype(float))
    y["stale_copy"]=t["displayed"][:,[1,2]].mean(1)
    for label,j1,j2 in [("loss_CX",[0,3],[1,2]),("loss_FX",[4,5],[1,2])]:
        y[label]=(mat[:,j1]*(1-mat[:,j2])).mean(1)
        y[label+"_old"]=(mat[:,j1]*t["wrong"][:,j2]).mean(1)
    return y

def exposure(d):
    out={}
    for label in ("hit","prob"):
        y=np.asarray(d["values"][label],float)
        assert y.shape==(733,4) and (y>=0).all() and (y<=1).all()
        mass=y.sum(1);a,b,c,e=y.T
        remove=2*(a*e-b*c)/np.maximum(1e-30,mass)
        diff=(a+e)-((a+b)*(a+c)+(c+e)*(b+e))/np.maximum(1e-30,mass)
        assert np.allclose(remove,diff)
        out[label]=dict(accepted=st.rounded(mass.sum()),matching=st.rounded((a+e).sum()),total=2932,
           share=st.rounded(100*(a+e).sum()/mass.sum()),excess=st.rounded(100*remove.sum()/mass.sum()),
           excess_mass=st.rounded(remove.sum()),by_cell=st.rounded(y.mean(0)*100))
    return out
def comparisons(arms):
    pairs=[("I","T"),("Switch","T"),("U","T"),("U","I"),("Switch","I"),("One_Block","One_Replay"),
           ("One_Slot","One_Replay"),("One_Slot","One_Block"),("II","TT")]
    return [(a,b) for a,b in pairs+[(a,"B") for a in arms if a!="B"] if a in arms and b in arms]
def report(bins,xs,shown,seed=10312026):
    groups=[x["dialogue"] for x in xs]
    assert len(set(groups))==320
    count=np.array(shown)
    assert [(count==i).sum() for i in range(3)]==[168,399,163]
    labels={"all":np.ones(len(count),bool),"shown":count>0,"absent":count==0,"both":count==2,"one":count==1,
            "novel":np.array([x["novel_strict"] for x in xs],bool)}
    out={}
    for name,inputs in bins.items():
        cols=stats.combine(inputs)
        slim={k:v for k,v in cols.items() if k in ("X","C","F","all","any","mean","gap","penalty","X/prob",
                      "C/prob","X/free","X/mass","accept_old","stale_copy","loss_CX","loss_CX_old","unchanged_letter")}
        res=out[name]={k:stats.batch(groups,mask,cols if k=="all" else slim,seed=seed) for k,mask in labels.items()}
        print(name,{k:round(res["all"]["levels"][k]["mean"],2) for k in ("X","C","F","all","accept_old","X/mass")},flush=True)
    return out

def main(tag,ms,ss,aa):
    models,seeds,arms=[q.split(",") for q in (ms,ss,aa)]
    assert all(len(v)==len(set(v)) and v for v in (models,seeds,arms))
    src=agent.c.pins([Path(st.__file__),Path(stats.__file__),agent.DOC,Path(__file__),Path(agent.__file__),
                      agent.p.data.OUT/"checked.json"])
    xs=agent.p.benchmark(seeds[0])["dev_eval"]
    bins={};fits=[];cost={};shown=None;selection={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);obs={};sig=None
        for a in arms:
            z=st.check(1031,m,s,a,src)
            assert z["eval"]["ids"]==[x["key"] for x in xs]
            if sig is None:sig=z["details"]["eval"]
            assert sig==z["details"]["eval"]
            if shown is None:shown=z["eval"]["shown"]
            assert shown==z["eval"]["shown"]
            obs[a]=extract(z)
            if a=="B":selection[m+"_"+s]=exposure(z["practice"])
            cost[m+"_"+s+"_"+a]=dict(seconds=z["seconds"],peak=z["peak"],inputs=sum(v["inp"] for v in z["details"].values()))
        for a,b in comparisons(arms):obs[a+"-"+b]={k:v-obs[b][k] for k,v in obs[a].items()}
        for k,v in obs.items():bins.setdefault(k,[]).append(v)
    result=report(bins,xs,shown)
    st.export(st.RESULTS/"1031"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
                    arms=arms,cost=cost,selection=selection,report=result,units="nll and margin in natural logs, others percentage points"))
if __name__=="__main__":main(*sys.argv[1:])
