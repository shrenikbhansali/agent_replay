"""Same-request switches in the language of a retrieved example after verified replay."""
import os,sys,itertools
from pathlib import Path
import numpy as np
import report996 as old
from report996 import ref,st,p,data,features
from report1021 import contrasts988
from report1011 import group
def main(tag,ms,ss="94301",aa="I,T"):
    models,seeds,arms=[a.split(",") for a in (ms,ss,aa)]
    assert all(len(set(x))==len(x) for x in [models,seeds,arms])
    files=[Path(__file__),Path(ref.__file__),Path(p.__file__),Path(st.__file__),data.OUT/"checked.json",st.ROOT/"notes/996_pre.md",st.ROOT/"notes/1028_pre.md",Path(old.__file__),st.ROOT/"src/pair1028b.py",st.ROOT/"src/report1011.py",st.ROOT/"src/report1021.py"]
    src={str(f.relative_to(st.ROOT)):st.sha(f) for f in files}
    xs=data.verified()["dev_eval"]
    common=None;fits=[];pairs={};primary={};cost={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);obs={};delta={};status=None
        for a in arms:
            z=st.check(1028,m,s,a,src);baseline=st.check(group(a),m,s,a,src)
            if status is None:status=z["details"]
            assert z["details"]==status
            if common is None:common=z["groups"]
            assert common==z["groups"]
            obs[a],delta[a]=features(z,baseline)
            cost[m+"_"+s+"_"+a]={k:z[k] for k in ["seconds","inputs","outputs","peak"]}
        for scores,store in [(obs,pairs),(delta,primary)]:
            for a,b in contrasts988(arms):scores[a+"-"+b]={k:u-scores[b][k] for k,u in scores[a].items()}
            for a,d0 in scores.items():store.setdefault(a,[]).append(d0)
    groups=[x["dialogue"] for x in xs]
    flags=np.array([x["same"] for x in common])
    n=flags.sum(1)
    clusters={str(k):n==k for k in range(3)}
    result={}
    for a,t in pairs.items():
        out=result[a]={}
        vals=p.combine(t)
        spec=p.combine(primary[a])
        for k,mask in [("all",np.ones(len(xs),bool)),*clusters.items()]:
            out[k]=p.batch(groups,mask,vals,seed=10282026)
        for k,mask in [("one",n==1),("match0",(n==1)&(flags[:,0]==1)),("match1",(n==1)&(flags[:,1]==1))]:
            out[k]=p.batch(groups,mask,spec,seed=10282026)
        print(a,"unique",{k:round(out["one"]["levels"][k]["mean"],2) for k in
               ["balanced/stale_target","balanced/stale_other","balanced/gap","methodbalanced/gap","validbalanced/gap","alignedbalanced/gap"]},
               "full",{k:round(out["all"]["levels"][k]["mean"],2) for k in
               ["C","X","MethodMoved","FieldsMoved","interaction","position"]},flush=True)
    st.export(st.RESULTS/"1028"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
            report=result,cost=cost,changed=sum(g["changed"] for g in common)))
if __name__=="__main__":main(*sys.argv[1:])
