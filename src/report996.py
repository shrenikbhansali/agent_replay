"""Moving obsolescence between the same two retrieved examples in either order, plus role factorial."""
import os,sys,itertools
from pathlib import Path
import numpy as np
import report974 as ref
from report974 import st,p,data

KEYS={"exact":"","method":"method","well_formed_schema":"valid","reconciled":"aligned",
      "keys":"keys","value_bag":"values"}
def features(z,b):
    y=ref.metrics(b)
    old=np.array([g["old"] for g in z["groups"]])
    matches=np.array([g["same"] for g in z["groups"]])
    assert np.array_equal(old,np.array([x["old_pos"] for x in b["current"]["info"]]))
    assert np.array_equal(matches.max(1),np.array([x["match"] for x in b["current"]["info"]]))
    assert z["details"]["original"]==b["details"]["eval_hash"]
    assert z["views"]==["Flip","Reverse0","Reverse1","Methods","Fields"]
    first=matches[:,0]==1
    versions=matches.sum(1)
    out={};special={}
    for grade,prefix in KEYS.items():
        if grade not in z["grades"]:continue
        flip,r0,r1,methods,fields=np.asarray(z["grades"][grade],float).T
        mixed=y[prefix+"M"]
        f0=np.where(old==0,mixed,flip);f1=np.where(old==0,flip,mixed)
        # Zero/one refers to stale example ID in original retrieval, not presentation position.
        score=out
        score[prefix+"stale_first"]=.5*(f0+r1)
        score[prefix+"stale_last"]=.5*(f1+r0)
        score[prefix+"position"]=.5*(f0+r1-f1-r0)
        score[prefix+"order"]=.5*(f0+f1-r0-r1)
        score[prefix+"stale_0"]=.5*(f0+r0)
        score[prefix+"stale_1"]=.5*(f1+r1)
        score[prefix+"both_order_recovered"]=.5*(f0*r0+f1*r1)
        rel=special
        for view,s0,s1 in (("original",f0,f1),("reverse",r0,r1),("balanced",.5*(f0+r0),.5*(f1+r1))):
            u=np.where(first,s0,s1);v=np.where(first,s1,s0)
            rel[prefix+view+"/stale_target"]=u
            rel[prefix+view+"/stale_other"]=v
            rel[prefix+view+"/gap"]=u-v
        rel[prefix+"both_orders/gap"]=np.where(first,f0*r0-f1*r1,f1*r1-f0*r0)
        x=y[prefix+"X"];c=y[prefix+"C"]
        for name,val in [("C",c),("X",x),("MethodMoved",methods),("FieldsMoved",fields),("X-C",x-c),
                         ("methodOnly",methods-c),("fieldsOnly",fields-c),("interaction",x+c-methods-fields),
                         ("methodEffect",.5*(x+methods-c-fields)),("fieldEffect",.5*(x+fields-c-methods))]:
            score[prefix+name]=val
        assert np.allclose(score[prefix+"methodEffect"]+score[prefix+"fieldEffect"],x-c)
    assert np.sum(versions==1)==399
    return out,special

def main(tag,ms,ss="94301",aa="Auto_Conflict,Auto_Agreement"):
    models,seeds,arms=[a.split(",") for a in (ms,ss,aa)]
    assert all(len(set(x))==len(x) for x in [models,seeds,arms])
    files=[Path(__file__),Path(ref.__file__),Path(p.__file__),Path(st.__file__),data.OUT/"checked.json",st.ROOT/"notes/996_pre.md"]
    src={str(f.relative_to(st.ROOT)):st.sha(f) for f in files}
    xs=data.verified()["dev_eval"]
    common=None;fits=[];pairs={};primary={};cost={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);obs={};delta={};status=None
        for a in arms:
            z=st.check(996,m,s,a,src);baseline=st.check(974,m,s,a,src)
            if status is None:status=z["details"]
            assert z["details"]==status
            if common is None:common=z["groups"]
            assert common==z["groups"]
            obs[a],delta[a]=features(z,baseline)
            cost[m+"_"+s+"_"+a]={k:z[k] for k in ["seconds","inputs","outputs","peak"]}
        for scores,store in [(obs,pairs),(delta,primary)]:
            for a,b in ref.contrasts(arms):scores[a+"-"+b]={k:u-scores[b][k] for k,u in scores[a].items()}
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
            out[k]=p.batch(groups,mask,vals,seed=9962026)
        for k,mask in [("one",n==1),("match0",(n==1)&(flags[:,0]==1)),("match1",(n==1)&(flags[:,1]==1))]:
            out[k]=p.batch(groups,mask,spec,seed=9962026)
        print(a,"unique",{k:round(out["one"]["levels"][k]["mean"],2) for k in
               ["balanced/stale_target","balanced/stale_other","balanced/gap","methodbalanced/gap","validbalanced/gap","alignedbalanced/gap"]},
               "full",{k:round(out["all"]["levels"][k]["mean"],2) for k in
               ["C","X","MethodMoved","FieldsMoved","interaction","position"]},flush=True)
    st.export(st.RESULTS/"996"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
            report=result,cost=cost,changed=sum(g["changed"] for g in common)))
if __name__=="__main__":main(*sys.argv[1:])
