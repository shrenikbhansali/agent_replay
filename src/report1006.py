"""Test carrying one value and updating another without any vocabulary revision."""
import os,sys,itertools
from pathlib import Path
import numpy as np
import values1005 as d
import cxstats as st
import cxpanel as p

FOCUS=("X/exact","X/both","X/hidden","X/explicit","X/kept_wrong_mean","X/exact_first","X/exact_last",
       "S/exact","O/exact","X-S/exact","X-O/exact","joint/exact","X/order_gap")
def features(z):
    views=z["present"];metric=z["metrics"]
    assert views==["O","S0","S1","X0","X1","F"]
    matrix=np.array(z["matrix"],float)
    assert matrix.shape==(420,2,len(views),len(metric)) and np.isin(matrix,[0,1]).all()
    out={}
    for i,k in enumerate(metric):
        for label,indices in (("X",[3,4]),("S",[1,2]),("O",[0]),("F",[5]),("joint",[0,1,2,3,4])):
            a=matrix[:,:,:,i][:,:,indices]
            axis=label+"/"+k
            out[axis]=a.min((1,2))
            out[axis+"_mean"]=a.mean((1,2))
            if k in ("exact","both","explicit","hidden","kept_wrong"):
                out[axis+"_recorded"]=a[:,0,:].min(1)
                out[axis+"_alternate"]=a[:,1,:].min(1)
                if len(indices)==2:
                    out[axis+"_first"]=a[:,:,0].min(1)
                    out[axis+"_last"]=a[:,:,1].min(1)
                    if k=="exact":
                        out[label+"/order_gap"]=out[axis+"_last"]-out[axis+"_first"]
                        out[label+"/disagree"]=np.abs(a[:,:,0]-a[:,:,1]).mean(1)
        for a,b in (("X","S"),("X","O"),("S","O")):
            out[a+"-"+b+"/"+k]=out[a+"/"+k]-out[b+"/"+k]
            out[a+"-"+b+"/"+k+"_mean"]=out[a+"/"+k+"_mean"]-out[b+"/"+k+"_mean"]
    assert not np.any(out["F/exact"]) and not np.any(out["F/hidden"])
    for v in ("O","S","X"):
        assert np.array_equal(out[v+"/explicit"]*out[v+"/hidden"],out[v+"/both"])
        assert np.all(out[v+"/both"]>=out[v+"/exact"])
    routine=np.array(z["routine"],float)
    assert routine.shape==(700,4)
    return out,dict(zip(("exact","carry","edit","valid"),routine.T,strict=True))
def verify(obs):
    ids=None;accepted=None;common=None;cost={}
    for a,z in obs.items():
        det=z["details"]
        sig=[det[k] for k in ("inputs","layout","queries","prompts")]
        if ids is None:ids=sig
        assert ids==sig
        bill=z["cost"]
        cost[a]=dict(**bill,**{k:z[k] for k in ("seconds","peak","inputs","outputs","prep_train_s","padded")})
        if a not in ("Cross","Match","Original","Independent"):
            assert bill["n"]==0
            continue
        use=det["census"]["paired"]
        assert bill["steps"]==(use+3)//4 and bill["n"]==use*(1 if a=="Original" else 2) and bill["mass"]==use
        assert bill["nonzero"]==use*(2 if a=="Independent" else 1)
        sig=[det[k] for k in ("census","targets","order","collect")]
        cost[a]["census"]=det["census"]
        if accepted is None:accepted=sig
        assert sig==accepted
        if a=="Original":continue
        lock=(det["common"],z["padded"],bill["inp"],bill["out"])
        if common is None:common=lock
        assert lock==common
    return cost
def contrasts(arms):
    pairs=[]
    for q in ("Cross","Match","Independent","Original"):
        pairs.extend((q,k) for k in arms if k not in ("Cross","Match","Independent","Original") or k=="Original")
    pairs.extend([("Cross","Match"),("Cross","Independent"),("Independent","Match"),("Repeat","B"),
                  ("Auto_Cross_Free","Auto_Match_Free"),("Auto_OneCross_Free","Auto_OneMatch_Free")])
    return [(a,b) for a,b in dict.fromkeys(pairs) if a in arms and b in arms and a!=b]
def main(tag,ms,ss,aa):
    models,seeds,arms=[q.split(",") for q in (ms,ss,aa)]
    assert all(len(set(q))==len(q) and q for q in (models,seeds,arms))
    files=[Path(__file__),Path(st.__file__),Path(p.__file__),d.MANIFEST,st.ROOT/"notes/1006_pre.md"]
    src={**d.pins(),**{str(f.relative_to(st.ROOT)):st.sha(f) for f in files}}
    docs,panels,tasks=d.checked()
    xs=[t["x"] for k in d.PANELS for t in tasks[k]]
    nxs=[x for k in d.PANELS for x in panels[k]]
    xgroups=[x["dialogue"] for x in xs];ngroups=[x["dialogue"] for x in nxs]
    assert len(set(xgroups))==420 and len(set(ngroups))==700
    fam=np.array([k for k in d.PANELS for v in tasks[k]])
    domain=np.array([x["service"] for x in xs])
    source=np.array([k for k in d.PANELS for v in panels[k]])
    changed=[set(x["changed"])&set(x["before"]) for x in nxs]
    overwritten=np.array([bool(t) for t in changed])
    literal=np.array([any(d.literal(v,x["after"][1]) for k in t for v in x["answers"][k]) for x,t in zip(nxs,changed,strict=True)])
    assert int(overwritten.sum())==53 and int(literal.sum())==34
    small=dict(all=np.ones(len(xs),bool),Natural=fam=="Natural",A=fam=="A")
    norm=dict(all=np.ones(len(nxs),bool),Natural=source=="Natural",A=source=="A",overwrite=overwritten,
              literal_overwrite=literal,no_overwrite=~overwritten)
    fits=[];sum1={};sum2={};cost={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        obs={a:st.check(1006,m,s,a,src) for a in arms}
        cost[m+"_"+s]=verify(obs)
        for z in obs.values():
            assert z["normal_keys"]==[x["key"] for x in nxs] and z["keys"]==[x["key"] for x in xs]
        states={a:features(z) for a,z in obs.items()}
        for a,b in contrasts(arms):
            states[a+"-"+b]=[{k:y-states[b][i][k] for k,y in u.items()} for i,u in enumerate(states[a])]
        for a,(x,y) in states.items():
            sum1.setdefault(a,[]).append(x);sum2.setdefault(a,[]).append(y)
    report={}
    for label,records in sum1.items():
        y=p.combine(records);z=p.combine(sum2[label])
        compact={k:y[k] for k in FOCUS}
        pooled={k:p.batch(xgroups,v,y if k=="all" else compact,seed=10062026) for k,v in small.items()}
        routine={k:p.batch(ngroups,v,z,seed=10062026) for k,v in norm.items()}
        report[label]=dict(test=pooled,routine=routine,by_service=p.bygroup(domain,compact))
        print(label,{k:round(pooled["all"]["levels"][k]["mean"],2) for k in FOCUS},
               {k:round(v["levels"]["exact"]["mean"],2) for k,v in routine.items()},flush=True)
    st.export(st.RESULTS/"1006"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
            report=report,cost=cost))
if __name__=="__main__":main(*sys.argv[1:])
