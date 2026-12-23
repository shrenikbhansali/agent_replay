"""Paired analyses of complete service splits and minimal replay controls in 976."""
import os,sys
from pathlib import Path
import numpy as np
import report972 as mem
import report974 as main
from report974 import p,st,data

def movement(arms):
    pairs=[("Cross","Match"),("Once","OnceMatch"),("Cross","Once"),("Match","OnceMatch"),
           ("Sparse","Cross"),("Fields","Methods"),("RoleSeen","RoleUnseen"),("HalfSeen","HalfUnseen")]
    pairs.extend((a,"Match") for a in ("Sparse","Original","Fields","Methods","Solo","Hide","RoleSeen","RoleUnseen","HalfSeen","HalfUnseen"))
    pairs.extend((a,"Solo") for a in ("Cross","Once","Original","Sparse","Hide"))
    pairs.extend(("Cross",a) for a in ("Original","Hide","Fields","Methods"))
    pairs.extend((a,b) for a,b in (("Cross","Auto_Conflict"),("Match","Auto_Agreement"),("Solo","Auto_Conflict"),
               ("Auto_Conflict","Auto_Agreement"),("Solo","Auto_Agreement"),("Once","Auto_Agreement"),
               ("Once","Auto_Conflict"),("OnceMatch","Auto_Agreement")))
    return [(a,b) for a,b in pairs if a in arms and b in arms]

def bind_halves(vals,groups):
    for name in ("Role","Half"):
        a=name+"1";b=name+"2"
        if a in vals and b in vals:
            for tag,w in [("Seen",groups==1),("Unseen",groups==2)]:
                vals[name+tag]={k:np.where(w,t,vals[b][k]) for k,t in vals[a].items()}

def verify(cells,extra=None):
    same=None;ids=None;stats=None
    for a,u in cells.items():
        d=u["details"];cost=u["cost"]
        if same is None:same=d["collect"]
        assert same==d["collect"]
        if ids is None:ids=d["eval_hash"]
        assert ids==d["eval_hash"]
        assert cost["mass"]==d["collect"]["covered"] and cost["n"]==cost["nonzero"]
        assert cost["n"]==cost["mass"]*(1 if a.startswith("Once") else 2)
        if a in ("Cross","Sparse","Match","Role1","Role2","Half1","Half2"):
            equal=[cost,d["words"],d["targets"]]
            if stats is not None:assert stats==equal
            stats=equal
        if extra:
            for z in extra:
                assert z["details"]["collect"]==d["collect"] and z["details"]["dictionary"]==d["dictionary"]
                assert all(z["details"]["eval_hash"][k]==ids[k] for k in ("legacy","current"))
                if a in ("Match","Cross","Sparse","Role1","Role2","Half1","Half2"):
                    assert cost["inp"]==z["details"]["twice_input"] and cost["out"]==z["details"]["twice_output"]
    for keys in [["Once","OnceMatch"],[a for a in cells if not a.startswith("Once")]]:
        assert len({cells[a]["details"]["targets"] for a in keys if a in cells})<=1

def run(tag,ms,ss,aa):
    models,seeds,arms=(u.split(",") for u in (ms,ss,aa))
    assert all(len(set(x))==len(x) and x for x in (models,seeds,arms))
    plain=[a for a in arms if not a.startswith("Auto_")]
    assert plain
    src={str(f.relative_to(st.ROOT)):st.sha(f) for f in (Path(__file__),Path(main.__file__),Path(mem.__file__),
            Path(p.__file__),Path(st.__file__),data.OUT/"checked.json",mem.f.MANIFEST)}
    b=data.verified()
    archive={x["key"]:x["service"] for x in b["archive"]}
    xs=b["dev_eval"]
    meta=mem.f.read(mem.f.MANIFEST)
    assert mem.f.pins()==meta["pins"]
    original=meta["content"]["events"]
    paired=[original[q["index"]] for q in meta["content"]["selected"]]
    data_sets={"main":xs,"events":original,"joint":paired}
    cost={};fits=[];bins={k:{} for k in data_sets}
    info=None;sides=None
    for m in models:
        for s in seeds:
            fits.append([m,s]);cells={};extra=[];v={k:{} for k in data_sets};ids=None
            for a in arms:
                if a in plain:
                    z=cells[a]=st.check(976,m,s,a,src)
                    w=z["memory"]
                    if sides is None:sides=z["details"]["services"]
                    assert sides==z["details"]["services"]
                else:
                    z=st.check(974,m,s,a,src)
                    w=st.check(975,m,s,a,src)
                    extra.append(z)
                if info is None:info=z["current"]["info"]
                assert info==z["current"]["info"]
                if ids is None:ids=w["ids"]
                assert w["ids"]==ids
                v["main"][a]=main.metrics(z)
                short=mem.features(w)
                for k,u in [("events","all"),("joint","joint")]:
                    v[k][a]={x:q for x,q in short[u].items() if x.split("/")[-1] in ("exact","slot","reconciled","carry","edited")}
                cost["_".join([m,s,a])]=dict(**z["cost"],padded=z["padded"],prep_train_s=z["prep_train_s"],
                            seconds=z["seconds"]+(w["seconds"] if a not in plain else 0))
            verify(cells,extra)
            for k,out in v.items():
                bind_halves(out,np.asarray([sides[x["service"]] for x in data_sets[k]]))
                for a,t in out.items():bins[k].setdefault(a,[]).append(t)
                for a,u in movement(out):
                    moves={key:q-out[u][key] for key,q in out[a].items()}
                    bins[k].setdefault(a+"-"+u,[]).append(moves)
    result={}
    for k,z in bins.items():
        q=result[k]={};items=data_sets[k]
        cluster=[x["dialogue"] for x in items]
        domain=[x["service"] for x in items]
        masks={"all":np.ones(len(items),bool)}
        if k=="main":
            hits=np.asarray([sum(archive[key]==svc for key in t["retrieved"]) for svc,t in zip(domain,info,strict=True)])
            masks.update(p.masks(xs),both=hits==2,neither=hits==0)
            subset=main.FOCUS
        else:
            same=np.asarray([x["same"] for x in items],bool)
            masks.update(same=same,different=~same)
            subset=[v+"/exact" for v in mem.f.VIEWS]
        for key,values in z.items():
            vals=p.combine(values)
            focus={x:vals[x] for x in subset}
            r=q[key]={name:p.batch(cluster,mask,vals if name=="all" else focus,seed=9762026)
                      for name,mask in masks.items() if mask.any()}
            r["by_service"]=p.bygroup(domain,focus)
            print(k,key,{x:round(r["all"]["levels"][x]["mean"],2) for x in subset[:9]},flush=True)
    st.export(st.RESULTS/"976"/(tag+".json"),dict(pins=src,fits=fits,arms=arms,cost=cost,services=sides,
              job=os.environ["SLURM_JOB_ID"],report=result))
if __name__=="__main__":run(*sys.argv[1:])
