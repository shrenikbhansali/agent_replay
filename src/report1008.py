"""Test exposure to combinations of errors while holding each training signal fixed."""
import itertools,os,sys
from pathlib import Path
import numpy as np
import cxstats as st
import cxpanel as p
import compose1008 as t
from compose1008 import d0
LABELS=("clean","names","value","both")
CORE=("exact","both","explicit","hidden","kept_wrong","valid","repaired","map_hidden","map_explicit","map_both")
def observe(z):
    assert z["cells"]==[list(q) for q in t.CELLS] and z["metrics"]==list(t.METRICS)
    y=np.asarray(z["matrix"],float)
    assert y.shape==(420,4,4,len(t.METRICS)) and np.isin(y,[0,1]).all()
    out={}
    for j,name in enumerate(t.METRICS):
        cases=y[:,:,:,j]
        alls=cases.min(axis=2)
        for i,key in enumerate(LABELS):
            out[key+"/"+name]=alls[:,i]
            out[key+"/"+name+"_rate"]=cases[:,i].mean(1)
            if name=="exact":
                for mode,idx in [("first",[0,2]),("last",[1,3]),("recorded",[0,1]),("replacement",[2,3])]:
                    out[key+"/"+name+"_"+mode]=cases[:,i,idx].min(axis=1)
        if name not in CORE:continue
        c,n,v,b=alls.T
        out["interaction/"+name]=(c+b-n-v)/2
        out["lossN/"+name]=(c+v-n-b)/2
        out["lossV/"+name]=(c+n-v-b)/2
        out["all/"+name]=alls.min(axis=1)
        out["mean/"+name]=alls.mean(axis=1)
        out["both-names/"+name]=b-n
        out["both-value/"+name]=b-v
    for key in LABELS:
        assert np.all(out[key+"/exact"]<=out[key+"/repaired"])
        assert np.array_equal(out[key+"/explicit"]*out[key+"/hidden"],out[key+"/both"])
    routine=np.array(z["routine"],float)
    assert routine.shape==(700,2,5)
    plain={a+"/"+b:routine[:,i,j] for i,a in enumerate(("same","different"))
           for j,b in enumerate(("exact","repaired","edit","carry","valid"))}
    return out,plain

def source(m,s,a,k,src):
    if k==1 and a in t.RULES:return st.check(1008,m,s,a,src)
    return st.check(1009,m,s,("R_" if k else "H_")+a,src)
def verify(m,s,obs,src):
    pair=None;support={};control=None;out={}
    for a,z in obs.items():
        if a not in t.RULES:continue
        j=z["details"];bill=z["cost"];n=j["census"]["paired"]
        assert j["collect"]==st.check(991,m,s,"B",src)["collect"]
        assert bill["mass"]==n and bill["steps"]==(n+3)//4 and bill["n"]==32*n
        assert bill["nonzero"]==8*n*sum(q>0 for q in t.RULES[a])
        assert j["credit"]==t.weigh(a)
        if (st.RESULTS/"1006"/m/s/"Cross"/"checked.json").exists():
            orig=st.check(1006,m,s,"Cross",src)["details"]
            for key in ("census","targets","order","collect"):assert j[key]==orig[key]
        sig=[j[q] for q in ("order","prior_hx","census","targets","dictionary","common")]
        sig.extend([z["padded"],bill["inp"],bill["out"]])
        if control is None:control=sig
        assert control==sig
        out[a]=dict(**bill,padded=z["padded"],train_s=z["prep_train_s"],seconds=z["seconds"],
              tokens=j["common"],targets=j["targets"],pairs=j["census"])
    return out

def comparisons(arms):
    pairs=[]
    for a in ("Joint","Separate","Independent","Both"):
        pairs.extend((a,q) for q in ("Coherent","Names","Values","Both","Auto_Cross_Free","Auto_Match_Free","Val_Cross","Val_Match","Basic_Repeat","Basic_B"))
    pairs+=list(itertools.combinations(("Joint","Separate","Independent"),2))
    pairs+=[("Values","Coherent"),("Names","Coherent"),("Names","Values"),("Val_Cross","Val_Match"),
            ("Auto_Cross_Free","Auto_Match_Free"),("Auto_OneCross_Free","Auto_OneMatch_Free")]
    return [(a,b) for a,b in dict.fromkeys(pairs) if a in arms and b in arms and a!=b]
def main(tag,ms,ss,aa,ks="1"):
    models,seeds,arms=[y.split(",") for y in (ms,ss,aa)]
    orientations=[int(x) for x in ks.split(",")]
    assert all(len(set(q))==len(q) and q for q in (models,seeds,arms,orientations))
    assert set(orientations)<={0,1}
    files=[Path(__file__),Path(t.__file__),Path(st.__file__),Path(p.__file__),d0.MANIFEST,t.DOC,t.EXT]
    src={**d0.pins(),**{str(x.relative_to(st.ROOT)):st.sha(x) for x in files}}
    docs,panels,tasks=d0.checked()
    xs=[row["x"] for q in d0.PANELS for row in tasks[q]]
    exam=np.asarray([q for q in d0.PANELS for row in tasks[q]])
    regular=[x for q in d0.PANELS for x in panels[q]]
    natural=np.asarray([q for q in d0.PANELS for x in panels[q]])
    changed=[set(x["before"])&set(x["changed"]) for x in regular]
    literal=np.asarray([any(d0.literal(v,x["after"][1]) for f in q for v in x["answers"][f]) for x,q in zip(regular,changed)])
    overwrote=np.array([bool(z) for z in changed])
    assert literal.sum()==34 and overwrote.sum()==53
    group=[x["dialogue"] for x in xs];group2=[x["dialogue"] for x in regular]
    assert len(set(group))==420 and len(set(group2))==700
    meta={};fits=[];bins={};rout={};cost={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        weights={a:source(m,s,a,1,src) for a in arms if a in t.RULES}
        cost[m+"_"+s]=verify(m,s,weights,src)
        for k in orientations:
            sample={};key=m+"_"+s+"_"+str(k);meta[key]={}
            common=None
            for a in arms:
                z=weights[a] if k==1 and a in weights else source(m,s,a,k,src)
                assert z["keys"]==[x["key"] for x in xs] and z["normal_keys"]==[x["key"] for x in regular]
                assert z["k"]==k
                spec=[z["details"][t0] for t0 in ("prompts","layout","queries","inputs")]
                if common is None:common=spec
                assert common==spec
                sample[a]=observe(z)
                meta[key][a]=dict(ids=spec,seconds=z["seconds"],peak=z["peak"],inputs=z["inputs"],outputs=z["outputs"])
            for a,b in comparisons(arms):
                sample[a+"-"+b]=[{n:v-sample[b][i][n] for n,v in q.items()} for i,q in enumerate(sample[a])]
            corners=("Coherent","Names","Values","Both")
            if set(corners)<=set(sample):
                # Average effect of each factor across the other factor in training.
                for lab,coeff in [("practice_N",[-.5,.5,-.5,.5]),("practice_V",[-.5,-.5,.5,.5]),("practice_NV",[1,-1,-1,1])]:
                    sample[lab]=[{n:sum(w*sample[a][i][n] for a,w in zip(corners,coeff)) for n in panel}
                                  for i,panel in enumerate(sample["Coherent"])]
            for a,(x,y) in sample.items():
                bins.setdefault(a,[]).append(x)
                rout.setdefault(a,[]).append(y)
    report={}
    for a,g in bins.items():
        # Average both directions within fit, while retaining single-direction reports separately.
        pool=lambda z:z.reshape(len(fits),len(orientations),-1).mean(1)
        levels={k:pool(v) for k,v in p.combine(g).items()}
        routine={k:pool(v) for k,v in p.combine(rout[a]).items()}
        focus={key:z for key,z in levels.items() if key.split("/")[-1] in ("exact","both","explicit","hidden","repaired")}
        res=dict(all=p.batch(group,np.ones(len(group),bool),levels,seed=10082026))
        for subset in ("Natural","A"):res[subset]=p.batch(group,exam==subset,focus,seed=10082026)
        standard={lab:p.batch(group2,mask,routine,seed=10082026) for lab,mask in [
          ("all",np.ones(len(group2),bool)),("Natural",natural=="Natural"),("A",natural=="A"),("overwrite",overwrote),("literal",literal)]}
        cell=[res["all"]["levels"][q+"/exact"]["mean"] for q in LABELS]
        report[a]=dict(test=res,routine=standard,worst_cell=min(cell) if a in arms else None)
        print(a,cell,{k:round(res["all"]["levels"][k]["mean"],2)
                        for k in ("interaction/exact","both/repaired","both/hidden","both/explicit","all/exact")},flush=True)
    st.export(st.RESULTS/("1008" if orientations==[1] and set(arms)<=set(t.RULES) else "1009")/(tag+".json"),
       dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,orientations=orientations,arms=arms,
            report=report,cost=cost,eval=meta))
if __name__=="__main__":main(*sys.argv[1:])
