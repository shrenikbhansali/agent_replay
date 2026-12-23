"""Real training cost and paired comparisons of sparse vs full view treatments."""
import os,itertools,sys
from pathlib import Path
import numpy as np
import report998 as big
from report998 import initial,st,p,r,ref,extras

def single(a):
    return a.count("_")==2 and a.split("_")[1] not in ("Match","Cross","Mix")
def raw(a):
    return a.replace("_Sample_","_Mix_")
def source(a,m,s,k,src):
    if not single(a):return big.source(a,m,s,k,src)
    return st.check(1002,m,s,raw(a),src) if k=="A" else st.check(1003,m,s,k+"_"+raw(a),src)

def compare(arms):
    out=big.compare([a for a in arms if not single(a)])
    for a in arms:
        if not single(a):continue
        style,rule,order=a.split("_")
        out.extend((a,q) for q in ("B","Repeat","Once","OnceMatch","Conflict","Agreement"))
        out.extend((a,style+"_"+t+"_Free") for t in ("Match","Cross","Mix"))
        if order!="Sorted":out.append((a,style+"_"+rule+"_Sorted"))
        if order=="Rotate":out.append((a,style+"_"+rule+"_Free"))
        if style=="Auto":out.append((a,"Affix_"+rule+"_"+order))
        paired={"OneCross":["OneMatch","Old","Past","Future","Blend","Sample"],"TwoCross":["TwoMatch","OneCross","OneMatch"],
                "TwoMatch":["OneMatch"],"Blend":["OneMatch","Sample"],"Sample":["OneMatch"],"OneMatch":["Old"],
                "Past":["Old","Future"],"Future":["Both"],"Both":["Old"]}
        out.extend((a,style+"_"+other+"_"+order) for other in paired.get(rule,[]))
    return [(a,b) for a,b in dict.fromkeys(out) if a!=b and a in arms and b in arms]

def verify(obs,parent):
    proof=big.verify({a:z for a,z in obs.items() if not single(a)},parent)
    draws=None;books={}
    for a,z in obs.items():
        if not single(a):continue
        style,rule,order=a.split("_")
        assert z["arm"]==raw(a)
        j=z["details"];c=z["cost"]
        n=parent["collect"]["accepted"]
        assert j["collect"]==parent["collect"] and j["verified"]==n==j["census"]["n"]
        assert c["mass"]==n and c["n"]==c["nonzero"]==n*(2 if rule.startswith("Two") else 1)
        assert c["steps"]==(n+3)//4
        if draws is None:draws=j["draws"]
        assert j["draws"]==draws
        assert books.setdefault(style,(j["dictionary"],j["targets"]))==(j["dictionary"],j["targets"])
        for other,v in obs.items():
            if other.count("_")==2 and other.split("_")[0]==style:
                assert v["details"]["dictionary"]==j["dictionary"] and v["details"]["targets"]==j["targets"]
        proof[a]=dict(**c,padded=z["padded"],seconds=z["seconds"],prep_train_s=z["prep_train_s"],
                  signature=j["signatures"],tally=j["tally"],targets=j["targets"],signed=j["step_hash"])
    for a in obs:
        if not single(a):continue
        style,rule,order=a.split("_")
        pairs={"OneCross":"OneMatch","TwoCross":"TwoMatch","Past":"Old","Future":"Both","Sample":"OneMatch","Blend":"OneMatch"}
        if rule not in pairs:continue
        b=style+"_"+pairs[rule]+"_"+order
        if b not in obs:continue
        assert all(proof[a]["signature"][k]==proof[b]["signature"][k] for k in ("menus","responses"))
        if rule=="TwoCross":
            assert proof[a]["signature"]==proof[b]["signature"]
            assert all(proof[a][k]==proof[b][k] for k in ("inp","out","mass","nonzero","steps"))
    return proof

def main(tag,ms,ss,aa,pp="A"):
    models,seeds,arms,panels=[q.split(",") for q in (ms,ss,aa,pp)]
    assert all(len(k)==len(set(k)) for k in [models,seeds,arms,panels])
    assert panels==["Natural"] or set(panels)<=set(("A","B"))
    files=[Path(__file__),Path(initial.__file__),Path(ref.__file__),Path(st.__file__),Path(p.__file__),
       st.ROOT/"notes/1002_pre.md",st.ROOT/"notes/1003_pre.md",Path(big.__file__),r.MANIFEST]
    src={**r.inputs(),**{str(k.relative_to(st.ROOT)):st.sha(k) for k in files}}
    rows={k:r.checked(k)[0] for k in panels}
    records=sum(rows.values(),[])
    service=np.array([x["service"] for x in records]);groups=[x["dialogue"] for x in records]
    assert len(set(groups))==len(groups)
    fits=[];bins={};cost={};ids={};overlap={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        sample={a:source(a,m,s,"A",src) for a in arms}
        cost[m+"_"+s]=verify(sample,st.check(991,m,s,"B",src))
        if any(a.startswith("Auto_") for a in arms):
            aliases=st.check(997,m,"99701","Alias",src)["crosswalk"]
            overlap[m]=[(d,k) for d,v in aliases.items() for k,n in v["field"].items() if n==r.fields(d,1)[k]]
        scores={}
        for a in arms:
            data=[]
            for k in panels:
                z=sample[a] if k=="A" else source(a,m,s,k,src)
                assert z["items"]==[x["key"] for x in rows[k]]
                assert ids.setdefault((m,k),z["ids"])==z["ids"]
                data.append(extras(z))
            scores[a]={q:np.concatenate([v[q] for v in data]) for q in data[0]}
        for a,b in compare(arms):scores[a+"-"+b]={q:t-scores[b][q] for q,t in scores[a].items()}
        for k,j in scores.items():bins.setdefault(k,[]).append(j)
    focus=["X/exact","C/exact","X/exact0","X/exact1","X/exact8","X/exact_first","X/reconciled","X/exact_mean",
       "X/valid_mean","X/foreign_mean","X/carry","X/edit"]
    if panels!=["Natural"]:
        focus+=["X/roles","X/roles0","X/roles1","X/fixed_roles","X/exact_gap","X/exact_unstable","X/exact0_unstable",
                "X/exact1_unstable","X/roles_unstable","X/exact_normal","X/exact_reverse","C/exact_unstable"]
    result={}
    for key,records in bins.items():
        data=p.combine(records);compact={k:data[k] for k in focus}
        out=result[key]=dict(all=p.batch(groups,np.ones(len(groups),bool),data,seed=9812026))
        for k in sorted(set(service)):out[k]=p.batch(groups,service==k,compact,seed=9812026)
        print(key,{k:round(out["all"]["levels"][k]["mean"],2) for k in focus if k in
              ("X/exact","C/exact","X/exact0","X/exact1","X/roles","X/exact_unstable","X/reconciled")},flush=True)
    st.export(st.RESULTS/("1002" if panels==["A"] else "1003")/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
                fits=fits,arms=arms,panels=panels,cost=cost,overlap=overlap,report=result))
if __name__=="__main__":main(*sys.argv[1:])

