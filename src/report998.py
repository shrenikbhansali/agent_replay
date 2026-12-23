"""Matched language and ordering comparisons on the 981 development panels."""
import os,sys,itertools
from pathlib import Path
import numpy as np
import report992 as initial
from report992 import st,p,r,ref

def source(a,m,s,k,src):
    if a.count("_")!=2:return initial.source(a,m,s,k,src)
    return st.check(998,m,s,a,src) if k=="A" else st.check(999,m,s,k+"_"+a,src)

def compare(arms):
    out=[]
    for a in arms:
        if a.count("_")!=2:continue
        vocab,word,order=a.split("_")
        out.extend((a,q) for q in ["B","Agreement","Conflict","Repeat","Fields","Methods"])
        if word in ("Cross","Mix"):out.append((a,vocab+"_Match_"+order))
        if word=="Mix":out.append((a,vocab+"_Cross_"+order))
        if vocab=="Auto":out.append((a,"Affix_"+word+"_"+order))
        if order!="Sorted":out.append((a,vocab+"_"+word+"_Sorted"))
        if order in ("Opposite","Free","Rotate"):out.append((a,vocab+"_"+word+"_Linked"))
        if order=="Free":out.append((a,vocab+"_"+word+"_Opposite"))
        if order=="Rotate":out.append((a,vocab+"_"+word+"_Free"))
    return [(a,b) for a,b in dict.fromkeys(out) if a in arms and b in arms and a!=b]

def verify(obs,parent):
    proof=initial.verify({a:z for a,z in obs.items() if a.count("_")!=2 and
                a not in ("Cold","Acquired","Transfer","TransferAgree")},parent)
    sigs={};common=None
    for a,z in obs.items():
        if a.count("_")!=2:continue
        style,word,order=a.split("_")
        q=z["details"];bill=z["cost"];n=parent["collect"]["accepted"]
        assert q["collect"]==parent["collect"] and q["verified"]==q["census"]["n"]==n
        if common is None:common=q["census"]
        assert common==q["census"]
        assert bill["mass"]==n and bill["n"]==16*n and bill["steps"]==(n+3)//4
        counts={"Free":8,"Rotate":4,"Sorted":2,"Linked":4,"Opposite":4}
        assert bill["nonzero"]==n*counts[order]*(1+int(word=="Mix"))
        assert bill["inp"]==4*q["four_input"] and bill["out"]==4*q["four_output"]
        sig=[q[k] for k in ("dictionary","common","targets","four_input","four_output")]+[z["padded"]]
        assert sigs.setdefault(style,sig)==sig
        proof[a]=dict(**bill,padded=z["padded"],prep_train_s=z["prep_train_s"],seconds=z["seconds"],signed=q["step_hash"],
                dictionary=q["dictionary"],physical=q["common"],census=q["census"])
    return proof

def extras(z):
    data=ref.features(z,[{"key":key} for key in z["items"]])
    y=np.array(z["matrix"],float)
    if z["panel"]=="Natural":return data
    for name in ("exact","roles","reconciled","fixed_roles","valid","foreign","present","carry","edit"):
        for i,view in enumerate(z["views"]):
            if view=="F":continue
            t=y[:,:,i,:,z["metrics"].index(name)]
            normal=t[:,:,[0,2]];reverse=t[:,:,[1,3]]
            key=view+"/"+name
            for direction in ["","0","1"]:
                def choose(x):return x.mean(1) if not direction else x[:,int(direction)]
                prefix=key+direction
                columns=dict(normal=normal.mean(2),reverse=reverse.mean(2),all_normal=normal.min(2),all_reverse=reverse.min(2),
                    gap=(reverse-normal).mean(2),unstable=np.abs(reverse-normal).mean(2),
                    passes_two_orders=(normal*reverse).mean(2))
                for lab,arr in columns.items():data[prefix+"_"+lab]=choose(arr)
    return data

def main(tag,ms,ss,aa,pp="A"):
    models,seeds,arms,panels=[q.split(",") for q in (ms,ss,aa,pp)]
    assert all(len(k)==len(set(k)) for k in [models,seeds,arms,panels])
    assert panels==["Natural"] or set(panels)<=set(("A","B"))
    files=[Path(__file__),Path(initial.__file__),Path(ref.__file__),Path(st.__file__),Path(p.__file__),
       st.ROOT/"notes/998_pre.md",st.ROOT/"notes/999_pre.md",r.MANIFEST]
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
    st.export(st.RESULTS/("998" if panels==["A"] else "999")/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
                fits=fits,arms=arms,panels=panels,cost=cost,overlap=overlap,report=result))
if __name__=="__main__":main(*sys.argv[1:])
