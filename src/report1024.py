"""Conditional exposure with a reminder at rehearsal, assessed on the original travel scene."""
import os,sys,itertools
from pathlib import Path
import numpy as np
import report998 as old
import remind1024 as work
from report998 import st,p,r,ref,initial,extras
def source(a,m,s,k,src):
    assert k=="A"
    return st.check(1024,m,s,a,src) if a in work.RULES else old.source(a,m,s,k,src)
def compare(arms):
    pairs=[("PlainCross","ReminderCross"),("Always","Never")]
    for a in work.RULES:
        pairs.extend((a,k) for k in ("Auto_Cross_Free","Auto_Match_Free","B"))
    for a in ("PlainCross","ReminderCross"):
        pairs.extend((a,k) for k in ("Independent","Always","Never"))
    return [pair for pair in pairs if all(t in arms for t in pair)]
def verify(obs,parent):
    cost=old.verify({k:v for k,v in obs.items() if k not in work.RULES},parent)
    sig=None;targets=None
    for a,z in obs.items():
        if a not in work.RULES and not a.startswith("Auto_"):continue
        q=z["details"];bill=z["cost"];n=q["verified"]
        view=[q[k] for k in ("targets","dictionary","census","collect","eval_hash")]
        if targets is None:targets=view
        assert targets==view
        if a not in work.RULES:continue
        assert q["collect"]==parent["collect"] and n==q["census"]["n"]==q["collect"]["accepted"]
        assert q["assignment"]==work.weight(a)
        assert bill["mass"]==n and bill["n"]==32*n and bill["steps"]==(n+3)//4
        assert bill["nonzero"]==n*(32 if a=="Independent" else 16)
        sig0=(q["common"],q["reminders"],z["padded"],bill["inp"],bill["out"])
        if sig is None:sig=sig0
        assert sig==sig0
        cost[a]=dict(**bill,padded=z["padded"],prep_train_s=z["prep_train_s"],seconds=z["seconds"],
           signed=q["step_hash"],physical=q["common"],census=q["census"])
    return cost
def main(tag,ms,ss,aa,pp="A"):
    models,seeds,arms,panels=[q.split(",") for q in (ms,ss,aa,pp)]
    assert all(len(k)==len(set(k)) for k in [models,seeds,arms,panels])
    assert panels==["Natural"] or set(panels)<=set(("A","B"))
    files=[Path(old.__file__),work.DOC,Path(work.__file__),Path(__file__),Path(initial.__file__),Path(ref.__file__),Path(st.__file__),Path(p.__file__),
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
    st.export(st.RESULTS/"1024"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
                fits=fits,arms=arms,panels=panels,cost=cost,overlap=overlap,report=result))
if __name__=="__main__":main(*sys.argv[1:])
