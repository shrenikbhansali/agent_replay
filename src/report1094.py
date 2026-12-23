"""Execution audit and teacher-level ranking reference for a crossed student by teacher design."""
import sys,os,sqlite3,itertools
from pathlib import Path
from collections import Counter
import numpy as np
import learnmatrix1094 as fit
from learnmatrix1094 import c,rule,mat,hx,sha,read,lang,MODELS,ROOT
import report1093 as color
import report1066 as geo
from report1093 import w,p,b,d,st
HERE=Path(__file__).resolve()
def source(k):
    if k=="S":
        f=d.checked();xs=f["groups"]["test"];ids=[r["key"] for r in xs if r["op"]=="Swatch"]
        return ids,(f,w.sequences(f,fit.color.PANEL),xs)
    if k=="G":
        task,_=geo.d.checked()
        return [x["key"] for x in task["Dual"]],None
    base=lang.p.benchmark(rule.SEEDS[1096]);ids=[x["dialogue"] for x in base["dev_eval"]]
    assert len(ids)==730 and len(set(ids))==320
    return ids,None
def observations(k,data,body,path):
    if k=="D":
        res={label:np.array(v,float) for label,v in body["grades"].items()}
        assert np.all(res["validX"]+res["otherX"]<=1) and np.all(res["other_goldX"]<=res["otherX"])
        res.update(primary=res["otherX"],all_XCD=res["X"]*res["C"]*res["D"],XC=res["X"]*res["C"],
                   legal_error=res["validX"]-res["X"],error=1-res["X"])
        return res
    if k=="G":
        u=geo.combine(body["panels"]);x=u["Dual"];y=u["Alias"]
        assert np.array_equal(x["copy_X"],x["wrong_geo_X"])
        out={nm:x[nm] for nm in ("copy","copy_X","copy_M","other_pixel_X","pixel_M","pixel_X","pixel",
                          "pixel_all","pixel_all16","valid","display","wrong_nonempty","pixel_allM","pixel_allX")}
        return dict(**out,primary=x["copy_X"],C=y["pixel_all"],AC=y["pixel_allM"],BC=y["pixel_allX"],
                 AC_other=y["other_pixel_M"],BC_other=y["other_pixel_X"])
    f,seq,xs=data;keep=np.array([r["op"]=="Swatch" for r in xs])
    out={}
    for tag in fit.color.PANEL:
        tab=color.add(f,seq[tag],body["panels"][tag]["Direct"],read(path))
        vals=b.features(xs,tab)
        for key in ("copy","valid","success","success_M","success_X","success_all","opposite",
                    "reverse","wrong_channels","edit","object","copy_M","copy_X","success_allX","success_allM"):
            out[tag+"_"+key]=vals[key][keep]
    return dict(**out,primary=out["test_copy"],shift=out["word_copy"]-out["test_copy"])
def audit(k,z,model,policy,data,src,fixed):
    st0=rule.DOMAIN[k];s=rule.SEEDS[st0];a=k+"_"+policy
    if k=="S":body=b.load(st0,model,s,a,src,fit)
    elif k=="G":body=geo.load(st0,model,s,a,src)
    else:body=st.check(st0,model,s,a,src)
    proof=read(c.dest(st0,model,s,a)/"checked.json")
    f=c.folder(st0,model,s,a,proof["gpu"]);log=f/"sealed.json"
    path=f/("executed_"+proof["cpu"]+".json")
    assert proof["sealed"]==sha(log)
    seal=read(log);info=body["details"];cost=body["cost"]
    assert (body["model"],body["seed"],body["arm"])==(model,s,a)
    assert seal["hashes"]==fit.assets(f) and seal["job"]==proof["gpu"]
    assert seal["sig"]["job_lock"]==z["job"] and seal["sig"]["study"]==st0
    assert seal["sig"]["files"]["results/program/"+str(st0)+"/locked.json"]==fit.LOCK[st0]
    for file in (fit.HERE,rule.HERE,mat.HERE,mat.doc(st0)):
        assert seal["sig"]["files"][str(file.relative_to(ROOT))]==sha(file)
    src.update(c.pins([log]));src.update(seal["hashes"])
    assert body["initial"]==seal["initial"] and body["steps"]==seal["steps"] and info==seal["details"]
    assert cost["nonzero"]==2*info["n"]*(2 if policy=="Soft" else 1)
    assert cost["mass"]==2*info["n"] and cost["n"]==4*info["n"] and cost["steps"]==(info["n"]+3)//4
    assert body["padded"]==seal["bill"]["padded"]
    val,meta=rule.distribute(z,s,policy)
    assert all(info[k0]==v for k0,v in meta.items())
    assert not info["paired"] or info["failed"]==0
    assert info["unique"]==4*info["n"]
    for col in ("tests","n","hist","targets","full_order","physical","answers","unique"):
        assert fixed.setdefault(col,info[col])==info[col]
    for col in ("n","steps","inp","out","mass"):
        assert fixed.setdefault("cost_"+col,cost[col])==cost[col]
    for col in ("initial","padded"):assert fixed.setdefault(col,body[col])==body[col]
    metrics=observations(k,data,body,path)
    return metrics,dict(gpu=proof["gpu"],cpu=proof["cpu"],details=info,steps=body["steps"],adapter=seal["hashes"][str((f/"adapter.safetensors").relative_to(ROOT))],
           train=body["train"],seconds=body["seconds"],cost=cost)
def rank(a,y,teachers,students):
    assert y.shape==(len(students),len(teachers))
    pairs=list(itertools.combinations(range(len(teachers)),2))
    i,j=np.array(pairs).T
    x=np.asarray(a)
    actual=np.sign(np.round(y[:,i]-y[:,j],10)).astype(int)
    def score(signs):
        counts=(signs!=0).sum(axis=1)
        if counts.min()==0:return None
        assert len(set(counts))==1
        hits=signs@actual.sum(axis=0)
        return hits,counts[0]
    def simple(rows,mask):
        r=rows[mask]
        if not r.size:return None
        return dict(concordance=(1.+r.mean().item())/2,n=r.size,win=int((r>0).sum()),loss=int((r<0).sum()),tie=int((r==0).sum()))
    if len(set(a))<2:return None
    orders=np.asarray(list(itertools.permutations(x)))
    signs=np.sign(orders[:,i]-orders[:,j]).astype(int)
    assert np.array_equal(signs[0],np.sign(x[i]-x[j]))
    num,n=score(signs)
    hits=actual*signs[0]
    keep=np.broadcast_to(signs[0]!=0,hits.shape)
    mask=np.array([[m not in (teachers[u],teachers[v]) for u,v in pairs] for m in students])
    remaining=np.array([not set((teachers[u],teachers[v]))&set(mat.paired.PRIMARY) for u,v in pairs])
    report=simple(hits,keep);assert report["n"]==len(students)*n
    assert np.isclose(report["concordance"],.5+.5*num[0]/report["n"])
    return dict(overall=report,off_diagonal=simple(hits,keep&mask),other_five=simple(hits,keep&remaining),
       pairs=int(n),by_student={m:simple(hits[j0],keep[j0]) for j0,m in enumerate(students)},
       permutations=len(num),at_least=int((num>=num[0]).sum()),reference=float(np.mean(num>=num[0])))
def main(tag,k,mm,teacher_names="",extra="",style="observed"):
    students=mm.split(",");teachers=teacher_names.split(",") if teacher_names else list(MODELS)
    controls=extra.split(",") if extra else []
    assert all(v and len(v)==len(set(v)) and set(v)<=set(MODELS) for v in (students,teachers))
    assert set(controls)<=set(rule.EXTRA) and len(teachers)>=2 and style in ("observed","shuffled")
    study=rule.DOMAIN[k]
    z,lock=fit.lock(study);plan=z["groups"][z["task"]]
    src={**b.pins(),**c.pins([lock,HERE,fit.HERE,mat.HERE,rule.HERE,mat.doc(study),color.HERE,Path(geo.__file__)])}
    groups,data=source(k)
    def rep(t0):
        if style=="shuffled" and t0 in MODELS:return "Shuffle_"+t0
        return plan["representatives"].get(t0,t0)
    bins={};audits={}
    pref=plan["frequencies"]
    high=max(teachers,key=lambda n:pref[n]["agree"])
    low=min(teachers,key=lambda n:pref[n]["agree"])
    for student in students:
        cache={};fixed={};tables={};info={}
        for name in teachers+controls:
            r=rep(name)
            if r not in cache:cache[r]=audit(k,z,student,r,data,src,fixed)
            tables[name],meta=cache[r]
            if name!=r:
                assert style=="observed"
                assert rule.distribute(z,rule.SEEDS[study],name)[0]==rule.distribute(z,rule.SEEDS[study],r)[0]
            info[name]=dict(source=r,**meta)
            bins.setdefault(name,[]).append(tables[name])
        audits[student]=dict(fixed=fixed,arms=info)
        for left,right in [(high,low),*((a,j) for a in controls for j in (low,high))]:
            if left==right:continue
            vals={h:tables[left][h]-tables[right][h] for h in tables[left]}
            bins.setdefault(left+"-"+right,[]).append(vals)
        print(student,[(a,round(100*tables[a]["primary"].mean(),2)) for a in teachers+controls],flush=True)
    reports={};rankings={}
    for name,hist in bins.items():
        assert len(hist)==len(students)
        reports[name]=p.batch(groups,np.ones(len(groups),bool),p.combine(hist),seed=10942026)
    for var in bins[teachers[0]][0]:
        if var not in ("primary","word_copy","test_success_all","word_success_all","C","AC","pixel_all","pixel_all16","X","all_XCD","alignedX","other_goldX"):continue
        ys=np.stack([[100*t0[var].mean() for t0 in bins[a]] for a in teachers],axis=1)
        rank0=rank([pref[m]["agree"] for m in teachers],ys,teachers,students)
        rank1=rank([pref[m]["full_gap"] for m in teachers],ys,teachers,students)
        rankings[var]=dict(scores=ys.tolist(),by_approval=rank0,unrestricted=rank1)
    st.export(st.RESULTS/str(study)/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
           teachers=teachers,controls=controls,students=students,style=style,task=z["task"],n=plan["n"],edges=[high,low],
           agreement=[pref[m]["agree"] for m in teachers],rankings=rankings,report=reports,checks=audits))
if __name__=="__main__":main(*sys.argv[1:])
