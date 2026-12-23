"""Fit no-label historical offsets. Evaluate on untouched prompt strings, with fixed greedy argument continuations."""
import os,sys,itertools,sqlite3
from pathlib import Path
import numpy as np
import repeat1048 as work
import report1045 as parent
from report1045 import d,levels,prepare,st,GROUPS,summarize
from repeat1048 import c,hx,NARCH,NTEST
ROUND=st.rounded
def center(x):
    return x-x.mean(1,keepdims=True)
def repeat(old,k=9):
    return np.eye(k,dtype=float)[old]
def third(x,old):
    return np.where(repeat(old)>0,-np.inf,x)
def margin(x,old):
    return x[np.arange(len(old)),old]-third(x,old).max(1)
def slope(x,y):
    strength=float((x*x).sum())
    return float((x*y).sum()/strength) if strength else 0.
def fit(before,after,prev,eval_prev):
    """Only historical values and the identity of the previous operation are available."""
    assert before.shape==after.shape==(NARCH,9) and len(prev)==NARCH and len(eval_prev)==NTEST
    delta=center(after-before)
    dest=center(repeat(eval_prev));X=center(repeat(prev))
    pooled=delta.mean(0)
    beta=slope(X,delta)
    partial=slope(X-X.mean(0),delta-pooled)
    by=np.array([delta[prev==i].mean(0) if np.any(prev==i) else pooled for i in range(9)])
    predictions=dict(Null=np.zeros_like(dest),Scalar=beta*dest,
          Method=np.broadcast_to(pooled,dest.shape).copy(),Joint=pooled+partial*(dest-X.mean(0)),
          Transition=by[eval_prev])
    for v in predictions.values():assert v.shape==dest.shape and np.allclose(v.mean(1),0)
    return predictions,dict(scalar=beta,joint=partial,intercept=pooled.tolist(),
                            table=by.tolist(),counts=np.bincount(prev,minlength=9).tolist())
def discrimination(x,y,old,label):
    a=margin(x,old);b=margin(y,old)
    def pairs(sel):
        pos=sel&label;neg=sel&~label
        dx=a[pos,None]-a[None,neg];dy=b[pos,None]-b[None,neg]
        sign_x=(dx>0)+.5*(dx==0);sign_y=(dy>0)+.5*(dy==0)
        return np.array([dx.size,sign_x.sum(),sign_y.sum(),np.sum(sign_x==sign_y)],float)
    def format0(u):
        n=int(u[0]);assert n>0
        return dict(pairs=n,before=ROUND(u[1]/n),after=ROUND(u[2]/n),concordance=ROUND(u[3]/n))
    parts=np.array([pairs(old==k) for k in range(9)])
    return dict(within=format0(parts.sum(0)),overall=format0(pairs(np.ones_like(label))),
          support=parts[:,0].astype(int).tolist(),
          same_alt=ROUND(np.mean(third(x,old).argmax(1)==third(y,old).argmax(1))),
          best_change=ROUND(np.quantile(b-a,[0,.1,.5,.9,1])),positive_best=ROUND(np.mean(b>a)))
def decompose(x,y,old,pred):
    delta=center(y-x);denom=np.sum(delta**2)
    assert denom>0
    per=(delta*repeat(old)).sum(1)*9./8
    result={}
    for k,v in pred.items():
        assert v.shape==delta.shape
        resid=delta-v
        result[k]=dict(explained=float(1-np.sum(resid**2)/denom),
             old_margin_mse=float(np.mean(((resid*repeat(old)).sum(1)*9./8)**2)),
             forward=ROUND(np.mean((x+v).argmax(1)==y.argmax(1))),
             backward=ROUND(np.mean((y-v).argmax(1)==x.argmax(1))))
    return dict(change=ROUND(np.quantile(per,[0,.1,.5,.9,1])),positive=ROUND(np.mean(per>0)),
                mean=float(per.mean()),sd=float(per.std()),energy=float(denom),shifts=result)
def robust(x,masks):
    return ROUND(np.mean([x[masks[k]].mean() for k in GROUPS]))
def point(choice,given,truth,old,masks):
    hit=(choice==truth);ok=hit*given
    return dict(balanced=robust(ok,masks),overwrite=ROUND(ok[masks["Overwrite"]].mean()),
                method=robust(hit,masks),repeat=robust(choice==old,masks))
def check(m,s,arms,src,archive,evals):
    base,bills=parent.check(m,s,arms,src)
    n=d.t.ontology();methods=sorted(n)
    xref={};scores={};details={};metrics={}
    for a in arms:
        z=st.check(1048,m,s,a,src)
        assert (z["model"],z["seed"],z["arm"])==(m,s,a)
        meta=z["details"]
        assert meta["methods"]==methods and meta["archive"]==NARCH and meta["n_test"]==NTEST
        assert meta["order"]==hx([(x["key"],x["prior"]) for x in archive+evals])
        assert meta["practice"]==hx([x["key"] for x in archive]) and meta["ids"]==hx([x["key"] for x in evals])
        for k in ("questions","routes","ids"):assert meta[k]==base[a]["details"][k]
        for k in ("inputs","routes_ids","bill","order","questions","routes","ids"):
            assert xref.setdefault(k,meta[k])==meta[k]
        assert xref.setdefault("pad",z["padded"])==z["padded"]
        mat=np.array(z["scores"])
        assert mat.shape==(NARCH+NTEST,9) and np.isfinite(mat).all() and mat.max()<=0
        assert np.allclose(np.exp(mat).sum(1),z["mass"])
        free=np.asarray(meta["free"]);greedy=np.array(z["greedy_prefix"])[NARCH:]
        assert free.shape==greedy.shape==(NTEST,)
        assert np.isin(free,np.arange(-1,9)).all()
        details[a]=dict(greedy=ROUND(np.mean(greedy==free)),top=ROUND(np.mean(mat[NARCH:].argmax(1)==free)),
                 unsupported=int(np.sum(free<0)),extended=meta["unparsed_or_extended"],
                 mass=ROUND(np.quantile(np.array(z["mass"])[NARCH:],[0,.1,.5,.9,1])),
                 seconds=z["seconds"],padded=z["padded"],peak=z["peak"],bills=meta["bill"])
        scores[a]=mat
        metrics[a]=levels(base[a])
    return scores,metrics,details

def compare(x,y,ymetric,xmetric,history,prev,truth,masks):
    pred,params=fit(x[:NARCH],y[:NARCH],history,prev)
    x=x[NARCH:];y=y[NARCH:]
    diag=dict(archive=params,discrimination=discrimination(x,y,prev,prev==truth),
              evaluation=decompose(x,y,prev,pred))
    names={"Before":x.argmax(1),"After":y.argmax(1),"Repeat":prev,"Suppress":third(y,prev).argmax(1)}
    for k,v in pred.items():
        if k=="Null":continue
        names["Back"+k]=(y-v).argmax(1)
        names["Ahead"+k]=(x+v).argmax(1)
    names["HalfBack"]=(y-.5*pred["Scalar"]).argmax(1)
    names["HalfAhead"]=(x+.5*pred["Scalar"]).argmax(1)
    out={}
    for dest,obj in (("Before",xmetric),("After",ymetric)):
        given=obj["Given/exact"]
        out["Free"+dest]=dict(exact=obj["Free/exact"],method=obj["Free/method"],
                     repeat=obj["Free/old_method"],ceiling=given)
        for name,choices in names.items():
            hit=(choices==truth).astype(float)
            out[name+"_"+dest]=dict(exact=given*hit,method=hit,repeat=(choices==prev).astype(float),ceiling=given)
        diag.setdefault("grid",{})[dest]={}
        for g in range(-10,11):
            mat=(x if dest=="Before" else y)+center(repeat(prev))*g
            diag["grid"][dest][str(g)]=point(mat.argmax(1),given,truth,prev,masks)
    before="Before_Before";after="After_After"
    contrasts=[(before,after),(before,"FreeBefore"),(after,"FreeAfter"),("Before_After",before),("After_Before",after)]
    for a in ("BackScalar","BackMethod","BackJoint","BackTransition","HalfBack","Repeat","Suppress","Before"):
        for b in (after,before,"FreeAfter","FreeBefore"):
            contrasts.append((a+"_After",b))
    for a in ("AheadScalar","AheadMethod","AheadJoint","AheadTransition","HalfAhead"):
        contrasts.append((a+"_Before",before))
    for a,b in dict.fromkeys(contrasts):
        out[a+"-"+b]={k:v-out[b][k] for k,v in out[a].items()}
    return out,diag

def analyze(bins,masks):
    # The same single-dialogue strata, draws and arithmetic as report1045.
    rng=np.random.default_rng(10452026);reps=10000
    metrics=("exact","method","repeat","ceiling")
    out={a:{} for a in bins};strata={a:{} for a in bins}
    for group in (*GROUPS,"Overwrite","Weak"):
        mask=masks[group];n=int(mask.sum());assert n>0
        w=rng.multinomial(n,np.ones(n)/n,size=reps).T.astype(float)/n
        for a,rows in bins.items():
            y=np.array([[r[k][mask] for r in rows] for k in metrics],dtype=float)
            assert y.shape==(len(metrics),len(rows),n)
            boot=y.mean(1)@w
            out[a][group]=dict(info=dict(n=n,clusters=n,reps=reps),levels=summarize(y,boot,metrics))
            if group in GROUPS:strata[a][group]=(y.mean(2),boot)
    for a,g in strata.items():
        point,boot=[np.mean([g[t][i] for t in GROUPS],axis=0) for i in (0,1)]
        out[a]["balanced"]=dict(info=dict(groups=GROUPS,rng=10452026,reps=reps),levels=summarize(point[:,:,None],boot,metrics))
        assert abs(out[a]["balanced"]["levels"]["exact"]["mean"]-np.mean([out[a][k]["levels"]["exact"]["mean"] for k in GROUPS]))<2e-5
    return out
def main(tag,ms,ss,first,second):
    models,seeds=[q.split(",") for q in (ms,ss)]
    assert all(z and len(set(z))==len(z) for z in (models,seeds)) and first!=second
    src={**d.pins(),**c.pins([Path(__file__),Path(work.__file__),Path(work.measure.__file__),work.DOC,
                Path(work.treatment.__file__),work.treatment.DOC,Path(parent.__file__),Path(st.__file__),
                Path(parent.stat.__file__),d.MAN,Path(work.treatment.base.z0.__file__)])}
    docs=d.checked();evals,masks=prepare(docs)
    archive=docs["Practice"]
    ordered=sorted(d.t.ontology())
    def code(xs,k):return np.array([ordered.index(x[k]) for x in xs])
    history=code(archive,"prior");prior=code(evals,"prior");truth=code(evals,"action")
    fits=[];diagnostics={};bills={};bins={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);key=m+"_"+s
        mat,calls,detail=check(m,s,[first,second],src,archive,evals)
        vals,diag=compare(mat[first],mat[second],calls[second],calls[first],history,prior,truth,masks)
        diagnostics[key]=diag;bills[key]=detail
        for k,v in vals.items():bins.setdefault(k,[]).append(v)
        print(key,diag["archive"]["scalar"],diag["evaluation"]["shifts"],diag["discrimination"],flush=True)
    report=analyze(bins,masks)
    for a in ("FreeBefore","FreeAfter","Before_Before","After_After","BackScalar_After","HalfBack_After","BackTransition_After"):
        print(a,[round(report[a][g]["levels"]["exact"]["mean"],2) for g in ("balanced","Overwrite",*GROUPS)],flush=True)
    st.export(st.RESULTS/"1048"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,diagnostics=diagnostics,
                      methods=ordered,fits=fits,arms=[first,second],bills=bills,report=report))
def test():
    rng=np.random.default_rng(1)
    mat=rng.normal(size=(NARCH+NTEST,9))
    prev=rng.integers(0,9,size=len(mat));ref=repeat(prev)
    delta=mat+3.25*ref
    estimate,params=fit(mat[:NARCH],delta[:NARCH],prev[:NARCH],prev[NARCH:])
    assert np.isclose(params["scalar"],3.25) and np.isclose(params["joint"],3.25)
    assert np.allclose(estimate["Scalar"],center(ref[NARCH:]*3.25))
    docs=d.checked();xs,masks=prepare(docs)
    fake={"Given/exact":rng.integers(2,size=NTEST).astype(float)}
    fake.update({"Free/"+k:fake["Given/exact"] for k in ("method","old_method","exact")})
    out,diag=compare(mat,delta,fake,fake,prev[:NARCH],prev[NARCH:],rng.integers(9,size=NTEST),masks)
    assert np.allclose(out["BackScalar_After-Before_Before"]["exact"],0)
    assert np.isclose(diag["evaluation"]["shifts"]["Scalar"]["explained"],1.)
    assert diag["discrimination"]["within"]["concordance"]==1
    assert diag["discrimination"]["same_alt"]==1
    assert diag["evaluation"]["shifts"]["Null"]["explained"]==0
    sample=analyze({k:[out[k],out[k]] for k in ("FreeBefore","BackScalar_After-Before_Before")},masks)
    assert sample["BackScalar_After-Before_Before"]["balanced"]["levels"]["exact"]["hi"]==0
    print("passed",len(out),flush=True)
if __name__=="__main__":
    if sys.argv[1:] == ["test"]:test()
    else:main(*sys.argv[1:])
